"""
Make a land mask with hot/cold deserts removed.

Inputs
- Pokhrel_NCC2021_ISIMIP_TWS_Fig1_tws_rej.nc   (0.5° global land mask; assumed lon_name/lat_name grid)
- koppen_geiger_climatezones_1961_1990_1km.tif (1 km Köppen–Geiger classes; BWh=4, BWk=5)

Output
- Pokhrel_NCC2021_ISIMIP_TWS_Fig1_tws_rej_noBW.nc (same grid as input NC, deserts removed)
"""

import numpy as np
import xarray as xr
import rioxarray
from rasterio.enums import Resampling

NC_IN  = r"E:\MYD_And_ES\Pokhrel_NCC2021_ISIMIP_TWS_Fig1_tws_rej.nc"
KG_TIF = r"E:\MYD_And_ES\koppen_geiger_climatezones_1961_1990_1km.tif"
NC_OUT = r"E:\MYD_And_ES\Pokhrel_NCC2021_ISIMIP_TWS_Fig1_tws_rej_noBW.nc"

# Köppen–Geiger class codes in YOUR raster (index-based 1–30)
HOT_DESERT_CODE  = 4  # BWh
COLD_DESERT_CODE = 5  # BWk

# If your NC land mask is "1 on land, 0 on ocean" set this True.
# If it is "land is non-NaN, ocean is NaN" set this False.
LANDMASK_IS_BINARY_01 = False

# -----------------------------
# 1) Open NC and build a 2D land mask on (lat, lon)
# -----------------------------
ds = xr.open_dataset(NC_IN)

# Detect lat/lon names robustly
lat_name = "lat" if "lat" in ds.coords else ("latitude" if "latitude" in ds.coords else None)
lon_name = "lon" if "lon" in ds.coords else ("longitude" if "longitude" in ds.coords else None)
if lat_name is None or lon_name is None:
    raise ValueError(f"Cannot find lat/lon coords. Available coords: {list(ds.coords)}")

if "time" in ds.dims:
    ds = ds.isel(time=0, drop=True)

# Pick a likely land-mask variable:
# - prefer a variable that has lat/lon dims
candidates = []
for v in ds.data_vars:
    dims = set(ds[v].dims)
    if lat_name in dims and lon_name in dims:
        candidates.append(v)
if not candidates:
    raise ValueError(f"No data_var contains both {lat_name} and {lon_name}. Vars: {list(ds.data_vars)}")

# Heuristic: choose the first candidate (edit here if you know exact var name)
vname = candidates[0]
da = ds[vname]

# Reduce to 2D mask (lat, lon) if there is a time (or other) dimension
reduce_dims = [d for d in da.dims if d not in (lat_name, lon_name)]
if reduce_dims:
    # take the first index along extra dims (e.g., time=0)
    sel = {d: 0 for d in reduce_dims}
    da2 = da.isel(sel)
else:
    da2 = da

# Build land mask (True on land, False elsewhere)
if LANDMASK_IS_BINARY_01:
    land = (da2 > 0.5)
else:
    land = xr.where(np.isfinite(da2), True, False)

# Ensure lat is ascending for consistent georeferencing
if (ds[lat_name][1] - ds[lat_name][0]).item() < 0:
    ds = ds.sortby(lat_name)
    land = land.sortby(lat_name)

# Create a template DataArray for reprojection matching (needs CRS + spatial dims)
template = land.astype(np.uint8).rio.set_spatial_dims(x_dim=lon_name, y_dim=lat_name).rio.write_crs("EPSG:4326")

# -----------------------------
# 2) Open Köppen–Geiger TIFF, set CRS, resample to 0.5° grid
# -----------------------------
kg = rioxarray.open_rasterio(KG_TIF, masked=True)  # dims: (band, y, x)
kg = kg.squeeze("band", drop=True)

# Ensure CRS exists (most KG tifs are EPSG:4326; set if missing)
if kg.rio.crs is None:
    kg = kg.rio.write_crs("EPSG:4326")

# Reproject/resample KG to match the NC grid
kg_match = kg.rio.reproject_match(template, resampling=Resampling.nearest)

# kg_match now has same (lat, lon) grid as template, but dim names might be "y","x".
# Align dim names to lat/lon for easier masking.
rename_map = {}
if "y" in kg_match.dims:
    rename_map["y"] = lat_name
if "x" in kg_match.dims:
    rename_map["x"] = lon_name
kg_match = kg_match.rename(rename_map)

# -----------------------------
# 3) Build desert mask and remove deserts from land mask
# -----------------------------
desert = (kg_match == HOT_DESERT_CODE) | (kg_match == COLD_DESERT_CODE)

# Remove deserts from land:
# - land_noBW is True only where land AND NOT (hot/cold desert)
land_noBW = land & (~desert)

# Apply the mask back to the original dataset variable:
# Option A (recommended for a "mask-style" dataset): set non-land (or removed desert) to NaN
da2_noBW = xr.where(land_noBW, 1.0, np.nan)

# If the original was binary 0/1, you may prefer:
# da2_noBW = xr.where(land_noBW, 1, 0).astype(np.uint8)

# Put the modified 2D slice back into ds as a NEW variable
new_vname = f"{vname}_noBW"
ds_out = ds.copy()

for obj in [ds_out]:
    if "spatial_ref" in obj:
        ds_out = ds_out.drop_vars("spatial_ref", errors="ignore")
    if "spatial_ref" in obj.coords:
        ds_out = ds_out.drop_vars("spatial_ref", errors="ignore")

# If original has extra dims (e.g., time), broadcast the 2D mask across them
if reduce_dims:
    # Create a full-sized mask matching da
    # land_noBW is (lat, lon); expand to other dims
    full_mask = land_noBW
    for d in reduce_dims:
        full_mask = full_mask.expand_dims({d: ds_out[d]})
    # Reorder dims to match da
    full_mask = full_mask.transpose(*da.dims)
    ds_out[new_vname] = da.where(full_mask)
else:
    ds_out[new_vname] = da2_noBW

# Add minimal metadata
ds_out[new_vname].attrs.update({
    "long_name": f"{vname} with Köppen–Geiger hot/cold deserts removed (BWh={HOT_DESERT_CODE}, BWk={COLD_DESERT_CODE})",
    "comment": "Deserts identified from Köppen–Geiger 1961–1990 1km; resampled to 0.5° by nearest-neighbor."
})

# -----------------------------
# 4) Save
# -----------------------------
# Use compression if desired (netCDF4)
encoding = {new_vname: {"zlib": True, "complevel": 4}}
ds_out.to_netcdf(NC_OUT, encoding=encoding)

print("Done.")
print("Input NC :", NC_IN)
print("KG TIFF  :", KG_TIF)
print("Output NC:", NC_OUT)
print("New var  :", new_vname)

