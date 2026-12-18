# Data sources and local inputs

The analysis uses public datasets. They are intentionally not bundled in this
repository. Download each dataset from its official provider and cite the
dataset version/DOI in any reuse. Access links were checked on 2026-12-18.

| Role | Dataset used | Version or coverage | Official source |
|---|---|---|---|
| Moisture background | Global Aridity Index and Potential Evapotranspiration Database | v3; 1970–2000 climate normals; 30 arc-sec | [Figshare DOI](https://doi.org/10.6084/M9.FIGSHARE.7504448.V5) |
| Drought index | Global SPEI database (SPEIbase) | v2.9; SPEI-12 input, clipped to 1981–2022 | [SPEI database](https://spei.csic.es/database.html); [DOI](https://doi.org/10.20350/DIGITALCSIC/15470) |
| Drought index | Hydro-JULES high-resolution SPEI products | MSWEP–GLEAM, MSWEP–hPET, CHIRPS–GLEAM, CHIRPS–hPET; 1981–2022 | [Dataset DOI](https://doi.org/10.5285/AC43DA11867243A1BB414E1637802DEC); [data paper DOI](https://doi.org/10.5194/essd-15-5449-2023) |
| Vegetation index | PKU GIMMS NDVI | v1.2 | [Zenodo DOI](https://doi.org/10.5281/ZENODO.8253971); [data paper DOI](https://doi.org/10.5194/essd-15-4181-2023) |
| Vegetation index | NASA MEaSUREs VIP Vegetation Indices Monthly Global 0.05Deg CMG | V004 / VIP30.004 | [NASA Earthdata product](https://www.earthdata.nasa.gov/data/catalog/lpcloud-vip30-004); [DOI](https://doi.org/10.5067/MEASURES/VIP/VIP30.004) |
| Vegetation index | NOAA CDR AVHRR NDVI | v5 | [NOAA product page](https://www.ncei.noaa.gov/products/climate-data-records/normalized-difference-vegetation-index); [DOI](https://doi.org/10.7289/V5ZG6QH9) |
| Vegetation index | NOAA CDR VIIRS NDVI | v1 | [NOAA product page](https://www.ncei.noaa.gov/products/climate-data-records/normalized-difference-vegetation-index); [DOI](https://doi.org/10.25921/GAKH-ST76) |

## Important source interpretation

CEDA published a corrected CHIRPS–GLEAM subset in March 2024 following model-run
errors in the original Hydro-JULES data. The local records have not established
whether the original or corrected subset was used. Check this provenance before
reproducing the ensemble; do not silently substitute one for the other.
The correction record is
https://catalogue.ceda.ac.uk/uuid/e652f0109f21401680bc3c0ac834a96e/.

The manuscript describes a three-product NDVI ensemble. The preprocessing
workflow combines PKU GIMMS, NASA VIP, and a NOAA monthly product assembled
from AVHRR and VIIRS records. AVHRR and VIIRS are therefore listed separately
above so that the product lineage is explicit. Confirm the exact temporal
availability and monthly selection rule before the final submission.

## Local ancillary inputs requiring confirmation

The following files are present in the working project but their authoritative
provider citation was not verified from the project records:

- `Pokhrel_NCC2021_ISIMIP_TWS_Fig1_tws_rej.nc` (0.5° land mask)
- `koppen_geiger_climatezones_1961_1990_1km.tif` (Köppen–Geiger classes)

Do not cite an inferred DOI. Add the original download URL, version, license,
and citation after the authors confirm the provenance. The derived
`Pokhrel_NCC2021_ISIMIP_TWS_Fig1_tws_rej_noBW.nc` is a local processed mask,
not an external source dataset.

## Expected local project layout

The original scripts expect inputs and intermediate products under the project
`res/` directory, including `SPEI_MERGED.nc`, `NDVI_MERGED.nc`,
`aridity_masks.nc`, and MYD event tables. These files are excluded from the
code release. A future release should provide a small configuration file or
documented path variables instead of relying on machine-specific paths.

