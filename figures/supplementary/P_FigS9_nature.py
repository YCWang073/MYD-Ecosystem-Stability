"""
Figure S9: Spatial comparison of dur13_gap2 and dur13_gap3 MYD definitions
against the Chen-style annual MYD reference.

Panel map:
  a. Annual MYD exposure.
  b. dur13_gap2 monthly-December exposure.
  c. dur13_gap3 monthly-December exposure.
  d. dur13_gap2 mismatch against annual MYD.
  e. dur13_gap3 mismatch against annual MYD.
  f. Additional mismatch introduced by gap3 relative to gap2.
"""

from __future__ import annotations

from pathlib import Path
import warnings

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib as mpl

mpl.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr
from matplotlib.colors import BoundaryNorm, LinearSegmentedColormap, TwoSlopeNorm


warnings.filterwarnings("ignore", category=UserWarning)


ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "res" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

MYD_DIR = ROOT / "res" / "MYDs"
COMPARE_CSV = MYD_DIR / "MYD_compare" / "candidate_summary_all.csv"
ANNUAL_NC = MYD_DIR / "MYD_Event_Annual.nc"
GAP2_NC = MYD_DIR / "MYD_Event_dur13_gap2.nc"
GAP3_NC = MYD_DIR / "MYD_Event_dur13_gap3.nc"
EVENT_VAR = "event_id"

OUT_BASE = OUT_DIR / "FigureS9_gap2_gap3_spatial_agreement_Nature"
SOURCE_GRID = OUT_DIR / "FigureS9_gap2_gap3_spatial_agreement_grid.csv"
SOURCE_SUMMARY = OUT_DIR / "FigureS9_gap2_gap3_spatial_agreement_summary.csv"

EXPOSURE_BINS = np.array([1, 2, 3, 4, 5, 6, 7, 8, 10, 15, 20], dtype=float)
MISMATCH_BINS = np.array([1, 2, 3, 4, 5, 6, 8], dtype=float)

EXPOSURE_CMAP = LinearSegmentedColormap.from_list(
    "myd_exposure_years",
    ["#F5F6EC", "#D9E3C4", "#A9C68D", "#6AA083", "#2E6F73", "#1D405F"],
    N=len(EXPOSURE_BINS) - 1,
)
MISMATCH_CMAP = LinearSegmentedColormap.from_list(
    "myd_mismatch_years",
    ["#F6F3EC", "#E7D9B8", "#D9AE72", "#C87853", "#934A4E", "#4E2B4E"],
    N=len(MISMATCH_BINS) - 1,
)
ADVANTAGE_CMAP = LinearSegmentedColormap.from_list(
    "gap2_mismatch_advantage",
    ["#4B6F9D", "#AFC4D7", "#F7F7F2", "#E2B767", "#A64E48"],
)


def mm_to_in(value: float) -> float:
    return value / 25.4


def configure_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "font.size": 6.4,
            "axes.titlesize": 7.0,
            "axes.labelsize": 6.1,
            "xtick.labelsize": 5.4,
            "ytick.labelsize": 5.4,
            "legend.fontsize": 5.4,
            "axes.linewidth": 0.45,
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def edges_from_centers(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    step = float(np.nanmedian(np.diff(values)))
    return np.concatenate([[values[0] - step / 2.0], values[:-1] + step / 2.0, [values[-1] + step / 2.0]])


def panel_title(ax, label: str, title: str, y: float = 1.016) -> None:
    ax.text(
        0.0,
        y,
        label,
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=8.0,
        fontweight="bold",
        color="black",
    )
    ax.text(
        0.060,
        y,
        title,
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=6.9,
        fontweight="bold",
        color="black",
    )


def plot_world_base(ax) -> None:
    LAT_MIN = -60.0
    LAT_MAX = 82.0
    ax.set_extent([-180, 180, LAT_MIN, LAT_MAX], crs=ccrs.PlateCarree())
    ax.add_feature(cfeature.OCEAN, facecolor="#F8F8F8", zorder=0)
    ax.add_feature(cfeature.LAND, facecolor="#FFFFFF", edgecolor="none", zorder=0)
    ax.coastlines(linewidth=0.28, color="0.25", zorder=4)
    ax.add_feature(cfeature.BORDERS, linewidth=0.10, edgecolor="0.58", alpha=0.50, zorder=4)
    ax.gridlines(
        draw_labels=False,
        linewidth=0.13,
        color="0.76",
        alpha=0.35,
        linestyle="--",
    )


def as_integer_year_coord(da: xr.DataArray) -> xr.DataArray:
    year = da.coords["year"]
    if np.issubdtype(year.dtype, np.datetime64):
        years = year.dt.year.values.astype(np.int64)
    else:
        years = np.asarray(year.values, dtype=np.int64)
    return da.assign_coords(year=years)


def load_annual_cube(path: Path) -> xr.DataArray:
    with xr.open_dataset(path) as ds:
        if EVENT_VAR not in ds:
            raise ValueError(f"{path.name} does not contain variable {EVENT_VAR!r}.")
        da = ds[EVENT_VAR].transpose("year", "lat", "lon")
        da = as_integer_year_coord(da).load()
    return da


def load_monthly_december_cube(path: Path) -> xr.DataArray:
    with xr.open_dataset(path) as ds:
        if EVENT_VAR not in ds:
            raise ValueError(f"{path.name} does not contain variable {EVENT_VAR!r}.")
        monthly = ds[EVENT_VAR].transpose("time", "lat", "lon")
        dec = monthly.sel(time=monthly["time"].dt.month == 12)
        years = dec["time"].dt.year.values.astype(np.int64)
        dec = dec.assign_coords(year=("time", years)).swap_dims({"time": "year"})
        if "time" in dec.coords:
            dec = dec.drop_vars("time")
        dec = dec.transpose("year", "lat", "lon").load()
    return dec


def pixel_area_2d(lat: np.ndarray, lon: np.ndarray) -> xr.DataArray:
    radius_km = 6371.0
    dlat = abs(float(np.nanmedian(np.diff(lat)))) if len(lat) > 1 else 0.5
    dlon = abs(float(np.nanmedian(np.diff(lon)))) if len(lon) > 1 else 0.5
    area_lat = (radius_km**2) * np.deg2rad(dlat) * np.deg2rad(dlon) * np.cos(np.deg2rad(lat))
    area = np.repeat(area_lat[:, None], len(lon), axis=1)
    return xr.DataArray(area, coords={"lat": lat, "lon": lon}, dims=("lat", "lon"), name="area_km2")


def mask_zero(da: xr.DataArray) -> xr.DataArray:
    return da.where(da != 0)


def load_maps() -> tuple[dict[str, xr.DataArray], pd.DataFrame]:
    annual = load_annual_cube(ANNUAL_NC)
    gap2 = load_monthly_december_cube(GAP2_NC)
    gap3 = load_monthly_december_cube(GAP3_NC)
    annual, gap2, gap3 = xr.align(annual, gap2, gap3, join="inner")

    annual_mask = annual > 0
    gap2_mask = gap2 > 0
    gap3_mask = gap3 > 0

    maps = {
        "Annual_Exposure_Years": annual_mask.sum(dim="year").astype(float),
        "Gap2_Exposure_Years": gap2_mask.sum(dim="year").astype(float),
        "Gap3_Exposure_Years": gap3_mask.sum(dim="year").astype(float),
        "Gap2_FalsePositive_Years": (gap2_mask & ~annual_mask).sum(dim="year").astype(float),
        "Gap2_FalseNegative_Years": (annual_mask & ~gap2_mask).sum(dim="year").astype(float),
        "Gap3_FalsePositive_Years": (gap3_mask & ~annual_mask).sum(dim="year").astype(float),
        "Gap3_FalseNegative_Years": (annual_mask & ~gap3_mask).sum(dim="year").astype(float),
    }
    maps["Gap2_Mismatch_Years"] = maps["Gap2_FalsePositive_Years"] + maps["Gap2_FalseNegative_Years"]
    maps["Gap3_Mismatch_Years"] = maps["Gap3_FalsePositive_Years"] + maps["Gap3_FalseNegative_Years"]
    maps["Gap2_Mismatch_Advantage_Years"] = maps["Gap3_Mismatch_Years"] - maps["Gap2_Mismatch_Years"]

    summary = summarize_maps(maps, annual_mask, gap2_mask, gap3_mask)
    export_source_grid(maps)
    return maps, summary


def summarize_maps(
    maps: dict[str, xr.DataArray],
    annual_mask: xr.DataArray,
    gap2_mask: xr.DataArray,
    gap3_mask: xr.DataArray,
) -> pd.DataFrame:
    lat = annual_mask["lat"].to_numpy().astype(float)
    lon = annual_mask["lon"].to_numpy().astype(float)
    area = pixel_area_2d(lat, lon).to_numpy()
    candidate_metrics = pd.read_csv(COMPARE_CSV).dropna(subset=["candidate"]).set_index("candidate")

    rows: list[dict[str, float | str | int]] = []
    for label, cand_mask in [("dur13_gap2", gap2_mask), ("dur13_gap3", gap3_mask)]:
        ref = annual_mask.to_numpy()
        cand = cand_mask.to_numpy()
        fp = cand & ~ref
        fn = ref & ~cand
        mismatch = fp | fn
        fp_area_time = float(sum(area[fp[i]].sum() for i in range(fp.shape[0])))
        fn_area_time = float(sum(area[fn[i]].sum() for i in range(fn.shape[0])))
        mismatch_area_time = float(sum(area[mismatch[i]].sum() for i in range(mismatch.shape[0])))
        row = {
            "Definition": label,
            "False_positive_area_time_km2yr": fp_area_time,
            "False_negative_area_time_km2yr": fn_area_time,
            "Mismatch_area_time_km2yr": mismatch_area_time,
            "False_positive_fraction_of_mismatch": fp_area_time / mismatch_area_time if mismatch_area_time else np.nan,
            "Valid_years": int(ref.shape[0]),
        }
        for metric in [
            "monthly_dec_n_events",
            "global_IoU",
            "global_precision",
            "global_recall",
            "global_F1",
            "mean_yearly_IoU",
            "mean_yearly_F1",
            "area_time_relative_bias",
            "closeness_score",
        ]:
            row[metric] = float(candidate_metrics.loc[label, metric])
        rows.append(row)

    advantage = maps["Gap2_Mismatch_Advantage_Years"].to_numpy()
    rows.append(
        {
            "Definition": "gap3_minus_gap2_mismatch_years",
            "False_positive_area_time_km2yr": np.nan,
            "False_negative_area_time_km2yr": np.nan,
            "Mismatch_area_time_km2yr": np.nan,
            "False_positive_fraction_of_mismatch": np.nan,
            "Valid_years": int(annual_mask.sizes["year"]),
            "Pixels_where_gap2_has_lower_mismatch": int(np.count_nonzero(advantage > 0)),
            "Pixels_where_gap3_has_lower_mismatch": int(np.count_nonzero(advantage < 0)),
            "Net_mismatch_year_advantage_for_gap2": float(np.nansum(advantage)),
        }
    )

    summary = pd.DataFrame(rows)
    summary.to_csv(SOURCE_SUMMARY, index=False)
    return summary


def export_source_grid(maps: dict[str, xr.DataArray]) -> None:
    reference = maps["Annual_Exposure_Years"]
    lat = reference["lat"].to_numpy()
    lon = reference["lon"].to_numpy()
    lon_grid, lat_grid = np.meshgrid(lon, lat)
    data = {"Lat": lat_grid.ravel(), "Lon": lon_grid.ravel()}
    for label, da in maps.items():
        data[label] = da.to_numpy().ravel()

    source = pd.DataFrame(data)
    value_cols = [col for col in source.columns if col not in {"Lat", "Lon"}]
    source = source[(source[value_cols] != 0).any(axis=1)].copy()
    source.to_csv(SOURCE_GRID, index=False)


def add_colorbar(
    fig: plt.Figure,
    mappable,
    cax_bounds: list[float],
    label: str,
    ticks: list[float],
    extend: str = "neither",
) -> None:
    cax = fig.add_axes(cax_bounds)
    cbar = fig.colorbar(mappable, cax=cax, orientation="horizontal", extend=extend)
    cbar.set_ticks(ticks)
    cbar.set_label(label, fontsize=5.8, labelpad=1.6)
    cbar.ax.tick_params(labelsize=5.2, length=1.8, width=0.35, pad=1.5)
    cbar.outline.set_linewidth(0.35)


def plot_map(
    ax,
    lon_edges: np.ndarray,
    lat_edges: np.ndarray,
    values: np.ndarray,
    cmap,
    norm,
) -> mpl.collections.QuadMesh:
    plot_world_base(ax)
    return ax.pcolormesh(
        lon_edges,
        lat_edges,
        values,
        transform=ccrs.PlateCarree(),
        cmap=cmap,
        norm=norm,
        shading="auto",
        rasterized=True,
        zorder=2,
    )


def build_figure() -> plt.Figure:
    configure_style()
    maps, _summary = load_maps()

    lat = maps["Annual_Exposure_Years"]["lat"].to_numpy().astype(float)
    lon = maps["Annual_Exposure_Years"]["lon"].to_numpy().astype(float)
    lat_edges = edges_from_centers(lat)
    lon_edges = edges_from_centers(lon)

    exposure_norm = BoundaryNorm(EXPOSURE_BINS, EXPOSURE_CMAP.N, clip=True)
    mismatch_norm = BoundaryNorm(MISMATCH_BINS, MISMATCH_CMAP.N, clip=True)
    advantage_norm = TwoSlopeNorm(vmin=-2.0, vcenter=0.0, vmax=3.0)

    fig = plt.figure(figsize=(mm_to_in(183), mm_to_in(90)), dpi=600)
    gs = fig.add_gridspec(
        2,
        3,
        left=0.014,
        right=0.988,
        top=0.935,
        bottom=0.190,
        wspace=0.022,
        hspace=0.082,
    )

    axes = [fig.add_subplot(gs[i, j], projection=ccrs.Robinson()) for i in range(2) for j in range(3)]

    mesh_exposure = plot_map(
        axes[0],
        lon_edges,
        lat_edges,
        mask_zero(maps["Annual_Exposure_Years"]).to_numpy(),
        EXPOSURE_CMAP,
        exposure_norm,
    )
    panel_title(axes[0], "a", "Annual MYD exposure")

    plot_map(
        axes[1],
        lon_edges,
        lat_edges,
        mask_zero(maps["Gap2_Exposure_Years"]).to_numpy(),
        EXPOSURE_CMAP,
        exposure_norm,
    )
    panel_title(axes[1], "b", "dur13_gap2 exposure")

    plot_map(
        axes[2],
        lon_edges,
        lat_edges,
        mask_zero(maps["Gap3_Exposure_Years"]).to_numpy(),
        EXPOSURE_CMAP,
        exposure_norm,
    )
    panel_title(axes[2], "c", "dur13_gap3 exposure")

    mesh_mismatch = plot_map(
        axes[3],
        lon_edges,
        lat_edges,
        mask_zero(maps["Gap2_Mismatch_Years"]).to_numpy(),
        MISMATCH_CMAP,
        mismatch_norm,
    )
    panel_title(axes[3], "d", "gap2 mismatch with annual")

    plot_map(
        axes[4],
        lon_edges,
        lat_edges,
        mask_zero(maps["Gap3_Mismatch_Years"]).to_numpy(),
        MISMATCH_CMAP,
        mismatch_norm,
    )
    panel_title(axes[4], "e", "gap3 mismatch with annual")

    mesh_advantage = plot_map(
        axes[5],
        lon_edges,
        lat_edges,
        mask_zero(maps["Gap2_Mismatch_Advantage_Years"]).to_numpy(),
        ADVANTAGE_CMAP,
        advantage_norm,
    )
    panel_title(axes[5], "f", "extra mismatch from gap3")

    add_colorbar(
        fig,
        mesh_exposure,
        [0.075, 0.105, 0.245, 0.015],
        "Exposure years",
        [1, 3, 5, 7, 10, 15, 20],
        extend="max",
    )
    add_colorbar(
        fig,
        mesh_mismatch,
        [0.382, 0.105, 0.245, 0.015],
        "Mismatch years",
        [1, 2, 3, 4, 6, 8],
        extend="max",
    )
    add_colorbar(
        fig,
        mesh_advantage,
        [0.700, 0.105, 0.235, 0.015],
        "Gap3 - gap2 mismatch years",
        [-2, -1, 0, 1, 2, 3],
    )
    return fig


def save_figure(fig: plt.Figure) -> None:
    fig.savefig(f"{OUT_BASE}.svg", dpi=600)
    fig.savefig(f"{OUT_BASE}.pdf", dpi=600)
    fig.savefig(f"{OUT_BASE}.png", dpi=300)
    fig.savefig(f"{OUT_BASE}.tiff", dpi=600)


def main() -> None:
    fig = build_figure()
    save_figure(fig)
    plt.close(fig)
    print(f"Saved {OUT_BASE}.svg")
    print(f"Saved {OUT_BASE}.pdf")
    print(f"Saved {OUT_BASE}.png")
    print(f"Saved {OUT_BASE}.tiff")
    print(f"Saved {SOURCE_GRID}")
    print(f"Saved {SOURCE_SUMMARY}")


if __name__ == "__main__":
    main()
