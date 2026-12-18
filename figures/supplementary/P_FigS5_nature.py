"""
Figure S5: Geographic comparison of NDVI ensemble averaging.

Panel map:
  a. Before averaging: member-mean long-term NDVI.
  b. After averaging: long-term NDVI from the merged ensemble mean.
  c. Product disagreement before averaging.
  d. Difference between merged and member-mean long-term NDVI.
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
from matplotlib.colors import BoundaryNorm, LinearSegmentedColormap


warnings.filterwarnings("ignore", category=UserWarning)


ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "res" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

NDVI_MEMBER_DIR = ROOT / "res" / "NDVI_BF_MERGE"
NDVI_MERGED_NC = ROOT / "res" / "NDVI_MERGED.nc"

OUT_BASE = OUT_DIR / "FigureS5_ndvi_ensemble_geographic_comparison_Nature"
SOURCE_GRID = OUT_DIR / "FigureS5_ndvi_longterm_mean_grid.csv"
SOURCE_SUMMARY = OUT_DIR / "FigureS5_ndvi_longterm_mean_summary.csv"

TIME_START = "1981-06-01"
TIME_END = "2022-12-31"
LAT_MIN = -60.0
LAT_MAX = 82.0
MIN_VALID_COVERAGE_OF_MEMBER_MAX = 0.50
MIN_MEMBER_COUNT_FOR_COMPARISON = 2

MEMBERS = [
    ("NOAA CDR", "NOAA_NDVI_MONTHLY_BF_MERGE.nc"),
    ("PKU GIMMS", "PKU_GIMMS_NDVI_MONTHLY_BF_MERGE.nc"),
    ("VIP30", "VIP-30_NDVI_MONTHLY_BF_MERGE.nc"),
]

NDVI_BINS = np.array([-0.20, -0.10, 0.0, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80], dtype=float)
SD_BINS = np.array([0, 0.02, 0.05, 0.08, 0.12, 0.16, 0.20, 0.25, 0.30, 0.35], dtype=float)
DIFF_BINS = np.array([-0.18, -0.12, -0.08, -0.04, -0.02, 0.02, 0.04, 0.08, 0.12, 0.18], dtype=float)

NDVI_CMAP = LinearSegmentedColormap.from_list(
    "ndvi_mean",
    ["#F2F0E7", "#D6D19B", "#A9C982", "#62A77A", "#2F7E73", "#1F4A62"],
    N=len(NDVI_BINS) - 1,
)
SD_CMAP = LinearSegmentedColormap.from_list(
    "ndvi_member_sd",
    ["#F8F8F8", "#D8DDE1", "#AEB8C4", "#7C8EA4", "#495A73"],
    N=len(SD_BINS) - 1,
)
DIFF_CMAP = LinearSegmentedColormap.from_list(
    "merged_minus_member_ndvi",
    ["#1F4E79", "#5D8DB8", "#C8DCE8", "#F6F6F2", "#DDAA6A", "#AA5149", "#6F2635"],
    N=len(DIFF_BINS) - 1,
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
            "legend.fontsize": 5.5,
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


def panel_title(ax, label: str, title: str, y: float = 1.012) -> None:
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
        0.043,
        y,
        title,
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=7.0,
        fontweight="bold",
        color="black",
    )


def plot_world_base(ax) -> None:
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


def ndvi_var_name(ds: xr.Dataset) -> str:
    if "ndvi" in ds.data_vars:
        return "ndvi"
    if "NDVI" in ds.data_vars:
        return "NDVI"
    raise ValueError(f"Dataset variables do not include ndvi/NDVI: {list(ds.data_vars)}")


def longterm_mean_ndvi(path: Path) -> tuple[xr.DataArray, int, xr.DataArray]:
    with xr.open_dataset(path) as ds:
        var_name = ndvi_var_name(ds)
        ndvi = ds[var_name].sel(time=slice(TIME_START, TIME_END)).astype(float)
        ndvi = ndvi.where((ndvi >= -1.0) & (ndvi <= 1.0))

        lat = ds["lat"].astype(float)
        weights = xr.DataArray(
            np.cos(np.deg2rad(lat.values)).clip(min=0),
            coords={"lat": ds["lat"]},
            dims=("lat",),
        )

        valid_area = ndvi.notnull().astype(float).weighted(weights).sum(dim=("lat", "lon")).load()
        max_valid_area = float(valid_area.max(skipna=True))
        if max_valid_area <= 0 or not np.isfinite(max_valid_area):
            coverage = xr.full_like(valid_area, np.nan, dtype=float)
        else:
            coverage = valid_area / max_valid_area

        low_coverage_months = int((coverage < MIN_VALID_COVERAGE_OF_MEMBER_MAX).sum(skipna=True))
        ndvi = ndvi.where(coverage >= MIN_VALID_COVERAGE_OF_MEMBER_MAX)
        valid_count = ndvi.notnull().sum(dim="time").load()
        mean_ndvi = ndvi.mean(dim="time", skipna=True).where(valid_count > 0).load()
        mean_ndvi.name = path.stem
        return mean_ndvi.astype(float), low_coverage_months, valid_count


def area_weighted_mean(da: xr.DataArray) -> float:
    lat = da["lat"].astype(float)
    weights = xr.DataArray(
        np.cos(np.deg2rad(lat.values)).clip(min=0),
        coords={"lat": da["lat"]},
        dims=("lat",),
    )
    return float(da.weighted(weights).mean(dim=("lat", "lon"), skipna=True))


def unweighted_quantile(da: xr.DataArray, q: float) -> float:
    values = da.to_numpy()
    values = values[np.isfinite(values)]
    if values.size == 0:
        return np.nan
    return float(np.nanpercentile(values, q))


def load_maps() -> tuple[dict[str, xr.DataArray], pd.DataFrame]:
    maps: dict[str, xr.DataArray] = {}
    low_coverage = {}
    valid_counts = {}
    for label, filename in MEMBERS:
        mean_ndvi, low_months, valid_count = longterm_mean_ndvi(NDVI_MEMBER_DIR / filename)
        maps[label] = mean_ndvi
        low_coverage[label] = low_months
        valid_counts[label] = valid_count

    merged_mean, merged_low_months, merged_valid_count = longterm_mean_ndvi(NDVI_MERGED_NC)
    maps["Merged_NDVI"] = merged_mean
    low_coverage["Merged_NDVI"] = merged_low_months
    valid_counts["Merged_NDVI"] = merged_valid_count

    member_stack = xr.concat(
        [maps[label] for label, _filename in MEMBERS],
        dim=pd.Index([label for label, _filename in MEMBERS], name="member"),
    )
    member_count = member_stack.notnull().sum(dim="member")
    comparison_mask = maps["Merged_NDVI"].notnull() & (member_count >= MIN_MEMBER_COUNT_FOR_COMPARISON)

    maps["Member_Mean"] = member_stack.mean(dim="member", skipna=True).where(comparison_mask)
    maps["Member_SD"] = member_stack.std(dim="member", skipna=True).where(comparison_mask)
    maps["Merged_Comparison"] = maps["Merged_NDVI"].where(comparison_mask)
    maps["Merged_Minus_MemberMean"] = (maps["Merged_Comparison"] - maps["Member_Mean"]).where(comparison_mask)
    maps["Member_Count"] = member_count.where(comparison_mask)

    summary = summarize_maps(maps, low_coverage, valid_counts)
    export_source_grid(maps)
    return maps, summary


def summarize_maps(
    maps: dict[str, xr.DataArray],
    low_coverage: dict[str, int],
    valid_counts: dict[str, xr.DataArray],
) -> pd.DataFrame:
    rows = []
    labels = [label for label, _filename in MEMBERS] + [
        "Member_Mean",
        "Merged_Comparison",
        "Member_SD",
        "Merged_Minus_MemberMean",
    ]
    for label in labels:
        da = maps[label]
        values = da.to_numpy()
        finite = np.isfinite(values)
        row = {
            "Layer": label,
            "Valid_pixels": int(finite.sum()),
            "Area_weighted_mean": area_weighted_mean(da),
            "Median": unweighted_quantile(da, 50),
            "Q05": unweighted_quantile(da, 5),
            "Q95": unweighted_quantile(da, 95),
            "Q99": unweighted_quantile(da, 99),
            "Low_coverage_months": low_coverage.get(label, np.nan),
            "Min_valid_coverage_of_member_max": MIN_VALID_COVERAGE_OF_MEMBER_MAX,
            "Min_member_count_for_comparison": MIN_MEMBER_COUNT_FOR_COMPARISON,
        }
        if label in valid_counts:
            count_values = valid_counts[label].to_numpy()
            count_values = count_values[np.isfinite(count_values) & finite]
            row["Median_valid_months_per_pixel"] = float(np.nanmedian(count_values)) if count_values.size else np.nan
        else:
            row["Median_valid_months_per_pixel"] = np.nan
        rows.append(row)

    summary = pd.DataFrame(rows)
    summary.to_csv(SOURCE_SUMMARY, index=False)
    return summary


def export_source_grid(maps: dict[str, xr.DataArray]) -> None:
    reference = maps["Merged_NDVI"]
    lat = reference["lat"].to_numpy().astype(float)
    lon = reference["lon"].to_numpy().astype(float)
    lat2d, lon2d = np.meshgrid(lat, lon, indexing="ij")

    data = {
        "Lat": lat2d.ravel(),
        "Lon": lon2d.ravel(),
    }
    for label, _filename in MEMBERS:
        data[f"{label}_LongtermMean_NDVI"] = maps[label].to_numpy().ravel()
    data["MemberMean_LongtermMean_NDVI"] = maps["Member_Mean"].to_numpy().ravel()
    data["Merged_LongtermMean_NDVI"] = maps["Merged_Comparison"].to_numpy().ravel()
    data["MemberSD_LongtermMean_NDVI"] = maps["Member_SD"].to_numpy().ravel()
    data["MergedMinusMemberMean_LongtermMean_NDVI"] = maps["Merged_Minus_MemberMean"].to_numpy().ravel()
    data["Member_Count"] = maps["Member_Count"].to_numpy().ravel()

    source = pd.DataFrame(data)
    value_cols = [col for col in source.columns if col not in {"Lat", "Lon", "Member_Count"}]
    source = source[source[value_cols].notna().any(axis=1)].copy()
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

    lat = maps["Merged_NDVI"]["lat"].to_numpy().astype(float)
    lon = maps["Merged_NDVI"]["lon"].to_numpy().astype(float)
    lat_edges = edges_from_centers(lat)
    lon_edges = edges_from_centers(lon)

    ndvi_norm = BoundaryNorm(NDVI_BINS, NDVI_CMAP.N, clip=True)
    sd_norm = BoundaryNorm(SD_BINS, SD_CMAP.N, clip=True)
    diff_norm = BoundaryNorm(DIFF_BINS, DIFF_CMAP.N, clip=True)

    fig = plt.figure(figsize=(mm_to_in(183), mm_to_in(108)), dpi=600)
    gs = fig.add_gridspec(
        2,
        2,
        left=0.020,
        right=0.985,
        top=0.925,
        bottom=0.135,
        wspace=0.030,
        hspace=0.095,
    )

    axes = [
        fig.add_subplot(gs[0, 0], projection=ccrs.Robinson()),
        fig.add_subplot(gs[0, 1], projection=ccrs.Robinson()),
        fig.add_subplot(gs[1, 0], projection=ccrs.Robinson()),
        fig.add_subplot(gs[1, 1], projection=ccrs.Robinson()),
    ]

    mesh_ndvi = plot_map(
        axes[0],
        lon_edges,
        lat_edges,
        maps["Member_Mean"].to_numpy(),
        NDVI_CMAP,
        ndvi_norm,
    )
    panel_title(axes[0], "a", "Before averaging: member-mean long-term NDVI")

    plot_map(
        axes[1],
        lon_edges,
        lat_edges,
        maps["Merged_Comparison"].to_numpy(),
        NDVI_CMAP,
        ndvi_norm,
    )
    panel_title(axes[1], "b", "After averaging: merged long-term NDVI")

    mesh_sd = plot_map(
        axes[2],
        lon_edges,
        lat_edges,
        maps["Member_SD"].to_numpy(),
        SD_CMAP,
        sd_norm,
    )
    panel_title(axes[2], "c", "Product disagreement before averaging")

    mesh_diff = plot_map(
        axes[3],
        lon_edges,
        lat_edges,
        maps["Merged_Minus_MemberMean"].to_numpy(),
        DIFF_CMAP,
        diff_norm,
    )
    panel_title(axes[3], "d", "Merged minus member-mean NDVI")

    add_colorbar(
        fig,
        mesh_ndvi,
        [0.075, 0.066, 0.310, 0.014],
        "Long-term mean NDVI",
        [0.0, 0.2, 0.4, 0.6, 0.8],
        extend="both",
    )
    add_colorbar(
        fig,
        mesh_sd,
        [0.460, 0.066, 0.195, 0.014],
        "SD",
        [0.0, 0.08, 0.16, 0.25, 0.35],
        extend="max",
    )
    add_colorbar(
        fig,
        mesh_diff,
        [0.732, 0.066, 0.210, 0.014],
        "Merged - member mean",
        [-0.18, -0.08, -0.02, 0.02, 0.08, 0.18],
        extend="both",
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
