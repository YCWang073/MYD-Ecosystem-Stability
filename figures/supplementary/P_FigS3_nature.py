"""
Figure S3: Geographic comparison of SPEI ensemble averaging.

Panel map:
  a. Before averaging: member-mean dry-month frequency.
  b. After averaging: dry-month frequency from the merged SPEI ensemble mean.
  c. Product disagreement before averaging.
  d. Difference between merged and member-mean dry-month frequency.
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

SPEI_MEMBER_DIR = ROOT / "res" / "SPEI12_BF_MERGE"
SPEI_MERGED_NC = ROOT / "res" / "SPEI_MERGED.nc"

OUT_BASE = OUT_DIR / "FigureS3_spei_ensemble_geographic_comparison_Nature"
SOURCE_GRID = OUT_DIR / "FigureS3_spei_dry_frequency_grid.csv"
SOURCE_SUMMARY = OUT_DIR / "FigureS3_spei_dry_frequency_summary.csv"

TIME_START = "1981-06-01"
TIME_END = "2022-12-31"
DRY_THRESHOLD = -1.1
LAT_MIN = -60.0
LAT_MAX = 82.0
MIN_VALID_COVERAGE_OF_MEMBER_MAX = 0.50
MIN_MEMBER_COUNT_FOR_COMPARISON = 2

MEMBERS = [
    ("SPEIbase", "SPEIbase_SPEI12_BF_MERGE.nc"),
    ("MSWEP-GLEAM", "MSWEP_GLEAM_SPEI12_BF_MERGE.nc"),
    ("MSWEP-hPET", "MSWEP_hPET_SPEI12_BF_MERGE.nc"),
    ("CHIRPS-GLEAM", "CHIRPS_GLEAM_SPEI12_BF_MERGE.nc"),
    ("CHIRPS-hPET", "CHIRPS_hPET_SPEI12_BF_MERGE.nc"),
]

DRY_BINS = np.array([0, 5, 10, 15, 20, 25, 30, 40, 50], dtype=float)
SD_BINS = np.array([0, 1, 2, 4, 6, 8, 10, 15, 20], dtype=float)
DIFF_BINS = np.array([-25, -10, -5, -1, 1, 5, 10, 25], dtype=float)

DRY_CMAP = LinearSegmentedColormap.from_list(
    "dry_frequency",
    ["#F7F9F9", "#D7E8E1", "#97C4C8", "#E1C56F", "#C8734C", "#7E2F3D"],
    N=len(DRY_BINS) - 1,
)
SD_CMAP = LinearSegmentedColormap.from_list(
    "member_sd",
    ["#F8F8F8", "#D9DDE2", "#AEB8C4", "#7C8EA4", "#485A73"],
    N=len(SD_BINS) - 1,
)
DIFF_CMAP = LinearSegmentedColormap.from_list(
    "merged_minus_member",
    ["#1F4E79", "#5F8FB8", "#C6DBE8", "#F6F6F2", "#DDAA6A", "#AA5149", "#6F2635"],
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


def dry_month_frequency(path: Path) -> tuple[xr.DataArray, int]:
    with xr.open_dataset(path) as ds:
        if "spei" not in ds:
            raise ValueError(f"{path.name} does not contain variable 'spei'.")
        spei = ds["spei"].sel(time=slice(TIME_START, TIME_END))
        lat = ds["lat"].astype(float)
        weights = xr.DataArray(
            np.cos(np.deg2rad(lat.values)).clip(min=0),
            coords={"lat": ds["lat"]},
            dims=("lat",),
        )

        valid_area = spei.notnull().astype(float).weighted(weights).sum(dim=("lat", "lon")).load()
        max_valid_area = float(valid_area.max(skipna=True))
        if max_valid_area <= 0 or not np.isfinite(max_valid_area):
            coverage = xr.full_like(valid_area, np.nan, dtype=float)
        else:
            coverage = valid_area / max_valid_area

        low_coverage_months = int((coverage < MIN_VALID_COVERAGE_OF_MEMBER_MAX).sum(skipna=True))
        spei = spei.where(coverage >= MIN_VALID_COVERAGE_OF_MEMBER_MAX)

        valid = spei.notnull()
        valid_count = valid.sum(dim="time").load()
        dry_count = (spei <= DRY_THRESHOLD).where(valid).sum(dim="time", skipna=True).load()
        frequency = (dry_count / valid_count).where(valid_count > 0)
        frequency.name = path.stem
        return frequency.astype(float), low_coverage_months


def area_weighted_mean_percent(da: xr.DataArray) -> float:
    lat = da["lat"].astype(float)
    weights = xr.DataArray(
        np.cos(np.deg2rad(lat.values)).clip(min=0),
        coords={"lat": da["lat"]},
        dims=("lat",),
    )
    return float((da * 100.0).weighted(weights).mean(dim=("lat", "lon"), skipna=True))


def unweighted_quantile_percent(da: xr.DataArray, q: float) -> float:
    values = (da * 100.0).to_numpy()
    values = values[np.isfinite(values)]
    if values.size == 0:
        return np.nan
    return float(np.nanpercentile(values, q))


def load_maps() -> tuple[dict[str, xr.DataArray], pd.DataFrame]:
    maps: dict[str, xr.DataArray] = {}
    low_coverage = {}
    for label, filename in MEMBERS:
        frequency, low_months = dry_month_frequency(SPEI_MEMBER_DIR / filename)
        maps[label] = frequency
        low_coverage[label] = low_months

    merged_frequency, merged_low_months = dry_month_frequency(SPEI_MERGED_NC)
    maps["Merged_SPEI"] = merged_frequency
    low_coverage["Merged_SPEI"] = merged_low_months

    member_stack = xr.concat(
        [maps[label] for label, _filename in MEMBERS],
        dim=pd.Index([label for label, _filename in MEMBERS], name="member"),
    )
    member_count = member_stack.notnull().sum(dim="member")
    comparison_mask = maps["Merged_SPEI"].notnull() & (member_count >= MIN_MEMBER_COUNT_FOR_COMPARISON)

    maps["Member_Mean"] = member_stack.mean(dim="member", skipna=True).where(comparison_mask)
    maps["Member_SD"] = member_stack.std(dim="member", skipna=True).where(comparison_mask)
    maps["Merged_Comparison"] = maps["Merged_SPEI"].where(comparison_mask)
    maps["Merged_Minus_MemberMean"] = (maps["Merged_Comparison"] - maps["Member_Mean"]).where(comparison_mask)
    maps["Member_Count"] = member_count.where(comparison_mask)

    summary = summarize_maps(maps, low_coverage)
    export_source_grid(maps)
    return maps, summary


def summarize_maps(maps: dict[str, xr.DataArray], low_coverage: dict[str, int]) -> pd.DataFrame:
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
        rows.append(
            {
                "Layer": label,
                "Valid_pixels": int(finite.sum()),
                "Area_weighted_mean_percent": area_weighted_mean_percent(da),
                "Median_percent": unweighted_quantile_percent(da, 50),
                "Q05_percent": unweighted_quantile_percent(da, 5),
                "Q95_percent": unweighted_quantile_percent(da, 95),
                "Q99_percent": unweighted_quantile_percent(da, 99),
                "Low_coverage_months": low_coverage.get(label, np.nan),
                "Dry_threshold": DRY_THRESHOLD,
                "Min_valid_coverage_of_member_max": MIN_VALID_COVERAGE_OF_MEMBER_MAX,
                "Min_member_count_for_comparison": MIN_MEMBER_COUNT_FOR_COMPARISON,
            }
        )
    summary = pd.DataFrame(rows)
    summary.to_csv(SOURCE_SUMMARY, index=False)
    return summary


def export_source_grid(maps: dict[str, xr.DataArray]) -> None:
    reference = maps["Merged_SPEI"]
    lat = reference["lat"].to_numpy().astype(float)
    lon = reference["lon"].to_numpy().astype(float)
    lat2d, lon2d = np.meshgrid(lat, lon, indexing="ij")

    data = {
        "Lat": lat2d.ravel(),
        "Lon": lon2d.ravel(),
    }
    for label, _filename in MEMBERS:
        data[f"{label}_DryFreq_percent"] = (maps[label].to_numpy().ravel() * 100.0)
    data["MemberMean_DryFreq_percent"] = maps["Member_Mean"].to_numpy().ravel() * 100.0
    data["Merged_DryFreq_percent"] = maps["Merged_Comparison"].to_numpy().ravel() * 100.0
    data["MemberSD_DryFreq_pp"] = maps["Member_SD"].to_numpy().ravel() * 100.0
    data["MergedMinusMemberMean_DryFreq_pp"] = maps["Merged_Minus_MemberMean"].to_numpy().ravel() * 100.0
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
    values_percent: np.ndarray,
    cmap,
    norm,
) -> mpl.collections.QuadMesh:
    plot_world_base(ax)
    return ax.pcolormesh(
        lon_edges,
        lat_edges,
        values_percent,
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

    lat = maps["Merged_SPEI"]["lat"].to_numpy().astype(float)
    lon = maps["Merged_SPEI"]["lon"].to_numpy().astype(float)
    lat_edges = edges_from_centers(lat)
    lon_edges = edges_from_centers(lon)

    dry_norm = BoundaryNorm(DRY_BINS, DRY_CMAP.N, clip=True)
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

    mesh_dry = plot_map(
        axes[0],
        lon_edges,
        lat_edges,
        maps["Member_Mean"].to_numpy() * 100.0,
        DRY_CMAP,
        dry_norm,
    )
    panel_title(axes[0], "a", "Before averaging: member-mean dry-month frequency")

    plot_map(
        axes[1],
        lon_edges,
        lat_edges,
        maps["Merged_Comparison"].to_numpy() * 100.0,
        DRY_CMAP,
        dry_norm,
    )
    panel_title(axes[1], "b", "After averaging: merged SPEI dry-month frequency")

    mesh_sd = plot_map(
        axes[2],
        lon_edges,
        lat_edges,
        maps["Member_SD"].to_numpy() * 100.0,
        SD_CMAP,
        sd_norm,
    )
    panel_title(axes[2], "c", "Product disagreement before averaging")

    mesh_diff = plot_map(
        axes[3],
        lon_edges,
        lat_edges,
        maps["Merged_Minus_MemberMean"].to_numpy() * 100.0,
        DIFF_CMAP,
        diff_norm,
    )
    panel_title(axes[3], "d", "Merged minus member-mean dry frequency")

    add_colorbar(
        fig,
        mesh_dry,
        [0.075, 0.066, 0.310, 0.014],
        "Dry-month frequency (%)",
        [0, 10, 20, 30, 40, 50],
    )
    add_colorbar(
        fig,
        mesh_sd,
        [0.460, 0.066, 0.195, 0.014],
        "SD (percentage points)",
        [0, 2, 6, 10, 20],
    )
    add_colorbar(
        fig,
        mesh_diff,
        [0.732, 0.066, 0.210, 0.014],
        "Merged - member mean (pp)",
        [-25, -10, -5, -1, 1, 5, 10, 25],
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
