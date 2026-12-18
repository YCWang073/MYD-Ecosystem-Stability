"""
Figure S7: Spatial comparison of long-term NDVI and kNDVI.

Panel map:
  a. Long-term mean NDVI from the merged product.
  b. Long-term mean kNDVI calculated as tanh(NDVI^2).
  c. Spatial agreement of low/high NDVI and kNDVI pixels.
  d. Difference in spatial percentile rank between kNDVI and NDVI.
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
from matplotlib.colors import BoundaryNorm, LinearSegmentedColormap, ListedColormap
from matplotlib.patches import Patch


warnings.filterwarnings("ignore", category=UserWarning)


ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "res" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

NDVI_MERGED_NC = ROOT / "res" / "NDVI_MERGED.nc"

OUT_BASE = OUT_DIR / "FigureS7_ndvi_kndvi_geographic_comparison_Nature"
SOURCE_GRID = OUT_DIR / "FigureS7_ndvi_kndvi_geographic_grid.csv"
SOURCE_SUMMARY = OUT_DIR / "FigureS7_ndvi_kndvi_geographic_summary.csv"

TIME_START = "1981-06-01"
TIME_END = "2022-12-31"
LOW_QUANTILE = 0.20
HIGH_QUANTILE = 0.80

NDVI_BINS = np.array([-0.20, -0.10, 0.0, 0.10, 0.20, 0.30, 0.40, 0.50, 0.60, 0.70, 0.80], dtype=float)
KNDVI_BINS = np.array([0.00, 0.02, 0.05, 0.08, 0.12, 0.16, 0.20, 0.25, 0.30, 0.36, 0.45], dtype=float)
RANK_DIFF_BINS = np.array([-20, -15, -10, -5, -2, 0, 2, 5, 10, 15, 20], dtype=float)

NDVI_CMAP = LinearSegmentedColormap.from_list(
    "ndvi_mean",
    ["#F2F0E7", "#D6D19B", "#A9C982", "#62A77A", "#2F7E73", "#1F4A62"],
    N=len(NDVI_BINS) - 1,
)
KNDVI_CMAP = LinearSegmentedColormap.from_list(
    "kndvi_mean",
    ["#F5F2E9", "#DAD69E", "#ADC97A", "#69A96E", "#2F806F", "#18485F"],
    N=len(KNDVI_BINS) - 1,
)
RANK_DIFF_CMAP = LinearSegmentedColormap.from_list(
    "kndvi_ndvi_rank_diff",
    ["#1F4E79", "#5F8FB8", "#C8DCE8", "#F6F6F2", "#DDAA6A", "#AA5149", "#6F2635"],
    N=len(RANK_DIFF_BINS) - 1,
)

AGREEMENT_LABELS = {
    0: "Other",
    1: "Low in both",
    2: "High in both",
    3: "NDVI-only extreme",
    4: "kNDVI-only extreme",
}
AGREEMENT_COLORS = {
    0: "#E7E7E7",
    1: "#5F8FB8",
    2: "#2F806F",
    3: "#C98735",
    4: "#A65A6A",
}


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
            "legend.fontsize": 5.2,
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


def percentile_rank(values: np.ndarray) -> np.ndarray:
    out = np.full(values.shape, np.nan, dtype=float)
    mask = np.isfinite(values)
    out[mask] = pd.Series(values[mask]).rank(pct=True, method="average").to_numpy(dtype=float) * 100.0
    return out


def load_maps() -> tuple[dict[str, xr.DataArray], pd.DataFrame]:
    with xr.open_dataset(NDVI_MERGED_NC) as ds:
        if "ndvi" not in ds:
            raise ValueError("NDVI_MERGED.nc does not contain variable 'ndvi'.")
        ndvi = ds["ndvi"].sel(time=slice(TIME_START, TIME_END)).astype("float32")
        ndvi = ndvi.where((ndvi >= -1.0) & (ndvi <= 1.0))
        kndvi = np.tanh(ndvi**2)
        valid_count = ndvi.notnull().sum(dim="time").load()
        ndvi_mean = ndvi.mean(dim="time", skipna=True).where(valid_count > 0).load()
        kndvi_mean = kndvi.mean(dim="time", skipna=True).where(valid_count > 0).load()

    ndvi_mean.name = "NDVI_LongtermMean"
    kndvi_mean.name = "kNDVI_LongtermMean"

    ndvi_values = ndvi_mean.to_numpy()
    kndvi_values = kndvi_mean.to_numpy()
    common = np.isfinite(ndvi_values) & np.isfinite(kndvi_values)

    ndvi_rank = percentile_rank(ndvi_values)
    kndvi_rank = percentile_rank(kndvi_values)
    rank_diff = kndvi_rank - ndvi_rank

    ndvi_low = float(np.nanquantile(ndvi_values[common], LOW_QUANTILE))
    ndvi_high = float(np.nanquantile(ndvi_values[common], HIGH_QUANTILE))
    kndvi_low = float(np.nanquantile(kndvi_values[common], LOW_QUANTILE))
    kndvi_high = float(np.nanquantile(kndvi_values[common], HIGH_QUANTILE))

    low_ndvi = ndvi_values <= ndvi_low
    high_ndvi = ndvi_values >= ndvi_high
    low_kndvi = kndvi_values <= kndvi_low
    high_kndvi = kndvi_values >= kndvi_high

    agreement = np.full(ndvi_values.shape, np.nan, dtype=float)
    agreement[common] = 0
    agreement[common & low_ndvi & low_kndvi] = 1
    agreement[common & high_ndvi & high_kndvi] = 2
    agreement[common & ((low_ndvi | high_ndvi) & ~(low_kndvi | high_kndvi))] = 3
    agreement[common & ((low_kndvi | high_kndvi) & ~(low_ndvi | high_ndvi))] = 4

    maps = {
        "NDVI_LongtermMean": ndvi_mean,
        "kNDVI_LongtermMean": kndvi_mean,
        "NDVI_RankPercent": xr.DataArray(ndvi_rank, coords=ndvi_mean.coords, dims=ndvi_mean.dims),
        "kNDVI_RankPercent": xr.DataArray(kndvi_rank, coords=ndvi_mean.coords, dims=ndvi_mean.dims),
        "kNDVI_Minus_NDVI_RankPP": xr.DataArray(rank_diff, coords=ndvi_mean.coords, dims=ndvi_mean.dims),
        "Agreement_Class": xr.DataArray(agreement, coords=ndvi_mean.coords, dims=ndvi_mean.dims),
        "Valid_Months": valid_count,
    }

    summary = summarize_maps(maps, ndvi_low, ndvi_high, kndvi_low, kndvi_high)
    export_source_grid(maps)
    return maps, summary


def summarize_maps(
    maps: dict[str, xr.DataArray],
    ndvi_low: float,
    ndvi_high: float,
    kndvi_low: float,
    kndvi_high: float,
) -> pd.DataFrame:
    rows = []
    for label in ["NDVI_LongtermMean", "kNDVI_LongtermMean", "kNDVI_Minus_NDVI_RankPP"]:
        da = maps[label]
        values = da.to_numpy()
        finite = np.isfinite(values)
        rows.append(
            {
                "Layer": label,
                "Valid_pixels": int(finite.sum()),
                "Area_weighted_mean": area_weighted_mean(da) if label != "kNDVI_Minus_NDVI_RankPP" else np.nan,
                "Median": unweighted_quantile(da, 50),
                "Q01": unweighted_quantile(da, 1),
                "Q05": unweighted_quantile(da, 5),
                "Q95": unweighted_quantile(da, 95),
                "Q99": unweighted_quantile(da, 99),
                "NDVI_low_q20": ndvi_low,
                "NDVI_high_q80": ndvi_high,
                "kNDVI_low_q20": kndvi_low,
                "kNDVI_high_q80": kndvi_high,
            }
        )

    ndvi = maps["NDVI_LongtermMean"].to_numpy()
    kndvi = maps["kNDVI_LongtermMean"].to_numpy()
    common = np.isfinite(ndvi) & np.isfinite(kndvi)
    rows.append(
        {
            "Layer": "NDVI_kNDVI_spatial_correlation",
            "Valid_pixels": int(common.sum()),
            "Area_weighted_mean": np.nan,
            "Median": float(np.corrcoef(ndvi[common], kndvi[common])[0, 1]),
            "Q01": np.nan,
            "Q05": np.nan,
            "Q95": np.nan,
            "Q99": np.nan,
            "NDVI_low_q20": ndvi_low,
            "NDVI_high_q80": ndvi_high,
            "kNDVI_low_q20": kndvi_low,
            "kNDVI_high_q80": kndvi_high,
        }
    )

    agreement = maps["Agreement_Class"].to_numpy()
    finite = np.isfinite(agreement)
    total = int(finite.sum())
    for code, label in AGREEMENT_LABELS.items():
        count = int(np.sum(agreement[finite] == code))
        rows.append(
            {
                "Layer": f"Agreement_{label}",
                "Valid_pixels": count,
                "Area_weighted_mean": np.nan,
                "Median": count / total if total else np.nan,
                "Q01": np.nan,
                "Q05": np.nan,
                "Q95": np.nan,
                "Q99": np.nan,
                "NDVI_low_q20": ndvi_low,
                "NDVI_high_q80": ndvi_high,
                "kNDVI_low_q20": kndvi_low,
                "kNDVI_high_q80": kndvi_high,
            }
        )

    summary = pd.DataFrame(rows)
    summary.to_csv(SOURCE_SUMMARY, index=False)
    return summary


def export_source_grid(maps: dict[str, xr.DataArray]) -> None:
    reference = maps["NDVI_LongtermMean"]
    lat = reference["lat"].to_numpy().astype(float)
    lon = reference["lon"].to_numpy().astype(float)
    lat2d, lon2d = np.meshgrid(lat, lon, indexing="ij")

    source = pd.DataFrame(
        {
            "Lat": lat2d.ravel(),
            "Lon": lon2d.ravel(),
            "LongtermMean_NDVI": maps["NDVI_LongtermMean"].to_numpy().ravel(),
            "LongtermMean_kNDVI": maps["kNDVI_LongtermMean"].to_numpy().ravel(),
            "NDVI_RankPercent": maps["NDVI_RankPercent"].to_numpy().ravel(),
            "kNDVI_RankPercent": maps["kNDVI_RankPercent"].to_numpy().ravel(),
            "kNDVI_Minus_NDVI_RankPP": maps["kNDVI_Minus_NDVI_RankPP"].to_numpy().ravel(),
            "Agreement_Class": maps["Agreement_Class"].to_numpy().ravel(),
            "Agreement_Label": [
                AGREEMENT_LABELS.get(int(v), None) if np.isfinite(v) else None
                for v in maps["Agreement_Class"].to_numpy().ravel()
            ],
            "Valid_Months": maps["Valid_Months"].to_numpy().ravel(),
        }
    )
    value_cols = ["LongtermMean_NDVI", "LongtermMean_kNDVI", "kNDVI_Minus_NDVI_RankPP"]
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


def add_agreement_legend(ax) -> None:
    handles = [
        Patch(facecolor=AGREEMENT_COLORS[code], edgecolor="none", label=label)
        for code, label in AGREEMENT_LABELS.items()
    ]
    legend = ax.legend(
        handles=handles,
        loc="lower left",
        bbox_to_anchor=(0.04, 0.04),
        handlelength=0.90,
        handletextpad=0.35,
        labelspacing=0.28,
        borderpad=0.35,
        fontsize=5.0,
        frameon=True,
    )
    legend.get_frame().set_facecolor("white")
    legend.get_frame().set_alpha(0.82)
    legend.get_frame().set_linewidth(0.0)


def build_figure() -> plt.Figure:
    configure_style()
    maps, _summary = load_maps()

    lat = maps["NDVI_LongtermMean"]["lat"].to_numpy().astype(float)
    lon = maps["NDVI_LongtermMean"]["lon"].to_numpy().astype(float)
    lat_edges = edges_from_centers(lat)
    lon_edges = edges_from_centers(lon)

    ndvi_norm = BoundaryNorm(NDVI_BINS, NDVI_CMAP.N, clip=True)
    kndvi_norm = BoundaryNorm(KNDVI_BINS, KNDVI_CMAP.N, clip=True)
    agreement_cmap = ListedColormap([AGREEMENT_COLORS[i] for i in range(len(AGREEMENT_LABELS))])
    agreement_cmap.set_bad((1, 1, 1, 0))
    agreement_norm = BoundaryNorm(np.arange(-0.5, len(AGREEMENT_LABELS) + 0.5, 1), agreement_cmap.N)
    rank_norm = BoundaryNorm(RANK_DIFF_BINS, RANK_DIFF_CMAP.N, clip=True)

    fig = plt.figure(figsize=(mm_to_in(183), mm_to_in(120)), dpi=600)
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
        maps["NDVI_LongtermMean"].to_numpy(),
        NDVI_CMAP,
        ndvi_norm,
    )
    panel_title(axes[0], "a", "Long-term mean NDVI")

    mesh_kndvi = plot_map(
        axes[1],
        lon_edges,
        lat_edges,
        maps["kNDVI_LongtermMean"].to_numpy(),
        KNDVI_CMAP,
        kndvi_norm,
    )
    panel_title(axes[1], "b", "Long-term mean kNDVI")

    plot_map(
        axes[2],
        lon_edges,
        lat_edges,
        maps["Agreement_Class"].to_numpy(),
        agreement_cmap,
        agreement_norm,
    )
    panel_title(axes[2], "c", "Agreement of low/high NDVI and kNDVI pixels")
    add_agreement_legend(axes[2])

    mesh_rank = plot_map(
        axes[3],
        lon_edges,
        lat_edges,
        maps["kNDVI_Minus_NDVI_RankPP"].to_numpy(),
        RANK_DIFF_CMAP,
        rank_norm,
    )
    panel_title(axes[3], "d", "kNDVI minus NDVI spatial percentile rank")

    add_colorbar(
        fig,
        mesh_ndvi,
        [0.120, 0.066, 0.215, 0.014],
        "Mean NDVI",
        [0.0, 0.2, 0.4, 0.6, 0.8],
        extend="both",
    )
    add_colorbar(
        fig,
        mesh_kndvi,
        [0.405, 0.066, 0.215, 0.014],
        "Mean kNDVI",
        [0.0, 0.1, 0.2, 0.3, 0.45],
        extend="max",
    )
    add_colorbar(
        fig,
        mesh_rank,
        [0.690, 0.066, 0.215, 0.014],
        "Rank difference (percentage points)",
        [-20, -10, -2, 0, 10, 20],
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
