"""
Figure S1: Global aridity zones used to stratify MYD stability analyses.

Panel map:
  a. Global aridity-index classes: AI < 0.2, semi-arid, humid.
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
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import Patch


warnings.filterwarnings("ignore", category=UserWarning)


ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "res" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

ARIDITY_MASKS_NC = ROOT / "res" / "aridity_masks.nc"

OUT_BASE = OUT_DIR / "FigureS1_global_aridity_zones_Nature"
SOURCE_GRID = OUT_DIR / "FigureS1_aridity_zone_grid.csv"
SOURCE_SUMMARY = OUT_DIR / "FigureS1_aridity_zone_summary.csv"

ZONE_ORDER = ["Arid_excluded", "Semi_arid", "Humid"]
ZONE_LABELS = {
    "Arid_excluded": "AI < 0.2",
    "Semi_arid": "Semi-arid\n0.2 <= AI < 0.65",
    "Humid": "Humid\nAI >= 0.65",
}
ZONE_CODES = {name: i for i, name in enumerate(ZONE_ORDER)}
ZONE_COLORS = {
    "Arid_excluded": "#D6D2C4",
    "Semi_arid": "#C99256",
    "Humid": "#4F8EA3",
}
LAT_MIN = -60.0
LAT_MAX = 82.0


def mm_to_in(value: float) -> float:
    return value / 25.4


def configure_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "font.size": 6.6,
            "axes.titlesize": 7.0,
            "legend.fontsize": 6.0,
            "axes.linewidth": 0.45,
            "legend.frameon": False,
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
    ax.set_title(title, fontsize=10.0, fontweight="bold", pad=5)


def plot_world_base(ax) -> None:
    ax.set_extent([-180, 180, LAT_MIN, LAT_MAX], crs=ccrs.PlateCarree())
    ax.add_feature(cfeature.OCEAN, facecolor="#F7F7F7", zorder=0)
    ax.add_feature(cfeature.LAND, facecolor="#FFFFFF", edgecolor="none", zorder=0)
    ax.coastlines(linewidth=0.32, color="0.25", zorder=3)
    ax.add_feature(cfeature.BORDERS, linewidth=0.11, edgecolor="0.55", alpha=0.55, zorder=3)
    ax.gridlines(
        draw_labels=False,
        linewidth=0.15,
        color="0.76",
        alpha=0.36,
        linestyle="--",
    )


def load_aridity_grid() -> tuple[np.ndarray, np.ndarray, np.ndarray, pd.DataFrame, pd.DataFrame]:
    ds = xr.open_dataset(ARIDITY_MASKS_NC)
    ai = ds["ai"].astype(float)
    lat = ds["lat"].to_numpy().astype(float)
    lon = ds["lon"].to_numpy().astype(float)

    grid = np.full(ai.shape, np.nan, dtype=float)
    ai_values = ai.to_numpy()
    valid = np.isfinite(ai_values)
    grid[valid & (ai_values < 0.2)] = ZONE_CODES["Arid_excluded"]
    grid[valid & (ai_values >= 0.2) & (ai_values < 0.65)] = ZONE_CODES["Semi_arid"]
    grid[valid & (ai_values >= 0.65)] = ZONE_CODES["Humid"]

    lat2d, lon2d = np.meshgrid(lat, lon, indexing="ij")
    zone_name = np.full(ai_values.shape, None, dtype=object)
    for name, code in ZONE_CODES.items():
        zone_name[grid == code] = name

    source = pd.DataFrame(
        {
            "Lat": lat2d[valid],
            "Lon": lon2d[valid],
            "AI": ai_values[valid],
            "Zone": zone_name[valid],
        }
    )

    area_weight = np.cos(np.deg2rad(source["Lat"].clip(-89.9, 89.9))).clip(lower=0)
    source["AreaWeight"] = area_weight
    summary = (
        source.groupby("Zone", observed=True)
        .agg(
            N_Pixels=("Zone", "size"),
            AreaWeight_Sum=("AreaWeight", "sum"),
            AI_Mean=("AI", "mean"),
            AI_Median=("AI", "median"),
        )
        .reindex(ZONE_ORDER)
        .reset_index()
    )
    summary["AreaWeight_Fraction"] = summary["AreaWeight_Sum"] / summary["AreaWeight_Sum"].sum()
    summary["Label"] = summary["Zone"].map(ZONE_LABELS)

    return lat, lon, grid, source, summary


def add_legend(fig: plt.Figure, summary: pd.DataFrame) -> None:
    handles = []
    for row in summary.itertuples(index=False):
        label = f"{row.Label} ({row.AreaWeight_Fraction * 100:.1f}%)"
        handles.append(Patch(facecolor=ZONE_COLORS[row.Zone], edgecolor="none", label=label))
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.515, 0.100),
        ncol=3,
        handlelength=1.05,
        columnspacing=1.35,
        handletextpad=0.40,
        fontsize=6.0,
        frameon=False,
    )


def export_source_data(source: pd.DataFrame, summary: pd.DataFrame) -> None:
    source.to_csv(SOURCE_GRID, index=False)
    summary.to_csv(SOURCE_SUMMARY, index=False)


def build_figure() -> plt.Figure:
    configure_style()
    lat, lon, grid, source, summary = load_aridity_grid()
    export_source_data(source, summary)

    lat_edges = edges_from_centers(lat)
    lon_edges = edges_from_centers(lon)
    cmap = ListedColormap([ZONE_COLORS[name] for name in ZONE_ORDER])
    cmap.set_bad((1, 1, 1, 0))
    norm = BoundaryNorm(np.arange(-0.5, len(ZONE_ORDER) + 0.5, 1), cmap.N)

    fig = plt.figure(figsize=(mm_to_in(183), mm_to_in(92)), dpi=600)
    ax = fig.add_axes([0.025, 0.090, 0.950, 0.800], projection=ccrs.Robinson())
    plot_world_base(ax)
    ax.pcolormesh(
        lon_edges,
        lat_edges,
        grid,
        transform=ccrs.PlateCarree(),
        cmap=cmap,
        norm=norm,
        shading="auto",
        rasterized=True,
        zorder=2,
    )
    panel_title(ax, "", "Global aridity zones used for moisture-background analyses", y=1.015)
    add_legend(fig, summary)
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
