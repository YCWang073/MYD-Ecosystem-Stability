"""
Figure S13: Spatial distribution of Event_ID x Pixel_ID samples retained by
the main ecological-stability scheme.

Panel map:
  a. All retained ecological MYD event-pixel samples per 0.5 deg pixel.
  b. State-ready event-pixel samples per 0.5 deg pixel.
  c. Latitudinal share of area-weighted sample support.
  d. Aridity-zone share of area-weighted sample support.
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
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter


warnings.filterwarnings("ignore", category=UserWarning)


ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "res" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

PIXEL_STABILITY_CSV = (
    ROOT
    / "res"
    / "selected_scheme_runs"
    / "B_lag18_rec0p0_stable3_ecom0p05_mindur6_pixel_stability.csv"
)
ARIDITY_MASKS_NC = ROOT / "res" / "aridity_masks.nc"

OUT_BASE = OUT_DIR / "FigureS13_main_scheme_event_pixel_sample_distribution_Nature"
SOURCE_GRID = OUT_DIR / "FigureS13_main_scheme_sample_spatial_grid.csv"
SOURCE_LAT = OUT_DIR / "FigureS13_main_scheme_latitudinal_profile.csv"
SOURCE_ZONE = OUT_DIR / "FigureS13_main_scheme_ai_zone_support.csv"
SOURCE_SUMMARY = OUT_DIR / "FigureS13_main_scheme_sample_summary.csv"

LAT_MIN = -60.0
LAT_MAX = 82.0
LAT_BAND_DEGREES = 5.0

COUNT_BOUNDS = np.array([1, 2, 3, 4, 5, 6, 8, 10, 12], dtype=float)
COUNT_TICKS = [1, 2, 3, 4, 5, 6, 8, 10, 11]

COUNT_CMAP = LinearSegmentedColormap.from_list(
    "event_pixel_count",
    ["#F7FAFA", "#DDEBE5", "#B9D2C6", "#80ACAB", "#477D99", "#244D70"],
)
ALL_COLOR = "#2F6F8F"
STATE_COLOR = "#B35C48"
GRID = "#D8D8D8"
PANEL_BG = "#FAFAFA"
NEUTRAL = "#303030"

ZONE_ORDER = ["AI < 0.2", "Semi-arid", "Humid"]
ZONE_COLORS = {
    "AI < 0.2": "#D6D2C4",
    "Semi-arid": "#C99256",
    "Humid": "#4F8EA3",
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
            "xtick.labelsize": 5.5,
            "ytick.labelsize": 5.5,
            "legend.fontsize": 5.5,
            "axes.linewidth": 0.45,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "legend.frameon": False,
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def as_bool(series: pd.Series) -> pd.Series:
    if pd.api.types.is_bool_dtype(series):
        return series.fillna(False)
    return series.astype(str).str.strip().str.lower().isin({"true", "1", "yes", "y"})


def require_columns(df: pd.DataFrame, cols: list[str], table_name: str) -> None:
    missing = [col for col in cols if col not in df.columns]
    if missing:
        raise ValueError(f"{table_name} is missing required columns: {missing}")


def edges_from_centers(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    step = float(np.nanmedian(np.diff(values)))
    return np.concatenate([[values[0] - step / 2.0], values[:-1] + step / 2.0, [values[-1] + step / 2.0]])


def panel_title(ax, label: str, title: str, y: float = 1.015) -> None:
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
        0.040,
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
    ax.coastlines(linewidth=0.30, color="0.25", zorder=4)
    ax.add_feature(cfeature.BORDERS, linewidth=0.10, edgecolor="0.58", alpha=0.50, zorder=4)
    ax.gridlines(
        draw_labels=False,
        linewidth=0.14,
        color="0.76",
        alpha=0.35,
        linestyle="--",
    )


def percent_formatter(value: float, _pos=None) -> str:
    return f"{value:.0f}%"


def count_formatter(value: float, _pos=None) -> str:
    return f"{value:.0f}"


def zone_from_ai(ai: pd.Series) -> pd.Series:
    zone = np.full(len(ai), "AI < 0.2", dtype=object)
    zone[(ai >= 0.2) & (ai < 0.65)] = "Semi-arid"
    zone[ai >= 0.65] = "Humid"
    zone[pd.isna(ai).to_numpy()] = np.nan
    return pd.Series(zone, index=ai.index, dtype="object")


def load_inputs() -> tuple[pd.DataFrame, np.ndarray, np.ndarray]:
    use_cols = [
        "Event_ID",
        "Lat",
        "Lon",
        "For_State_Analysis",
        "Rt_Resistance",
        "Rs_Resilience_for_state",
        "QC_Flag",
    ]
    pixel = pd.read_csv(PIXEL_STABILITY_CSV, usecols=use_cols).replace([np.inf, -np.inf], np.nan)
    require_columns(pixel, use_cols, "Pixel-level stability table")

    for col in ["Event_ID", "Lat", "Lon", "Rt_Resistance", "Rs_Resilience_for_state"]:
        pixel[col] = pd.to_numeric(pixel[col], errors="coerce")
    pixel = pixel[pixel["Event_ID"].notna() & pixel["Lat"].notna() & pixel["Lon"].notna()].copy()
    pixel["Event_ID"] = pixel["Event_ID"].astype(int)
    pixel["For_State_Analysis"] = as_bool(pixel["For_State_Analysis"])
    pixel["StateReady"] = (
        pixel["For_State_Analysis"]
        & pixel["Rt_Resistance"].notna()
        & pixel["Rs_Resilience_for_state"].notna()
        & (pixel["Rt_Resistance"] >= 0)
        & (pixel["Rs_Resilience_for_state"] > 0)
    )
    pixel["AreaWeight"] = np.cos(np.deg2rad(pixel["Lat"].clip(-89.9, 89.9))).clip(lower=0)

    ds = xr.open_dataset(ARIDITY_MASKS_NC)
    lat = ds["lat"].to_numpy().astype(float)
    lon = ds["lon"].to_numpy().astype(float)
    aridity = ds["ai"].to_dataframe().reset_index()[["lat", "lon", "ai"]]
    aridity = aridity.rename(columns={"lat": "Lat", "lon": "Lon", "ai": "AI"})
    aridity["LatKey"] = aridity["Lat"].round(2)
    aridity["LonKey"] = aridity["Lon"].round(2)
    aridity = aridity[["LatKey", "LonKey", "AI"]]

    pixel["LatKey"] = pixel["Lat"].round(2)
    pixel["LonKey"] = pixel["Lon"].round(2)
    pixel = pixel.merge(aridity, on=["LatKey", "LonKey"], how="left")
    pixel["AI_Zone"] = zone_from_ai(pixel["AI"])
    pixel = pixel.drop(columns=["LatKey", "LonKey"])
    return pixel, lat, lon


def summarize_pixels(pixel: pd.DataFrame) -> pd.DataFrame:
    all_group = (
        pixel.groupby(["Lat", "Lon"], observed=True)
        .agg(
            All_Samples=("Event_ID", "size"),
            All_Events=("Event_ID", "nunique"),
            AreaWeight=("AreaWeight", "first"),
            AI=("AI", "first"),
            AI_Zone=("AI_Zone", "first"),
        )
        .reset_index()
    )
    state_group = (
        pixel[pixel["StateReady"]]
        .groupby(["Lat", "Lon"], observed=True)
        .agg(
            State_Samples=("Event_ID", "size"),
            State_Events=("Event_ID", "nunique"),
        )
        .reset_index()
    )
    summary = all_group.merge(state_group, on=["Lat", "Lon"], how="left")
    for col in ["State_Samples", "State_Events"]:
        summary[col] = summary[col].fillna(0).astype(int)
    summary["State_Retention_Ratio"] = summary["State_Samples"] / summary["All_Samples"]
    return summary


def grids_from_pixel_summary(
    pixel_summary: pd.DataFrame,
    lat: np.ndarray,
    lon: np.ndarray,
) -> tuple[dict[str, np.ndarray], np.ndarray, np.ndarray]:
    lat_key_to_index = {round(float(value), 2): i for i, value in enumerate(lat)}
    lon_key_to_index = {round(float(value), 2): i for i, value in enumerate(lon)}

    grids = {
        "All_Samples": np.full((len(lat), len(lon)), np.nan, dtype=float),
        "State_Samples": np.full((len(lat), len(lon)), np.nan, dtype=float),
    }
    for row in pixel_summary.itertuples(index=False):
        lat_index = lat_key_to_index.get(round(float(row.Lat), 2))
        lon_index = lon_key_to_index.get(round(float(row.Lon), 2))
        if lat_index is None or lon_index is None:
            continue
        grids["All_Samples"][lat_index, lon_index] = float(row.All_Samples)
        if row.State_Samples > 0:
            grids["State_Samples"][lat_index, lon_index] = float(row.State_Samples)

    return grids, edges_from_centers(lat), edges_from_centers(lon)


def latitudinal_profile(pixel: pd.DataFrame) -> pd.DataFrame:
    edges = np.arange(LAT_MIN, LAT_MAX + LAT_BAND_DEGREES, LAT_BAND_DEGREES, dtype=float)
    profile = pixel[(pixel["Lat"] >= LAT_MIN) & (pixel["Lat"] < LAT_MAX)].copy()
    profile["LatBand"] = pd.cut(profile["Lat"], edges, right=False, include_lowest=True)

    rows = []
    for interval, group in profile.groupby("LatBand", observed=True):
        all_weight = float(group["AreaWeight"].sum())
        state_weight = float(group.loc[group["StateReady"], "AreaWeight"].sum())
        rows.append(
            {
                "Lat_Bin_Min": float(interval.left),
                "Lat_Bin_Max": float(interval.right),
                "Lat_Center": float((interval.left + interval.right) / 2.0),
                "All_AreaWeighted_Samples": all_weight,
                "StateReady_AreaWeighted_Samples": state_weight,
                "All_Samples": int(len(group)),
                "StateReady_Samples": int(group["StateReady"].sum()),
            }
        )
    out = pd.DataFrame(rows)
    out["All_AreaWeighted_Share"] = out["All_AreaWeighted_Samples"] / out["All_AreaWeighted_Samples"].sum()
    out["StateReady_AreaWeighted_Share"] = (
        out["StateReady_AreaWeighted_Samples"] / out["StateReady_AreaWeighted_Samples"].sum()
    )
    return out


def zone_summary(pixel: pd.DataFrame) -> pd.DataFrame:
    rows = []
    total_all_weight = float(pixel["AreaWeight"].sum())
    total_state_weight = float(pixel.loc[pixel["StateReady"], "AreaWeight"].sum())
    for zone in ZONE_ORDER:
        group = pixel[pixel["AI_Zone"] == zone]
        state = group[group["StateReady"]]
        rows.append(
            {
                "AI_Zone": zone,
                "All_Samples": int(len(group)),
                "All_Events": int(group["Event_ID"].nunique()),
                "All_Pixels": int(group[["Lat", "Lon"]].drop_duplicates().shape[0]),
                "All_AreaWeighted_Samples": float(group["AreaWeight"].sum()),
                "All_AreaWeighted_Share": float(group["AreaWeight"].sum() / total_all_weight),
                "StateReady_Samples": int(len(state)),
                "StateReady_Events": int(state["Event_ID"].nunique()),
                "StateReady_Pixels": int(state[["Lat", "Lon"]].drop_duplicates().shape[0]),
                "StateReady_AreaWeighted_Samples": float(state["AreaWeight"].sum()),
                "StateReady_AreaWeighted_Share": float(state["AreaWeight"].sum() / total_state_weight),
                "StateReady_Retention_Ratio": float(len(state) / len(group)) if len(group) else np.nan,
            }
        )
    return pd.DataFrame(rows)


def global_summary(pixel: pd.DataFrame, pixel_summary: pd.DataFrame) -> pd.DataFrame:
    state = pixel[pixel["StateReady"]]
    summary = {
        "scheme": "B_lag18_rec0p0_stable3_ecom0p05_mindur6",
        "all_event_pixel_samples": int(len(pixel)),
        "all_unique_events": int(pixel["Event_ID"].nunique()),
        "all_unique_pixels": int(pixel[["Lat", "Lon"]].drop_duplicates().shape[0]),
        "state_ready_event_pixel_samples": int(len(state)),
        "state_ready_unique_events": int(state["Event_ID"].nunique()),
        "state_ready_unique_pixels": int(state[["Lat", "Lon"]].drop_duplicates().shape[0]),
        "state_ready_sample_fraction": float(len(state) / len(pixel)),
        "median_all_samples_per_pixel": float(pixel_summary["All_Samples"].median()),
        "q95_all_samples_per_pixel": float(pixel_summary["All_Samples"].quantile(0.95)),
        "max_all_samples_per_pixel": int(pixel_summary["All_Samples"].max()),
        "median_state_ready_samples_per_pixel": float(pixel_summary.loc[pixel_summary["State_Samples"] > 0, "State_Samples"].median()),
        "q95_state_ready_samples_per_pixel": float(pixel_summary.loc[pixel_summary["State_Samples"] > 0, "State_Samples"].quantile(0.95)),
        "max_state_ready_samples_per_pixel": int(pixel_summary["State_Samples"].max()),
    }
    return pd.DataFrame([summary])


def style_chart_axis(ax: plt.Axes) -> None:
    ax.set_facecolor(PANEL_BG)
    ax.grid(axis="x", color=GRID, linewidth=0.34, alpha=0.72)
    ax.tick_params(axis="both", length=2.4, width=0.42, color="#444444", pad=2)
    ax.set_axisbelow(True)


def draw_map_panel(
    ax,
    lon_edges: np.ndarray,
    lat_edges: np.ndarray,
    grid: np.ndarray,
    label: str,
    title: str,
):
    plot_world_base(ax)
    mesh = ax.pcolormesh(
        lon_edges,
        lat_edges,
        grid,
        transform=ccrs.PlateCarree(),
        cmap=COUNT_CMAP,
        norm=BoundaryNorm(COUNT_BOUNDS, COUNT_CMAP.N),
        shading="auto",
        rasterized=True,
        zorder=2,
    )
    panel_title(ax, label, title, y=1.010)
    return mesh


def draw_latitudinal_profile(ax: plt.Axes, profile: pd.DataFrame) -> None:
    style_chart_axis(ax)
    x_all = profile["All_AreaWeighted_Share"].to_numpy(dtype=float) * 100.0
    x_state = profile["StateReady_AreaWeighted_Share"].to_numpy(dtype=float) * 100.0
    y = profile["Lat_Center"].to_numpy(dtype=float)

    ax.fill_betweenx(y, 0, x_all, color=ALL_COLOR, alpha=0.18, linewidth=0)
    ax.plot(x_all, y, color=ALL_COLOR, linewidth=1.15, label="All retained")
    ax.fill_betweenx(y, 0, x_state, color=STATE_COLOR, alpha=0.15, linewidth=0)
    ax.plot(x_state, y, color=STATE_COLOR, linewidth=1.15, label="State-ready")

    ax.set_ylim(LAT_MIN, LAT_MAX)
    ax.set_xlim(0, max(float(np.nanmax(x_all)), float(np.nanmax(x_state))) * 1.18)
    ax.set_xlabel("Area-weighted sample share (%)")
    ax.set_ylabel("Latitude")
    ax.xaxis.set_major_formatter(FuncFormatter(percent_formatter))
    ax.set_yticks([-50, -25, 0, 25, 50, 75])
    ax.legend(loc="upper right", frameon=False, handlelength=1.6)
    panel_title(ax, "c", "Latitudinal distribution of sample support", y=1.055)


def draw_zone_support(ax: plt.Axes, zones: pd.DataFrame, summary: pd.DataFrame) -> None:
    style_chart_axis(ax)
    rows = [
        ("All retained", "All_AreaWeighted_Share", int(summary.iloc[0]["all_event_pixel_samples"])),
        (
            "State-ready",
            "StateReady_AreaWeighted_Share",
            int(summary.iloc[0]["state_ready_event_pixel_samples"]),
        ),
    ]
    y_positions = np.arange(len(rows))[::-1]
    for y, (row_label, value_col, total) in zip(y_positions, rows):
        left = 0.0
        for zone in ZONE_ORDER:
            value = float(zones.loc[zones["AI_Zone"] == zone, value_col].iloc[0])
            ax.barh(
                y,
                value,
                left=left,
                height=0.44,
                color=ZONE_COLORS[zone],
                edgecolor="white",
                linewidth=0.45,
            )
            if value >= 0.075:
                ax.text(
                    left + value / 2.0,
                    y,
                    f"{value * 100:.0f}%",
                    ha="center",
                    va="center",
                    fontsize=5.4,
                    color="white" if zone != "AI < 0.2" else NEUTRAL,
                    fontweight="bold",
                )
            left += value
        ax.text(
            1.018,
            y,
            f"n={total:,}",
            ha="left",
            va="center",
            fontsize=5.5,
            color=NEUTRAL,
            transform=ax.transData,
        )

    ax.set_yticks(y_positions)
    ax.set_yticklabels([row[0] for row in rows])
    ax.set_xlim(0, 1.16)
    ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0])
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _pos: f"{v * 100:.0f}%"))
    ax.set_xlabel("Area-weighted sample share")
    ax.tick_params(axis="y", length=0)
    handles = [Patch(facecolor=ZONE_COLORS[zone], edgecolor="none", label=zone) for zone in ZONE_ORDER]
    ax.legend(
        handles=handles,
        loc="lower center",
        bbox_to_anchor=(0.70, 1.005),
        ncol=3,
        frameon=False,
        columnspacing=0.85,
        handlelength=1.0,
        handletextpad=0.35,
    )
    panel_title(ax, "d", "Moisture-zone support", y=1.055)


def export_source_data(
    pixel_summary: pd.DataFrame,
    profile: pd.DataFrame,
    zones: pd.DataFrame,
    summary: pd.DataFrame,
) -> None:
    pixel_summary[
        [
            "Lat",
            "Lon",
            "AI",
            "AI_Zone",
            "AreaWeight",
            "All_Samples",
            "All_Events",
            "State_Samples",
            "State_Events",
            "State_Retention_Ratio",
        ]
    ].sort_values(["Lat", "Lon"]).to_csv(SOURCE_GRID, index=False)
    profile.to_csv(SOURCE_LAT, index=False)
    zones.to_csv(SOURCE_ZONE, index=False)
    summary.to_csv(SOURCE_SUMMARY, index=False)


def build_figure() -> plt.Figure:
    configure_style()
    pixel, lat, lon = load_inputs()
    pixel_summary = summarize_pixels(pixel)
    grids, lat_edges, lon_edges = grids_from_pixel_summary(pixel_summary, lat, lon)
    profile = latitudinal_profile(pixel)
    zones = zone_summary(pixel)
    summary = global_summary(pixel, pixel_summary)
    export_source_data(pixel_summary, profile, zones, summary)

    fig = plt.figure(figsize=(mm_to_in(183), mm_to_in(115)), dpi=600)
    outer = fig.add_gridspec(
        nrows=2,
        ncols=2,
        height_ratios=[1.03, 0.78],
        left=0.065,
        right=0.975,
        top=0.975,
        bottom=0.095,
        hspace=0.255,
        wspace=0.210,
    )
    maps = outer[0, :].subgridspec(
        nrows=2,
        ncols=2,
        height_ratios=[1.0, 0.035],
        hspace=-0.155,
        wspace=0.055,
    )

    ax_a = fig.add_subplot(maps[0, 0], projection=ccrs.Robinson())
    mesh = draw_map_panel(
        ax_a,
        lon_edges,
        lat_edges,
        grids["All_Samples"],
        "a",
        "All retained Event_ID x Pixel_ID samples",
    )
    ax_b = fig.add_subplot(maps[0, 1], projection=ccrs.Robinson())
    draw_map_panel(
        ax_b,
        lon_edges,
        lat_edges,
        grids["State_Samples"],
        "b",
        "State-ready Event_ID x Pixel_ID samples",
    )

    cax = fig.add_subplot(maps[1, :])
    cbar = fig.colorbar(
        mesh,
        cax=cax,
        orientation="horizontal",
        ticks=COUNT_TICKS,
        boundaries=COUNT_BOUNDS,
        spacing="proportional",
    )
    cbar.outline.set_linewidth(0.35)
    cbar.ax.tick_params(labelsize=5.2, length=1.8, width=0.35, pad=1.5)
    cbar.ax.xaxis.set_major_formatter(FuncFormatter(count_formatter))
    cbar.set_label("Event-pixel samples per 0.5 deg pixel", fontsize=5.8, labelpad=1.4)

    ax_c = fig.add_subplot(outer[1, 0])
    draw_latitudinal_profile(ax_c, profile)

    ax_d = fig.add_subplot(outer[1, 1])
    draw_zone_support(ax_d, zones, summary)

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
    print(f"Saved {SOURCE_LAT}")
    print(f"Saved {SOURCE_ZONE}")
    print(f"Saved {SOURCE_SUMMARY}")


if __name__ == "__main__":
    main()
