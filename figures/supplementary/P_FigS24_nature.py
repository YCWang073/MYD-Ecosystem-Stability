"""
Figure S24: Conditional high-dose vulnerability risk map.

Panel map:
  a. Conditional low-resistance risk among state-ready high-dose MYD samples.
  b. Conditional low-low state risk among state-ready high-dose MYD samples.
  c. Composite conditional vulnerability index.
  d. Joint high-dose exposure and conditional vulnerability class.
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
from matplotlib.colors import BoundaryNorm, LinearSegmentedColormap, ListedColormap
from matplotlib.patches import Patch, Rectangle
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
EVENT_DOSE_CSV = (
    ROOT
    / "res"
    / "selected_scheme_runs"
    / "B_lag18_rec0p0_stable3_ecom0p05_mindur6_event_level_global_quadrant_with_dose.csv"
)
MAIN_RESULT_CSV = ROOT / "res" / "threshold_detection" / "B_main_threshold_result.csv"

OUT_BASE = OUT_DIR / "FigureS24_conditional_high_dose_vulnerability_Nature"
SOURCE_GRID = OUT_DIR / "FigureS24_conditional_high_dose_vulnerability_grid.csv"
SOURCE_SUMMARY = OUT_DIR / "FigureS24_conditional_high_dose_vulnerability_summary.csv"
SOURCE_HOTSPOTS = OUT_DIR / "FigureS24_conditional_high_dose_vulnerability_hotspots.csv"
SOURCE_EVENTS = OUT_DIR / "FigureS24_high_dose_event_list.csv"

MIN_EVENT_PIXEL_COUNT = 5
MAP_BIN_DEGREES = 0.5
MIN_RISK_SUPPORT_SAMPLES = 3
LAT_MIN = -60.0
LAT_MAX = 82.0

HIGH_EXPOSURE_MIN = 5
HIGH_LOW_RT_MIN = 0.6
HIGH_LL_MIN = 0.3
MAX_HOTSPOTS = 4

NEUTRAL_DARK = "#272727"
NEUTRAL_MID = "#6F6F6F"
HOTSPOT_FRAME = "#00A6B2"

LOW_RT_CMAP = LinearSegmentedColormap.from_list(
    "low_rt_risk_s27",
    ["#FCF8EF", "#EBD39A", "#D39961", "#B8584E", "#74313C"],
)
LL_CMAP = LinearSegmentedColormap.from_list(
    "ll_risk_s27",
    ["#FCF7F7", "#EAC0BB", "#D2837F", "#B64B4B", "#6F242E"],
)
VULN_CMAP = LinearSegmentedColormap.from_list(
    "vulnerability_s27",
    ["#F8F8F3", "#D8DCC5", "#A9BEA8", "#6E9D92", "#3F6F83", "#263E5F"],
)
CLASS_CMAP = ListedColormap(["#E8E8E8", "#4B8CA8", "#C77C4D", "#7A3B73"])
CLASS_NORM = BoundaryNorm([-0.5, 0.5, 1.5, 2.5, 3.5], CLASS_CMAP.N)
CLASS_LABELS = {
    0: "Lower exposure/lower vulnerability",
    1: "Exposure only",
    2: "Conditional vulnerability only",
    3: "Compound hotspot",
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
            "legend.fontsize": 5.35,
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
        raise ValueError(f"{table_name} missing required columns: {missing}")


def percent_formatter(value: float, _pos: int) -> str:
    return f"{value * 100:.0f}%"


def exposure_formatter(value: float, _pos: int) -> str:
    return f"{value:.0f}"


def panel_title(ax, label: str, title: str, y: float = 1.010) -> None:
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
        0.055,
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
    ax.set_extent([-180, 180, LAT_MIN, LAT_MAX], crs=ccrs.PlateCarree())
    ax.add_feature(cfeature.OCEAN, facecolor="#F8F8F8", zorder=0)
    ax.add_feature(cfeature.LAND, facecolor="#FFFFFF", edgecolor="none", zorder=0)
    ax.coastlines(linewidth=0.28, color="0.25", zorder=4)
    ax.add_feature(cfeature.BORDERS, linewidth=0.09, edgecolor="0.58", alpha=0.47, zorder=4)
    ax.gridlines(
        draw_labels=False,
        linewidth=0.12,
        color="0.76",
        alpha=0.32,
        linestyle="--",
    )


def bin_index(values: pd.Series, edges: np.ndarray) -> np.ndarray:
    return np.digitize(values.to_numpy(dtype=float), edges) - 1


def weighted_mean(values: pd.Series, weights: pd.Series) -> float:
    mask = values.notna() & weights.notna() & np.isfinite(values) & np.isfinite(weights) & (weights > 0)
    if not mask.any():
        return np.nan
    return float(np.average(values[mask].to_numpy(dtype=float), weights=weights[mask].to_numpy(dtype=float)))


def grid_from_summary(
    summary: pd.DataFrame,
    lat_edges: np.ndarray,
    lon_edges: np.ndarray,
    value_col: str,
) -> np.ndarray:
    grid = np.full((len(lat_edges) - 1, len(lon_edges) - 1), np.nan, dtype=float)
    for row in summary.itertuples(index=False):
        value = getattr(row, value_col)
        if np.isfinite(value):
            grid[int(row.LatBin), int(row.LonBin)] = float(value)
    return grid


def load_inputs() -> tuple[pd.DataFrame, pd.DataFrame, float, float, float]:
    event = pd.read_csv(EVENT_DOSE_CSV).replace([np.inf, -np.inf], np.nan)
    pixel = pd.read_csv(PIXEL_STABILITY_CSV).replace([np.inf, -np.inf], np.nan)

    require_columns(
        event,
        ["Event_ID", "Pixel_Count", "I_sum_abs", "Rt_GlobalThreshold", "Rs_GlobalThreshold"],
        "Event-level dose table",
    )
    require_columns(
        pixel,
        ["Event_ID", "Lat", "Lon", "For_State_Analysis", "Rt_Resistance", "Rs_Resilience_for_state"],
        "Pixel-level stability table",
    )

    if "Dose_Total" not in event.columns:
        event["Dose_Total"] = np.log1p(pd.to_numeric(event["I_sum_abs"], errors="coerce"))

    for col in ["Event_ID", "Pixel_Count", "Dose_Total", "Rt_GlobalThreshold", "Rs_GlobalThreshold"]:
        event[col] = pd.to_numeric(event[col], errors="coerce")
    for col in ["Event_ID", "Lat", "Lon", "Rt_Resistance", "Rs_Resilience_for_state"]:
        pixel[col] = pd.to_numeric(pixel[col], errors="coerce")

    event = event[
        (event["Pixel_Count"] >= MIN_EVENT_PIXEL_COUNT)
        & event["Dose_Total"].notna()
        & event["Event_ID"].notna()
    ].copy()
    pixel = pixel[pixel["Event_ID"].notna() & pixel["Lat"].notna() & pixel["Lon"].notna()].copy()
    pixel["For_State_Analysis"] = as_bool(pixel["For_State_Analysis"])

    dose_threshold = float(pd.read_csv(MAIN_RESULT_CSV).iloc[0]["threshold"])
    rt_threshold = float(event["Rt_GlobalThreshold"].dropna().iloc[0])
    rs_threshold = float(event["Rs_GlobalThreshold"].dropna().iloc[0])
    high_events = event[event["Dose_Total"] > dose_threshold].copy()
    return pixel, high_events, dose_threshold, rt_threshold, rs_threshold


def aggregate_conditional_vulnerability(
    pixel: pd.DataFrame,
    high_events: pd.DataFrame,
    rt_threshold: float,
    rs_threshold: float,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, dict[str, np.ndarray], pd.Series]:
    lat_edges = np.arange(LAT_MIN, LAT_MAX + MAP_BIN_DEGREES, MAP_BIN_DEGREES)
    lon_edges = np.arange(-180.0, 180.0 + MAP_BIN_DEGREES, MAP_BIN_DEGREES)

    high_event_ids = high_events["Event_ID"].astype(int).unique()
    high_pixel = pixel[pixel["Event_ID"].isin(high_event_ids)].copy()
    high_pixel["AreaWeight"] = np.cos(np.deg2rad(high_pixel["Lat"].clip(-89.9, 89.9))).clip(lower=0)

    pixel_exposure = (
        high_pixel.groupby(["Lat", "Lon"], observed=True)
        .agg(
            ExposureFrequency=("Event_ID", "nunique"),
            ExposureRecordCount=("Event_ID", "size"),
            AreaWeight=("AreaWeight", "first"),
        )
        .reset_index()
    )
    pixel_exposure["LatBin"] = bin_index(pixel_exposure["Lat"], lat_edges)
    pixel_exposure["LonBin"] = bin_index(pixel_exposure["Lon"], lon_edges)
    pixel_exposure = pixel_exposure[
        (pixel_exposure["LatBin"] >= 0)
        & (pixel_exposure["LatBin"] < len(lat_edges) - 1)
        & (pixel_exposure["LonBin"] >= 0)
        & (pixel_exposure["LonBin"] < len(lon_edges) - 1)
    ].copy()

    exposure_rows = []
    for (lat_bin, lon_bin), group in pixel_exposure.groupby(["LatBin", "LonBin"], observed=True):
        exposure_rows.append(
            {
                "LatBin": int(lat_bin),
                "LonBin": int(lon_bin),
                "ExposureFrequency": weighted_mean(group["ExposureFrequency"], group["AreaWeight"]),
                "ExposurePixelCount": int(len(group)),
                "ExposureRecordCount": int(group["ExposureRecordCount"].sum()),
            }
        )
    exposure = pd.DataFrame(exposure_rows)

    state_ready = high_pixel[
        high_pixel["For_State_Analysis"]
        & high_pixel["Rt_Resistance"].notna()
        & high_pixel["Rs_Resilience_for_state"].notna()
        & (high_pixel["Rt_Resistance"] >= 0)
        & (high_pixel["Rs_Resilience_for_state"] > 0)
    ].copy()
    state_ready["LowResistance"] = (state_ready["Rt_Resistance"] < rt_threshold).astype(float)
    state_ready["LowLowState"] = (
        (state_ready["Rt_Resistance"] < rt_threshold)
        & (state_ready["Rs_Resilience_for_state"] < rs_threshold)
    ).astype(float)
    state_ready["LatBin"] = bin_index(state_ready["Lat"], lat_edges)
    state_ready["LonBin"] = bin_index(state_ready["Lon"], lon_edges)
    state_ready = state_ready[
        (state_ready["LatBin"] >= 0)
        & (state_ready["LatBin"] < len(lat_edges) - 1)
        & (state_ready["LonBin"] >= 0)
        & (state_ready["LonBin"] < len(lon_edges) - 1)
    ].copy()

    risk_rows = []
    for (lat_bin, lon_bin), group in state_ready.groupby(["LatBin", "LonBin"], observed=True):
        weights = group["AreaWeight"]
        risk_rows.append(
            {
                "LatBin": int(lat_bin),
                "LonBin": int(lon_bin),
                "RiskSupportSamples": int(len(group)),
                "RiskSupportPixels": int(group[["Lat", "Lon"]].drop_duplicates().shape[0]),
                "RiskSupportWeight": float(weights.sum()),
                "LowResistanceRisk": weighted_mean(group["LowResistance"], weights),
                "LowLowRisk": weighted_mean(group["LowLowState"], weights),
                "LowResistanceCases": int(group["LowResistance"].sum()),
                "LowLowCases": int(group["LowLowState"].sum()),
            }
        )
    risk = pd.DataFrame(risk_rows)

    grid = exposure.merge(risk, on=["LatBin", "LonBin"], how="outer")
    grid["Lat_Center"] = lat_edges[grid["LatBin"].to_numpy(dtype=int)] + MAP_BIN_DEGREES / 2.0
    grid["Lon_Center"] = lon_edges[grid["LonBin"].to_numpy(dtype=int)] + MAP_BIN_DEGREES / 2.0
    grid["Bin_Degrees"] = MAP_BIN_DEGREES
    grid["RiskSupportSamples"] = grid["RiskSupportSamples"].fillna(0)
    grid["ConditionalVulnerability"] = (grid["LowResistanceRisk"] + grid["LowLowRisk"]) / 2.0
    grid["HighConditionalVulnerability"] = (
        (grid["LowResistanceRisk"] >= HIGH_LOW_RT_MIN)
        & (grid["LowLowRisk"] >= HIGH_LL_MIN)
        & (grid["RiskSupportSamples"] >= MIN_RISK_SUPPORT_SAMPLES)
    )
    grid["HighExposure"] = grid["ExposureFrequency"] >= HIGH_EXPOSURE_MIN

    reliable = grid["RiskSupportSamples"] >= MIN_RISK_SUPPORT_SAMPLES
    low_support = (grid["RiskSupportSamples"] > 0) & (grid["RiskSupportSamples"] < MIN_RISK_SUPPORT_SAMPLES)
    for col in ["LowResistanceRisk", "LowLowRisk", "ConditionalVulnerability"]:
        grid[f"{col}_Reliable"] = grid[col].where(reliable)
        grid[f"{col}_LowSupport"] = grid[col].where(low_support)

    grid["VulnerabilityClass"] = np.nan
    class_mask = reliable & grid["ConditionalVulnerability"].notna()
    grid.loc[class_mask, "VulnerabilityClass"] = 0
    grid.loc[class_mask & grid["HighExposure"] & ~grid["HighConditionalVulnerability"], "VulnerabilityClass"] = 1
    grid.loc[class_mask & ~grid["HighExposure"] & grid["HighConditionalVulnerability"], "VulnerabilityClass"] = 2
    grid.loc[class_mask & grid["HighExposure"] & grid["HighConditionalVulnerability"], "VulnerabilityClass"] = 3

    grids = {
        "LowResistanceRisk_Reliable": grid_from_summary(grid, lat_edges, lon_edges, "LowResistanceRisk_Reliable"),
        "LowResistanceRisk_LowSupport": grid_from_summary(grid, lat_edges, lon_edges, "LowResistanceRisk_LowSupport"),
        "LowLowRisk_Reliable": grid_from_summary(grid, lat_edges, lon_edges, "LowLowRisk_Reliable"),
        "LowLowRisk_LowSupport": grid_from_summary(grid, lat_edges, lon_edges, "LowLowRisk_LowSupport"),
        "ConditionalVulnerability_Reliable": grid_from_summary(grid, lat_edges, lon_edges, "ConditionalVulnerability_Reliable"),
        "ConditionalVulnerability_LowSupport": grid_from_summary(grid, lat_edges, lon_edges, "ConditionalVulnerability_LowSupport"),
        "VulnerabilityClass": grid_from_summary(grid, lat_edges, lon_edges, "VulnerabilityClass"),
        "ExposureFrequency": grid_from_summary(grid, lat_edges, lon_edges, "ExposureFrequency"),
        "RiskSupportSamples": grid_from_summary(grid, lat_edges, lon_edges, "RiskSupportSamples"),
    }

    summary = pd.Series(
        {
            "high_dose_event_count": int(len(high_events)),
            "high_dose_pixel_records": int(len(high_pixel)),
            "high_dose_unique_pixels": int(high_pixel[["Lat", "Lon"]].drop_duplicates().shape[0]),
            "state_ready_records": int(len(state_ready)),
            "state_ready_unique_pixels": int(state_ready[["Lat", "Lon"]].drop_duplicates().shape[0]),
            "reliable_grid_cells": int(reliable.sum()),
            "low_support_grid_cells": int(low_support.sum()),
            "low_resistance_fraction": float(state_ready["LowResistance"].mean()),
            "low_low_fraction": float(state_ready["LowLowState"].mean()),
            "mean_conditional_vulnerability_reliable": float(grid.loc[reliable, "ConditionalVulnerability"].mean()),
            "median_conditional_vulnerability_reliable": float(grid.loc[reliable, "ConditionalVulnerability"].median()),
            "spearman_exposure_vulnerability_reliable": float(
                grid.loc[reliable, ["ExposureFrequency", "ConditionalVulnerability"]]
                .dropna()
                .corr(method="spearman")
                .iloc[0, 1]
            ),
        }
    )
    return grid, lat_edges, lon_edges, grids, summary


def infer_compound_hotspots(grid: pd.DataFrame) -> pd.DataFrame:
    compound = grid[
        (grid["RiskSupportSamples"] >= MIN_RISK_SUPPORT_SAMPLES)
        & grid["HighExposure"]
        & grid["HighConditionalVulnerability"]
    ].copy()
    if compound.empty:
        return pd.DataFrame()

    cells = set((int(row.LatBin), int(row.LonBin)) for row in compound.itertuples(index=False))
    seen: set[tuple[int, int]] = set()
    components: list[list[tuple[int, int]]] = []
    neighbors = [(dy, dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1) if not (dy == 0 and dx == 0)]

    for cell in cells:
        if cell in seen:
            continue
        stack = [cell]
        seen.add(cell)
        component = []
        while stack:
            current = stack.pop()
            component.append(current)
            for dy, dx in neighbors:
                candidate = (current[0] + dy, current[1] + dx)
                if candidate in cells and candidate not in seen:
                    seen.add(candidate)
                    stack.append(candidate)
        components.append(component)

    rows = []
    for component_id, component in enumerate(components, start=1):
        component_df = pd.DataFrame(component, columns=["LatBin", "LonBin"]).merge(compound, on=["LatBin", "LonBin"])
        rows.append(
            {
                "Component_ID": component_id,
                "N_Compound_Cells": int(len(component_df)),
                "Center_Lat": float(component_df["Lat_Center"].mean()),
                "Center_Lon": float(component_df["Lon_Center"].mean()),
                "Lat_Min": float(component_df["Lat_Center"].min()),
                "Lat_Max": float(component_df["Lat_Center"].max()),
                "Lon_Min": float(component_df["Lon_Center"].min()),
                "Lon_Max": float(component_df["Lon_Center"].max()),
                "Box_Lat_Min": float(component_df["Lat_Center"].min() - 1.0),
                "Box_Lat_Max": float(component_df["Lat_Center"].max() + 1.0),
                "Box_Lon_Min": float(component_df["Lon_Center"].min() - 1.35),
                "Box_Lon_Max": float(component_df["Lon_Center"].max() + 1.35),
                "Mean_ExposureFrequency": float(component_df["ExposureFrequency"].mean()),
                "Mean_RiskSupportSamples": float(component_df["RiskSupportSamples"].mean()),
                "Mean_LowResistanceRisk": float(component_df["LowResistanceRisk"].mean()),
                "Mean_LowLowRisk": float(component_df["LowLowRisk"].mean()),
                "Mean_ConditionalVulnerability": float(component_df["ConditionalVulnerability"].mean()),
            }
        )

    ranked = pd.DataFrame(rows).sort_values(
        ["N_Compound_Cells", "Mean_ExposureFrequency", "Mean_ConditionalVulnerability"],
        ascending=False,
    )
    selected = []
    min_separation_deg = 8.0
    for row in ranked.itertuples(index=False):
        separated = True
        for prev in selected:
            mean_lat = np.deg2rad((row.Center_Lat + prev["Center_Lat"]) / 2.0)
            distance = np.hypot(
                row.Center_Lat - prev["Center_Lat"],
                (row.Center_Lon - prev["Center_Lon"]) * np.cos(mean_lat),
            )
            if distance < min_separation_deg:
                separated = False
                break
        if separated:
            selected.append(row._asdict())
        if len(selected) >= MAX_HOTSPOTS:
            break

    hotspots = pd.DataFrame(selected).reset_index(drop=True)
    if not hotspots.empty:
        hotspots.insert(0, "Hotspot_Label", [f"H{i}" for i in range(1, len(hotspots) + 1)])
    return hotspots


def draw_hotspots(ax, hotspots: pd.DataFrame) -> None:
    if hotspots.empty:
        return
    for row in hotspots.itertuples(index=False):
        rect = Rectangle(
            (row.Box_Lon_Min, row.Box_Lat_Min),
            row.Box_Lon_Max - row.Box_Lon_Min,
            row.Box_Lat_Max - row.Box_Lat_Min,
            transform=ccrs.PlateCarree(),
            facecolor="none",
            edgecolor=HOTSPOT_FRAME,
            linewidth=0.55,
            linestyle=(0, (3.0, 1.8)),
            alpha=0.95,
            zorder=7,
        )
        ax.add_patch(rect)


def add_continuous_map_panel(
    fig: plt.Figure,
    map_spec,
    cbar_spec,
    reliable_grid: np.ndarray,
    low_support_grid: np.ndarray,
    lat_edges: np.ndarray,
    lon_edges: np.ndarray,
    cmap,
    norm,
    label: str,
    title: str,
    cbar_label: str,
    hotspots: pd.DataFrame,
) -> None:
    ax = fig.add_subplot(map_spec, projection=ccrs.Robinson())
    plot_world_base(ax)
    ax.pcolormesh(
        lon_edges,
        lat_edges,
        low_support_grid,
        transform=ccrs.PlateCarree(),
        cmap=cmap,
        norm=norm,
        shading="auto",
        alpha=0.28,
        rasterized=True,
        zorder=2,
    )
    mesh = ax.pcolormesh(
        lon_edges,
        lat_edges,
        reliable_grid,
        transform=ccrs.PlateCarree(),
        cmap=cmap,
        norm=norm,
        shading="auto",
        rasterized=True,
        zorder=3,
    )
    draw_hotspots(ax, hotspots)
    panel_title(ax, label, title)

    reliable_cells = int(np.isfinite(reliable_grid).sum())
    low_support_cells = int(np.isfinite(low_support_grid).sum())
    ax.text(
        0.985,
        0.045,
        f"n>={MIN_RISK_SUPPORT_SAMPLES}: {reliable_cells:,}\nn=1-2: {low_support_cells:,}",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=4.75,
        color=NEUTRAL_DARK,
        linespacing=1.08,
        bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="none", alpha=0.96),
        zorder=9,
    )

    cax = fig.add_subplot(cbar_spec)
    cbar = fig.colorbar(
        mesh,
        cax=cax,
        orientation="horizontal",
        ticks=[0, 0.2, 0.4, 0.6, 0.8, 1.0],
        boundaries=np.array([0, 0.2, 0.4, 0.6, 0.8, 1.0001]),
        spacing="proportional",
    )
    cbar.outline.set_linewidth(0.35)
    cbar.ax.tick_params(length=2.0, width=0.35, pad=1.5)
    cbar.ax.xaxis.set_major_formatter(FuncFormatter(percent_formatter))
    cbar.set_label(cbar_label, labelpad=1.5)


def add_class_map_panel(
    fig: plt.Figure,
    map_spec,
    legend_spec,
    class_grid: np.ndarray,
    lat_edges: np.ndarray,
    lon_edges: np.ndarray,
    hotspots: pd.DataFrame,
) -> None:
    ax = fig.add_subplot(map_spec, projection=ccrs.Robinson())
    plot_world_base(ax)
    ax.pcolormesh(
        lon_edges,
        lat_edges,
        class_grid,
        transform=ccrs.PlateCarree(),
        cmap=CLASS_CMAP,
        norm=CLASS_NORM,
        shading="auto",
        rasterized=True,
        zorder=3,
    )
    draw_hotspots(ax, hotspots)
    panel_title(ax, "d", "Exposure-vulnerability class")

    counts = pd.Series(class_grid[np.isfinite(class_grid)].astype(int)).value_counts().to_dict()
    ax.text(
        0.985,
        0.090,
        f"compound: {counts.get(3, 0):,} cells",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=4.85,
        color=NEUTRAL_DARK,
        bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="none", alpha=0.96),
        zorder=9,
    )

    lax = fig.add_subplot(legend_spec)
    lax.axis("off")
    handles = [
        Patch(facecolor=CLASS_CMAP(idx), edgecolor="white", linewidth=0.35, label=CLASS_LABELS[idx])
        for idx in [0, 1, 2, 3]
    ]
    lax.legend(
        handles=handles,
        loc="center left",
        ncol=2,
        frameon=False,
        handlelength=0.95,
        handletextpad=0.35,
        columnspacing=0.85,
        borderaxespad=0.0,
        fontsize=5.15,
    )


def export_source_tables(
    grid: pd.DataFrame,
    high_events: pd.DataFrame,
    summary: pd.Series,
    hotspots: pd.DataFrame,
) -> None:
    source_cols = [
        "Lat_Center",
        "Lon_Center",
        "LatBin",
        "LonBin",
        "Bin_Degrees",
        "ExposureFrequency",
        "ExposurePixelCount",
        "ExposureRecordCount",
        "LowResistanceRisk",
        "LowLowRisk",
        "ConditionalVulnerability",
        "HighExposure",
        "HighConditionalVulnerability",
        "VulnerabilityClass",
        "RiskSupportSamples",
        "RiskSupportPixels",
        "RiskSupportWeight",
        "LowResistanceCases",
        "LowLowCases",
    ]
    grid[source_cols].sort_values(["LatBin", "LonBin"]).to_csv(SOURCE_GRID, index=False)

    event_cols = [
        "Event_ID",
        "Dose_Total",
        "Pixel_Count",
        "AreaWeight_Sum",
        "I_sum_abs",
        "LL_Ratio_w",
        "Rt_Resistance_wmean",
        "Global_Centroid_Lat",
        "Global_Centroid_Lon",
    ]
    high_events[[col for col in event_cols if col in high_events.columns]].to_csv(SOURCE_EVENTS, index=False)

    class_counts = grid["VulnerabilityClass"].dropna().astype(int).value_counts().sort_index()
    summary = summary.copy()
    for idx, label in CLASS_LABELS.items():
        summary[f"class_{idx}_{label.replace(' ', '_').replace('-', '_').lower()}_cells"] = int(
            class_counts.get(idx, 0)
        )
    summary["high_exposure_min"] = HIGH_EXPOSURE_MIN
    summary["high_low_rt_min"] = HIGH_LOW_RT_MIN
    summary["high_ll_min"] = HIGH_LL_MIN
    summary["min_risk_support_samples"] = MIN_RISK_SUPPORT_SAMPLES
    summary["compound_hotspot_count"] = int(len(hotspots))
    summary.to_frame("value").to_csv(SOURCE_SUMMARY)
    hotspots.to_csv(SOURCE_HOTSPOTS, index=False)


def build_figure() -> tuple[plt.Figure, pd.Series]:
    configure_style()
    pixel, high_events, dose_threshold, rt_threshold, rs_threshold = load_inputs()
    grid, lat_edges, lon_edges, grids, summary = aggregate_conditional_vulnerability(
        pixel,
        high_events,
        rt_threshold,
        rs_threshold,
    )
    summary["dose_threshold"] = dose_threshold
    summary["rt_threshold"] = rt_threshold
    summary["rs_threshold"] = rs_threshold
    hotspots = infer_compound_hotspots(grid)
    export_source_tables(grid, high_events, summary, hotspots)

    fig = plt.figure(figsize=(mm_to_in(183), mm_to_in(118)), dpi=600)
    outer = fig.add_gridspec(
        nrows=2,
        ncols=2,
        left=0.035,
        right=0.965,
        top=0.992,
        bottom=0.065,
        hspace=0.150,
        wspace=0.075,
    )
    specs = []
    for i in range(2):
        for j in range(2):
            sub = outer[i, j].subgridspec(2, 1, height_ratios=[1.0, 0.030], hspace=-0.170)
            specs.append((sub[0], sub[1]))

    risk_bounds = np.array([0, 0.2, 0.4, 0.6, 0.8, 1.0001], dtype=float)
    add_continuous_map_panel(
        fig,
        specs[0][0],
        specs[0][1],
        grids["LowResistanceRisk_Reliable"],
        grids["LowResistanceRisk_LowSupport"],
        lat_edges,
        lon_edges,
        LOW_RT_CMAP,
        BoundaryNorm(risk_bounds, LOW_RT_CMAP.N),
        "a",
        "Conditional low-Rt risk",
        "Low-Rt fraction",
        hotspots,
    )
    add_continuous_map_panel(
        fig,
        specs[1][0],
        specs[1][1],
        grids["LowLowRisk_Reliable"],
        grids["LowLowRisk_LowSupport"],
        lat_edges,
        lon_edges,
        LL_CMAP,
        BoundaryNorm(risk_bounds, LL_CMAP.N),
        "b",
        "Conditional LL risk",
        "LL fraction",
        hotspots,
    )
    add_continuous_map_panel(
        fig,
        specs[2][0],
        specs[2][1],
        grids["ConditionalVulnerability_Reliable"],
        grids["ConditionalVulnerability_LowSupport"],
        lat_edges,
        lon_edges,
        VULN_CMAP,
        BoundaryNorm(risk_bounds, VULN_CMAP.N),
        "c",
        "Composite conditional vulnerability",
        "Mean of low-Rt and LL fractions",
        hotspots,
    )
    add_class_map_panel(
        fig,
        specs[3][0],
        specs[3][1],
        grids["VulnerabilityClass"],
        lat_edges,
        lon_edges,
        hotspots,
    )
    return fig, summary


def save_figure(fig: plt.Figure) -> None:
    fig.savefig(f"{OUT_BASE}.svg", dpi=600)
    fig.savefig(f"{OUT_BASE}.pdf", dpi=600)
    fig.savefig(f"{OUT_BASE}.png", dpi=300)
    fig.savefig(f"{OUT_BASE}.tiff", dpi=600)


def main() -> None:
    fig, summary = build_figure()
    save_figure(fig)
    plt.close(fig)

    print(f"Saved {OUT_BASE}.svg/.pdf/.png/.tiff")
    print(f"high-dose events={int(summary['high_dose_event_count'])}")
    print(f"reliable cells={int(summary['reliable_grid_cells'])}")
    print(f"mean conditional vulnerability={summary['mean_conditional_vulnerability_reliable']:.3f}")
    print(f"Saved {SOURCE_GRID}")
    print(f"Saved {SOURCE_SUMMARY}")
    print(f"Saved {SOURCE_HOTSPOTS}")


if __name__ == "__main__":
    main()
