"""
Figure S25: Risk-map robustness using the humid-specific dose threshold.

Panel map:
  a-c. Global-threshold high-dose exposure, low-Rt risk and LL risk.
  d-f. Humid-threshold high-dose exposure, low-Rt risk and LL risk.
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
from matplotlib.colors import BoundaryNorm, LinearSegmentedColormap
from matplotlib.patches import Rectangle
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
FIG7_RESULTS_CSV = OUT_DIR / "Figure7_panel_model_results.csv"

OUT_BASE = OUT_DIR / "FigureS25_humid_threshold_risk_map_robustness_Nature"
SOURCE_GRID = OUT_DIR / "FigureS25_humid_threshold_risk_map_grid.csv"
SOURCE_SUMMARY = OUT_DIR / "FigureS25_humid_threshold_risk_map_summary.csv"
SOURCE_HOTSPOTS = OUT_DIR / "FigureS25_humid_threshold_risk_map_hotspots.csv"
SOURCE_EVENTS = OUT_DIR / "FigureS25_humid_threshold_high_dose_events.csv"

MIN_EVENT_PIXEL_COUNT = 5
MAP_BIN_DEGREES = 0.5
MIN_RISK_SUPPORT_SAMPLES = 3
LAT_MIN = -60.0
LAT_MAX = 82.0

COMMON_EXPOSURE_MIN = 5
COMMON_LOW_RT_MIN = 0.6
COMMON_LL_MIN = 0.3
MAX_COMMON_HOTSPOTS = 4

NEUTRAL_DARK = "#272727"
NEUTRAL_MID = "#6F6F6F"
HOTSPOT_FRAME = "#00A6B2"

EXPOSURE_CMAP = LinearSegmentedColormap.from_list(
    "exposure_s28",
    ["#F7FAFA", "#C9DED9", "#83B7B9", "#3F7E98", "#144C73"],
)
RISK_CMAP = LinearSegmentedColormap.from_list(
    "risk_s28",
    ["#FCF8EF", "#EBD39A", "#D39961", "#B8584E", "#74313C"],
)


def mm_to_in(value: float) -> float:
    return value / 25.4


def configure_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "font.size": 6.35,
            "axes.titlesize": 6.9,
            "axes.labelsize": 6.0,
            "xtick.labelsize": 5.25,
            "ytick.labelsize": 5.25,
            "legend.fontsize": 5.3,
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
        fontsize=7.8,
        fontweight="bold",
        color="black",
    )
    ax.text(
        0.065,
        y,
        title,
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=6.8,
        fontweight="bold",
        color="black",
    )


def plot_world_base(ax) -> None:
    ax.set_extent([-180, 180, LAT_MIN, LAT_MAX], crs=ccrs.PlateCarree())
    ax.add_feature(cfeature.OCEAN, facecolor="#F8F8F8", zorder=0)
    ax.add_feature(cfeature.LAND, facecolor="#FFFFFF", edgecolor="none", zorder=0)
    ax.coastlines(linewidth=0.27, color="0.25", zorder=4)
    ax.add_feature(cfeature.BORDERS, linewidth=0.09, edgecolor="0.58", alpha=0.46, zorder=4)
    ax.gridlines(
        draw_labels=False,
        linewidth=0.12,
        color="0.76",
        alpha=0.30,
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


def load_inputs() -> tuple[pd.DataFrame, pd.DataFrame, dict[str, float], float, float]:
    event = pd.read_csv(EVENT_DOSE_CSV).replace([np.inf, -np.inf], np.nan)
    pixel = pd.read_csv(PIXEL_STABILITY_CSV).replace([np.inf, -np.inf], np.nan)
    fig7 = pd.read_csv(FIG7_RESULTS_CSV)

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

    for col in ["Event_ID", "Pixel_Count", "Dose_Total", "Rt_GlobalThreshold", "Rs_GlobalThreshold", "I_sum_abs"]:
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

    thresholds = {
        "global": float(pd.read_csv(MAIN_RESULT_CSV).iloc[0]["threshold"]),
        "humid": float(fig7.loc[fig7["panel"] == "A_humid_LL", "threshold"].iloc[0]),
    }
    rt_threshold = float(event["Rt_GlobalThreshold"].dropna().iloc[0])
    rs_threshold = float(event["Rs_GlobalThreshold"].dropna().iloc[0])
    return pixel, event, thresholds, rt_threshold, rs_threshold


def aggregate_for_threshold(
    pixel: pd.DataFrame,
    event: pd.DataFrame,
    threshold_name: str,
    threshold_value: float,
    rt_threshold: float,
    rs_threshold: float,
) -> tuple[pd.DataFrame, dict[str, np.ndarray], pd.DataFrame, pd.Series, np.ndarray, np.ndarray]:
    lat_edges = np.arange(LAT_MIN, LAT_MAX + MAP_BIN_DEGREES, MAP_BIN_DEGREES)
    lon_edges = np.arange(-180.0, 180.0 + MAP_BIN_DEGREES, MAP_BIN_DEGREES)

    high_events = event[event["Dose_Total"] > threshold_value].copy()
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
    grid["Threshold_Name"] = threshold_name
    grid["Dose_Threshold"] = threshold_value
    grid["RiskSupportSamples"] = grid["RiskSupportSamples"].fillna(0)
    grid["Reliable"] = grid["RiskSupportSamples"] >= MIN_RISK_SUPPORT_SAMPLES
    grid["LowSupport"] = (grid["RiskSupportSamples"] > 0) & (grid["RiskSupportSamples"] < MIN_RISK_SUPPORT_SAMPLES)
    for col in ["LowResistanceRisk", "LowLowRisk"]:
        grid[f"{col}_Reliable"] = grid[col].where(grid["Reliable"])
        grid[f"{col}_LowSupport"] = grid[col].where(grid["LowSupport"])

    grids = {
        "ExposureFrequency": grid_from_summary(grid, lat_edges, lon_edges, "ExposureFrequency"),
        "LowResistanceRisk_Reliable": grid_from_summary(grid, lat_edges, lon_edges, "LowResistanceRisk_Reliable"),
        "LowResistanceRisk_LowSupport": grid_from_summary(grid, lat_edges, lon_edges, "LowResistanceRisk_LowSupport"),
        "LowLowRisk_Reliable": grid_from_summary(grid, lat_edges, lon_edges, "LowLowRisk_Reliable"),
        "LowLowRisk_LowSupport": grid_from_summary(grid, lat_edges, lon_edges, "LowLowRisk_LowSupport"),
    }
    summary = pd.Series(
        {
            "threshold_name": threshold_name,
            "dose_threshold": threshold_value,
            "high_dose_event_count": int(len(high_events)),
            "high_dose_pixel_records": int(len(high_pixel)),
            "high_dose_unique_pixels": int(high_pixel[["Lat", "Lon"]].drop_duplicates().shape[0]),
            "state_ready_records": int(len(state_ready)),
            "state_ready_unique_pixels": int(state_ready[["Lat", "Lon"]].drop_duplicates().shape[0]),
            "reliable_grid_cells": int(grid["Reliable"].sum()),
            "low_support_grid_cells": int(grid["LowSupport"].sum()),
            "low_resistance_fraction": float(state_ready["LowResistance"].mean()),
            "low_low_fraction": float(state_ready["LowLowState"].mean()),
        }
    )
    return grid, grids, high_events, summary, lat_edges, lon_edges


def infer_common_hotspots(grid: pd.DataFrame) -> pd.DataFrame:
    common = grid[
        (grid["ExposureFrequency"] >= COMMON_EXPOSURE_MIN)
        & (grid["RiskSupportSamples"] >= MIN_RISK_SUPPORT_SAMPLES)
        & (grid["LowResistanceRisk"] >= COMMON_LOW_RT_MIN)
        & (grid["LowLowRisk"] >= COMMON_LL_MIN)
    ].copy()
    if common.empty:
        return pd.DataFrame()

    cells = set((int(row.LatBin), int(row.LonBin)) for row in common.itertuples(index=False))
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
        component_df = pd.DataFrame(component, columns=["LatBin", "LonBin"]).merge(common, on=["LatBin", "LonBin"])
        rows.append(
            {
                "Component_ID": component_id,
                "N_Common_Cells": int(len(component_df)),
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
            }
        )

    ranked = pd.DataFrame(rows).sort_values(
        ["N_Common_Cells", "Mean_ExposureFrequency", "Mean_LowLowRisk"],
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
        if len(selected) >= MAX_COMMON_HOTSPOTS:
            break

    hotspots = pd.DataFrame(selected).reset_index(drop=True)
    if not hotspots.empty:
        hotspots.insert(0, "Hotspot_Label", [f"H{i}" for i in range(1, len(hotspots) + 1)])
    return hotspots


def draw_hotspots(ax, hotspots: pd.DataFrame) -> None:
    if hotspots.empty:
        return
    for row in hotspots.itertuples(index=False):
        ax.add_patch(
            Rectangle(
                (row.Box_Lon_Min, row.Box_Lat_Min),
                row.Box_Lon_Max - row.Box_Lon_Min,
                row.Box_Lat_Max - row.Box_Lat_Min,
                transform=ccrs.PlateCarree(),
                facecolor="none",
                edgecolor=HOTSPOT_FRAME,
                linewidth=0.55,
                linestyle=(0, (3.0, 1.8)),
                alpha=0.96,
                zorder=7,
            )
        )


def add_exposure_panel(
    fig: plt.Figure,
    spec,
    grid: np.ndarray,
    lat_edges: np.ndarray,
    lon_edges: np.ndarray,
    norm,
    label: str,
    title: str,
    text: str,
    hotspots: pd.DataFrame,
):
    ax = fig.add_subplot(spec, projection=ccrs.Robinson())
    plot_world_base(ax)
    mesh = ax.pcolormesh(
        lon_edges,
        lat_edges,
        grid,
        transform=ccrs.PlateCarree(),
        cmap=EXPOSURE_CMAP,
        norm=norm,
        shading="auto",
        rasterized=True,
        zorder=2,
    )
    draw_hotspots(ax, hotspots)
    panel_title(ax, label, title)
    ax.text(
        0.985,
        0.030,
        text,
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=4.75,
        color=NEUTRAL_DARK,
        linespacing=1.08,
        bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="none", alpha=0.96),
        zorder=9,
    )
    return mesh


def add_risk_panel(
    fig: plt.Figure,
    spec,
    reliable_grid: np.ndarray,
    low_support_grid: np.ndarray,
    lat_edges: np.ndarray,
    lon_edges: np.ndarray,
    norm,
    label: str,
    title: str,
    text: str,
    hotspots: pd.DataFrame,
):
    ax = fig.add_subplot(spec, projection=ccrs.Robinson())
    plot_world_base(ax)
    ax.pcolormesh(
        lon_edges,
        lat_edges,
        low_support_grid,
        transform=ccrs.PlateCarree(),
        cmap=RISK_CMAP,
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
        cmap=RISK_CMAP,
        norm=norm,
        shading="auto",
        rasterized=True,
        zorder=3,
    )
    draw_hotspots(ax, hotspots)
    panel_title(ax, label, title)
    ax.text(
        0.985,
        0.030,
        text,
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=4.75,
        color=NEUTRAL_DARK,
        linespacing=1.08,
        bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="none", alpha=0.96),
        zorder=9,
    )
    return mesh


def high_risk_set(grid: pd.DataFrame) -> set[tuple[int, int]]:
    work = grid[
        (grid["RiskSupportSamples"] >= MIN_RISK_SUPPORT_SAMPLES)
        & (grid["ExposureFrequency"] >= COMMON_EXPOSURE_MIN)
        & (grid["LowResistanceRisk"] >= COMMON_LOW_RT_MIN)
        & (grid["LowLowRisk"] >= COMMON_LL_MIN)
    ]
    return set(work[["LatBin", "LonBin"]].itertuples(index=False, name=None))


def pair_summary(global_grid: pd.DataFrame, humid_grid: pd.DataFrame) -> pd.Series:
    g = global_grid.set_index(["LatBin", "LonBin"])
    h = humid_grid.set_index(["LatBin", "LonBin"])
    merged = g[["ExposureFrequency", "LowResistanceRisk", "LowLowRisk", "Reliable"]].join(
        h[["ExposureFrequency", "LowResistanceRisk", "LowLowRisk", "Reliable"]],
        lsuffix="_global",
        rsuffix="_humid",
        how="outer",
    )
    rows = {}
    for metric in ["ExposureFrequency", "LowResistanceRisk", "LowLowRisk"]:
        sub = merged[[f"{metric}_global", f"{metric}_humid"]].dropna()
        rows[f"{metric}_spearman"] = float(sub.corr(method="spearman").iloc[0, 1]) if len(sub) > 2 else np.nan
        rows[f"{metric}_pearson"] = float(sub.corr(method="pearson").iloc[0, 1]) if len(sub) > 2 else np.nan
        rows[f"{metric}_common_cells"] = int(len(sub))

    global_set = high_risk_set(global_grid)
    humid_set = high_risk_set(humid_grid)
    rows["global_compound_cells"] = int(len(global_set))
    rows["humid_compound_cells"] = int(len(humid_set))
    rows["compound_overlap_cells"] = int(len(global_set & humid_set))
    rows["compound_union_cells"] = int(len(global_set | humid_set))
    rows["compound_jaccard"] = float(len(global_set & humid_set) / len(global_set | humid_set)) if (global_set | humid_set) else np.nan
    rows["global_compound_retained_by_humid"] = float(len(global_set & humid_set) / len(global_set)) if global_set else np.nan
    return pd.Series(rows)


def export_source_tables(
    grids: dict[str, pd.DataFrame],
    high_events: dict[str, pd.DataFrame],
    summaries: dict[str, pd.Series],
    hotspots: pd.DataFrame,
    pair: pd.Series,
) -> None:
    source_cols = [
        "Threshold_Name",
        "Dose_Threshold",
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
        "RiskSupportSamples",
        "RiskSupportPixels",
        "RiskSupportWeight",
        "LowResistanceCases",
        "LowLowCases",
        "Reliable",
        "LowSupport",
    ]
    pd.concat(
        [df[source_cols].sort_values(["Threshold_Name", "LatBin", "LonBin"]) for df in grids.values()],
        ignore_index=True,
    ).to_csv(SOURCE_GRID, index=False)

    event_rows = []
    keep_event_cols = [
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
    for name, df in high_events.items():
        tmp = df[[col for col in keep_event_cols if col in df.columns]].copy()
        tmp.insert(0, "Threshold_Name", name)
        event_rows.append(tmp)
    pd.concat(event_rows, ignore_index=True).to_csv(SOURCE_EVENTS, index=False)

    summary = pd.concat(
        [series.rename(name) for name, series in summaries.items()],
        axis=1,
    )
    pair.to_frame("threshold_comparison").join(summary, how="outer").to_csv(SOURCE_SUMMARY)
    hotspots.to_csv(SOURCE_HOTSPOTS, index=False)


def build_figure() -> tuple[plt.Figure, dict[str, pd.Series], pd.Series]:
    configure_style()
    pixel, event, thresholds, rt_threshold, rs_threshold = load_inputs()

    grids: dict[str, pd.DataFrame] = {}
    grid_arrays: dict[str, dict[str, np.ndarray]] = {}
    high_events: dict[str, pd.DataFrame] = {}
    summaries: dict[str, pd.Series] = {}
    lat_edges = lon_edges = None
    for name, threshold in thresholds.items():
        grid, arrays, events, summary, lat_edges, lon_edges = aggregate_for_threshold(
            pixel,
            event,
            name,
            threshold,
            rt_threshold,
            rs_threshold,
        )
        grids[name] = grid
        grid_arrays[name] = arrays
        high_events[name] = events
        summaries[name] = summary

    hotspots = infer_common_hotspots(grids["global"])
    pair = pair_summary(grids["global"], grids["humid"])
    export_source_tables(grids, high_events, summaries, hotspots, pair)

    fig = plt.figure(figsize=(mm_to_in(183), mm_to_in(96)), dpi=600)
    gs = fig.add_gridspec(
        nrows=3,
        ncols=3,
        height_ratios=[1.0, 1.0, 0.055],
        left=0.032,
        right=0.985,
        bottom=0.086,
        top=0.945,
        wspace=0.045,
        hspace=-0.080,
    )
    exposure_bounds = np.array([1, 2, 3, 4, 5, 6, 8, 10, 12, 16], dtype=float)
    risk_bounds = np.array([0, 0.2, 0.4, 0.6, 0.8, 1.0001], dtype=float)
    exposure_norm = BoundaryNorm(exposure_bounds, EXPOSURE_CMAP.N)
    risk_norm = BoundaryNorm(risk_bounds, RISK_CMAP.N)

    global_text = f"T={thresholds['global']:.2f}\n{int(summaries['global']['high_dose_event_count'])} events"
    humid_extra = int(summaries["humid"]["high_dose_event_count"] - summaries["global"]["high_dose_event_count"])
    humid_text = f"T={thresholds['humid']:.2f}\n{int(summaries['humid']['high_dose_event_count'])} events (+{humid_extra})"
    risk_text_global = (
        f"n>={MIN_RISK_SUPPORT_SAMPLES}: {int(summaries['global']['reliable_grid_cells']):,}\n"
        f"n=1-2: {int(summaries['global']['low_support_grid_cells']):,}"
    )
    risk_text_humid = (
        f"n>={MIN_RISK_SUPPORT_SAMPLES}: {int(summaries['humid']['reliable_grid_cells']):,}\n"
        f"n=1-2: {int(summaries['humid']['low_support_grid_cells']):,}"
    )

    exposure_mesh = add_exposure_panel(
        fig,
        gs[0, 0],
        grid_arrays["global"]["ExposureFrequency"],
        lat_edges,
        lon_edges,
        exposure_norm,
        "a",
        "Global threshold: exposure",
        global_text,
        hotspots,
    )
    risk_mesh = add_risk_panel(
        fig,
        gs[0, 1],
        grid_arrays["global"]["LowResistanceRisk_Reliable"],
        grid_arrays["global"]["LowResistanceRisk_LowSupport"],
        lat_edges,
        lon_edges,
        risk_norm,
        "b",
        "Global threshold: Low-Rt risk",
        risk_text_global,
        hotspots,
    )
    add_risk_panel(
        fig,
        gs[0, 2],
        grid_arrays["global"]["LowLowRisk_Reliable"],
        grid_arrays["global"]["LowLowRisk_LowSupport"],
        lat_edges,
        lon_edges,
        risk_norm,
        "c",
        "Global threshold: LL risk",
        risk_text_global,
        hotspots,
    )
    add_exposure_panel(
        fig,
        gs[1, 0],
        grid_arrays["humid"]["ExposureFrequency"],
        lat_edges,
        lon_edges,
        exposure_norm,
        "d",
        "Humid threshold: exposure",
        humid_text,
        hotspots,
    )
    add_risk_panel(
        fig,
        gs[1, 1],
        grid_arrays["humid"]["LowResistanceRisk_Reliable"],
        grid_arrays["humid"]["LowResistanceRisk_LowSupport"],
        lat_edges,
        lon_edges,
        risk_norm,
        "e",
        "Humid threshold: Low-Rt risk",
        risk_text_humid,
        hotspots,
    )
    add_risk_panel(
        fig,
        gs[1, 2],
        grid_arrays["humid"]["LowLowRisk_Reliable"],
        grid_arrays["humid"]["LowLowRisk_LowSupport"],
        lat_edges,
        lon_edges,
        risk_norm,
        "f",
        "Humid threshold: LL risk",
        risk_text_humid,
        hotspots,
    )

    cax0 = fig.add_subplot(gs[2, 0])
    cb0 = fig.colorbar(
        exposure_mesh,
        cax=cax0,
        orientation="horizontal",
        ticks=[1, 2, 3, 4, 5, 6, 8, 10, 12],
        boundaries=exposure_bounds,
        spacing="proportional",
    )
    cb0.outline.set_linewidth(0.35)
    cb0.ax.tick_params(length=2.0, width=0.35, pad=1.5)
    cb0.ax.xaxis.set_major_formatter(FuncFormatter(exposure_formatter))
    cb0.set_label("High-dose events per 0.5 deg cell", labelpad=1.4)

    cax1 = fig.add_subplot(gs[2, 1:])
    cb1 = fig.colorbar(
        risk_mesh,
        cax=cax1,
        orientation="horizontal",
        ticks=[0, 0.2, 0.4, 0.6, 0.8, 1.0],
        boundaries=risk_bounds,
        spacing="proportional",
    )
    cb1.outline.set_linewidth(0.35)
    cb1.ax.tick_params(length=2.0, width=0.35, pad=1.5)
    cb1.ax.xaxis.set_major_formatter(FuncFormatter(percent_formatter))
    cb1.set_label("Risk fraction (pale: n=1-2)", labelpad=1.4)
    return fig, summaries, pair


def save_figure(fig: plt.Figure) -> None:
    fig.savefig(f"{OUT_BASE}.svg", dpi=600)
    fig.savefig(f"{OUT_BASE}.pdf", dpi=600)
    fig.savefig(f"{OUT_BASE}.png", dpi=300)
    fig.savefig(f"{OUT_BASE}.tiff", dpi=600)


def main() -> None:
    fig, summaries, pair = build_figure()
    save_figure(fig)
    plt.close(fig)

    print(f"Saved {OUT_BASE}.svg/.pdf/.png/.tiff")
    print(
        "events global/humid="
        f"{int(summaries['global']['high_dose_event_count'])}/"
        f"{int(summaries['humid']['high_dose_event_count'])}"
    )
    print(f"compound jaccard={pair['compound_jaccard']:.3f}")
    print(f"LL risk Spearman={pair['LowLowRisk_spearman']:.3f}")
    print(f"Saved {SOURCE_GRID}")
    print(f"Saved {SOURCE_SUMMARY}")
    print(f"Saved {SOURCE_HOTSPOTS}")


if __name__ == "__main__":
    main()
