"""
Figure 6: Historical hotspots of high-dose MYD exposure and
stability-state risk.

Panel map:
  a. High-dose MYD exposure risk, n_highdose / n_valid
  b. Low-resistance risk, count(high-dose and LH/LL) / n_valid
  c. Low-low state risk, count(high-dose and LL) / n_valid
  d. Valid event-pixel sample support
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

OUT_BASE = OUT_DIR / "Figure6_high_dose_risk_hotspots_Nature"
SOURCE_GRID = OUT_DIR / "Figure6_high_dose_risk_hotspot_grid.csv"
SOURCE_EVENTS = OUT_DIR / "Figure6_high_dose_event_list.csv"
SOURCE_SUMMARY = OUT_DIR / "Figure6_high_dose_risk_summary.csv"
SOURCE_HOTSPOTS = OUT_DIR / "Figure6_common_high_risk_hotspots.csv"

MIN_PIXEL_COUNT = 5
MAP_BIN_DEGREES = 0.5
MIN_RISK_SUPPORT_SAMPLES = 3
LAT_MIN = -60.0
LAT_MAX = 82.0
MAX_COMMON_HOTSPOTS = 4
COMMON_HOTSPOT_QUANTILE = 0.85

NEUTRAL_DARK = "#272727"
NEUTRAL_MID = "#6F6F6F"
HOTSPOT_FRAME = "#F2B705"
HOTSPOT_FRAME_SHADOW = "#1F1F1F"
LOW_SUPPORT_COLOR = "#D2D2D2"
LOW_SUPPORT_EDGE = "#8C8C8C"

MIN_DISPLAY_LON_WIDTH = 12.0   # degrees
MIN_DISPLAY_LAT_HEIGHT = 8.0   # degrees

EXPOSURE_CMAP = LinearSegmentedColormap.from_list(
    "exposure",
    ["#F7FAFA", "#C9DED9", "#83B7B9", "#3F7E98", "#144C73"],
)
LOW_RT_CMAP = LinearSegmentedColormap.from_list(
    "low_rt_risk",
    ["#FCF8EF", "#EBD39A", "#D39961", "#B8584E", "#74313C"],
)
LL_CMAP = LinearSegmentedColormap.from_list(
    "ll_risk",
    ["#FCF7F7", "#EAC0BB", "#D2837F", "#B64B4B", "#6F242E"],
)
SUPPORT_CMAP = LinearSegmentedColormap.from_list(
    "support",
    ["#F7F7F7", "#D6D8D8", "#A9AFB4", "#717E8B", "#3D4B59"],
)
LOW_SUPPORT_CMAP = ListedColormap([LOW_SUPPORT_COLOR])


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
    if series.dtype == bool:
        return series.fillna(False)
    return series.astype(str).str.strip().str.lower().isin({"true", "1", "yes"})


def require_columns(df: pd.DataFrame, cols: list[str], table_name: str) -> None:
    missing = [col for col in cols if col not in df.columns]
    if missing:
        raise ValueError(f"{table_name} is missing required columns: {missing}")


def percent_formatter(value: float, _pos: int) -> str:
    return f"{value * 100:.0f}%"


def support_formatter(value: float, _pos: int) -> str:
    return f"{value:.0f}"


def region_name_from_center(lat: float, lon: float) -> str:
    if 34 <= lat <= 42 and -104 <= lon <= -92:
        return "Central Great Plains"
    if -21 <= lat <= -12 and 126 <= lon <= 139:
        return "Northern Australia"
    if -38 <= lat <= -29 and 142 <= lon <= 155:
        return "Southeastern Australia"
    if -9 <= lat <= 0 and -48 <= lon <= -35:
        return "Northeastern Brazil"

    ns = "N" if lat >= 0 else "S"
    ew = "E" if lon >= 0 else "W"
    return f"{abs(lat):.1f}{ns}, {abs(lon):.1f}{ew}"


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


def load_inputs() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, float, float, float]:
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

    if "Dose_Total" not in event:
        event["Dose_Total"] = np.log1p(pd.to_numeric(event["I_sum_abs"], errors="coerce"))

    for col in ["Event_ID", "Pixel_Count", "Dose_Total", "Rt_GlobalThreshold", "Rs_GlobalThreshold"]:
        event[col] = pd.to_numeric(event[col], errors="coerce")
    for col in ["Event_ID", "Lat", "Lon", "Rt_Resistance", "Rs_Resilience_for_state"]:
        pixel[col] = pd.to_numeric(pixel[col], errors="coerce")

    event = event[
        (event["Pixel_Count"] >= MIN_PIXEL_COUNT)
        & event["Dose_Total"].notna()
        & event["Event_ID"].notna()
    ].copy()
    pixel = pixel[pixel["Event_ID"].notna() & pixel["Lat"].notna() & pixel["Lon"].notna()].copy()
    pixel["For_State_Analysis"] = as_bool(pixel["For_State_Analysis"])

    threshold = float(pd.read_csv(MAIN_RESULT_CSV).iloc[0]["threshold"])
    rt_threshold = float(event["Rt_GlobalThreshold"].dropna().iloc[0])
    rs_threshold = float(event["Rs_GlobalThreshold"].dropna().iloc[0])

    high_events = event[event["Dose_Total"] > threshold].copy()
    return pixel, event, high_events, threshold, rt_threshold, rs_threshold


def bin_index(values: pd.Series, edges: np.ndarray) -> np.ndarray:
    return np.digitize(values.to_numpy(dtype=float), edges) - 1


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


def aggregate_hotspots(
    pixel: pd.DataFrame,
    event: pd.DataFrame,
    high_events: pd.DataFrame,
    dose_threshold: float,
    rt_threshold: float,
    rs_threshold: float,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, dict[str, np.ndarray], pd.Series]:
    lat_edges = np.arange(LAT_MIN, LAT_MAX + MAP_BIN_DEGREES, MAP_BIN_DEGREES)
    lon_edges = np.arange(-180.0, 180.0 + MAP_BIN_DEGREES, MAP_BIN_DEGREES)

    event_key = event[["Event_ID", "Dose_Total"]].copy()
    event_key["Event_ID"] = event_key["Event_ID"].astype(int)
    pixel_with_dose = pixel.copy()
    pixel_with_dose["Event_ID"] = pixel_with_dose["Event_ID"].astype(int)
    pixel_with_dose = pixel_with_dose.merge(event_key, on="Event_ID", how="inner")
    pixel_with_dose["HighDose"] = pixel_with_dose["Dose_Total"] > dose_threshold
    pixel_with_dose["AreaWeight"] = np.cos(np.deg2rad(pixel_with_dose["Lat"].clip(-89.9, 89.9))).clip(lower=0)

    valid = pixel_with_dose[
        pixel_with_dose["For_State_Analysis"]
        & pixel_with_dose["Rt_Resistance"].notna()
        & pixel_with_dose["Rs_Resilience_for_state"].notna()
        & (pixel_with_dose["Rt_Resistance"] >= 0)
        & (pixel_with_dose["Rs_Resilience_for_state"] > 0)
    ].copy()
    valid["LowResistance"] = valid["Rt_Resistance"] < rt_threshold
    valid["LowLowState"] = valid["LowResistance"] & (valid["Rs_Resilience_for_state"] < rs_threshold)
    valid["HighDoseLowResistance"] = valid["HighDose"] & valid["LowResistance"]
    valid["HighDoseLowLow"] = valid["HighDose"] & valid["LowLowState"]
    valid["LatBin"] = bin_index(valid["Lat"], lat_edges)
    valid["LonBin"] = bin_index(valid["Lon"], lon_edges)
    valid = valid[
        (valid["LatBin"] >= 0)
        & (valid["LatBin"] < len(lat_edges) - 1)
        & (valid["LonBin"] >= 0)
        & (valid["LonBin"] < len(lon_edges) - 1)
    ].copy()

    rows = []
    for (lat_bin, lon_bin), group in valid.groupby(["LatBin", "LonBin"], observed=True):
        n_valid = int(len(group))
        n_highdose = int(group["HighDose"].sum())
        low_rt_cases = int(group["HighDoseLowResistance"].sum())
        ll_cases = int(group["HighDoseLowLow"].sum())
        rows.append(
            {
                "LatBin": int(lat_bin),
                "LonBin": int(lon_bin),
                "N_Valid": n_valid,
                "N_HighDose": n_highdose,
                "HighDoseExposure": n_highdose / n_valid if n_valid else np.nan,
                "LowResistanceRisk": low_rt_cases / n_valid if n_valid else np.nan,
                "LowLowRisk": ll_cases / n_valid if n_valid else np.nan,
                "RiskSupportSamples": n_valid,
                "RiskSupportPixels": int(group[["Lat", "Lon"]].drop_duplicates().shape[0]),
                "RiskSupportWeight": float(group["AreaWeight"].sum()),
                "HighDoseLowResistanceCases": low_rt_cases,
                "HighDoseLowLowCases": ll_cases,
            }
        )
    grid = pd.DataFrame(rows)
    grid["Lat_Center"] = lat_edges[grid["LatBin"].to_numpy(dtype=int)] + MAP_BIN_DEGREES / 2.0
    grid["Lon_Center"] = lon_edges[grid["LonBin"].to_numpy(dtype=int)] + MAP_BIN_DEGREES / 2.0
    grid["Bin_Degrees"] = MAP_BIN_DEGREES

    support = grid["RiskSupportSamples"].fillna(0)
    reliable = support >= MIN_RISK_SUPPORT_SAMPLES
    low_support = (support > 0) & (support < MIN_RISK_SUPPORT_SAMPLES)
    grid["HighDoseExposure_Reliable"] = grid["HighDoseExposure"].where(reliable)
    grid["HighDoseExposure_LowSupport"] = grid["HighDoseExposure"].where(low_support)
    grid["LowResistanceRisk_Reliable"] = grid["LowResistanceRisk"].where(reliable)
    grid["LowResistanceRisk_LowSupport"] = grid["LowResistanceRisk"].where(low_support)
    grid["LowLowRisk_Reliable"] = grid["LowLowRisk"].where(reliable)
    grid["LowLowRisk_LowSupport"] = grid["LowLowRisk"].where(low_support)
    grid["LowSupportFlag"] = low_support.astype(int)
    grid["ReliableSupportFlag"] = reliable.astype(int)
    grid["LowSupportMask"] = np.where(low_support, 1.0, np.nan)

    grids = {
        "HighDoseExposure_Reliable": grid_from_summary(grid, lat_edges, lon_edges, "HighDoseExposure_Reliable"),
        "HighDoseExposure_LowSupport": grid_from_summary(grid, lat_edges, lon_edges, "HighDoseExposure_LowSupport"),
        "LowResistanceRisk_Reliable": grid_from_summary(grid, lat_edges, lon_edges, "LowResistanceRisk_Reliable"),
        "LowResistanceRisk_LowSupport": grid_from_summary(grid, lat_edges, lon_edges, "LowResistanceRisk_LowSupport"),
        "LowLowRisk_Reliable": grid_from_summary(grid, lat_edges, lon_edges, "LowLowRisk_Reliable"),
        "LowLowRisk_LowSupport": grid_from_summary(grid, lat_edges, lon_edges, "LowLowRisk_LowSupport"),
        "RiskSupportSamples": grid_from_summary(grid, lat_edges, lon_edges, "RiskSupportSamples"),
        "LowSupportMask": grid_from_summary(grid, lat_edges, lon_edges, "LowSupportMask"),
    }

    summary = pd.Series(
        {
            "retained_event_count": int(len(event)),
            "high_dose_event_count": int(len(high_events)),
            "valid_event_pixel_records": int(len(valid)),
            "valid_unique_pixels": int(valid[["Lat", "Lon"]].drop_duplicates().shape[0]),
            "high_dose_valid_records": int(valid["HighDose"].sum()),
            "high_dose_exposure": float(valid["HighDose"].mean()),
            "low_resistance_risk": float(valid["HighDoseLowResistance"].mean()),
            "low_low_risk": float(valid["HighDoseLowLow"].mean()),
            "low_resistance_given_highdose": float(valid.loc[valid["HighDose"], "LowResistance"].mean()),
            "low_low_given_highdose": float(valid.loc[valid["HighDose"], "LowLowState"].mean()),
            "min_risk_support_samples": MIN_RISK_SUPPORT_SAMPLES,
            "low_support_grid_cells": int(low_support.sum()),
            "reliable_grid_cells": int(reliable.sum()),
            "common_hotspot_quantile": COMMON_HOTSPOT_QUANTILE,
        }
    )
    return grid, lat_edges, lon_edges, grids, summary


def expand_box_to_min_size(lon_min, lon_max, lat_min, lat_max,
                           min_lon_width=12.0, min_lat_height=8.0):
    lon_center = (lon_min + lon_max) / 2.0
    lat_center = (lat_min + lat_max) / 2.0

    lon_width = max(lon_max - lon_min, min_lon_width)
    lat_height = max(lat_max - lat_min, min_lat_height)

    display_lon_min = lon_center - lon_width / 2.0
    display_lon_max = lon_center + lon_width / 2.0
    display_lat_min = lat_center - lat_height / 2.0
    display_lat_max = lat_center + lat_height / 2.0

    display_lat_min = max(display_lat_min, LAT_MIN)
    display_lat_max = min(display_lat_max, LAT_MAX)

    return display_lon_min, display_lon_max, display_lat_min, display_lat_max


def infer_common_hotspots(grid: pd.DataFrame) -> pd.DataFrame:
    """Find broad cells where the upper tails of all three risk layers co-occur."""
    reliable = grid[grid["RiskSupportSamples"].fillna(0) >= MIN_RISK_SUPPORT_SAMPLES].copy()
    if reliable.empty:
        return pd.DataFrame()

    exposure_cutoff = float(reliable["HighDoseExposure"].quantile(COMMON_HOTSPOT_QUANTILE))
    low_rt_cutoff = float(reliable["LowResistanceRisk"].quantile(COMMON_HOTSPOT_QUANTILE))
    ll_cutoff = float(reliable["LowLowRisk"].quantile(COMMON_HOTSPOT_QUANTILE))
    common = reliable[
        (reliable["HighDoseExposure"] >= exposure_cutoff)
        & (reliable["LowResistanceRisk"] >= low_rt_cutoff)
        & (reliable["LowLowRisk"] >= ll_cutoff)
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
        box_lon_min = component_df["Lon_Center"].min() - 1.6
        box_lon_max = component_df["Lon_Center"].max() + 1.6
        box_lat_min = component_df["Lat_Center"].min() - 1.2
        box_lat_max = component_df["Lat_Center"].max() + 1.2

        display_lon_min, display_lon_max, display_lat_min, display_lat_max = expand_box_to_min_size(
            box_lon_min, box_lon_max, box_lat_min, box_lat_max,
            min_lon_width=12.0,
            min_lat_height=8.0,
        )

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
                "Box_Lat_Min": float(box_lat_min),
                "Box_Lat_Max": float(box_lat_max),
                "Box_Lon_Min": float(box_lon_min),
                "Box_Lon_Max": float(box_lon_max),
                "Display_Lat_Min": float(display_lat_min),
                "Display_Lat_Max": float(display_lat_max),
                "Display_Lon_Min": float(display_lon_min),
                "Display_Lon_Max": float(display_lon_max),
                "Mean_HighDoseExposure": float(component_df["HighDoseExposure"].mean()),
                "Mean_RiskSupportSamples": float(component_df["RiskSupportSamples"].mean()),
                "Mean_LowResistanceRisk": float(component_df["LowResistanceRisk"].mean()),
                "Mean_LowLowRisk": float(component_df["LowLowRisk"].mean()),
                "HighDoseExposure_Cutoff": exposure_cutoff,
                "LowResistanceRisk_Cutoff": low_rt_cutoff,
                "LowLowRisk_Cutoff": ll_cutoff,
            }
        )

    ranked = pd.DataFrame(rows).sort_values(
        ["N_Common_Cells", "Mean_HighDoseExposure", "Mean_LowLowRisk"],
        ascending=False,
    )
    selected = []
    min_separation_deg = 8.0
    for row in ranked.itertuples(index=False):
        separated = True
        for prev in selected:
            mean_lat = np.deg2rad((row.Center_Lat + prev["Center_Lat"]) / 2.0)
            distance = np.hypot(row.Center_Lat - prev["Center_Lat"], (row.Center_Lon - prev["Center_Lon"]) * np.cos(mean_lat))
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
        hotspots.insert(
            1,
            "Region_Name",
            [
                region_name_from_center(float(row.Center_Lat), float(row.Center_Lon))
                for row in hotspots.itertuples(index=False)
            ],
        )
        hotspots["Support_Threshold"] = f"n >= {MIN_RISK_SUPPORT_SAMPLES}"
        hotspots["Denominator"] = "all state-ready event-pixel samples in hotspot grid cells"
    return hotspots


def draw_common_hotspots(ax, hotspots: pd.DataFrame) -> None:
    if hotspots.empty:
        return
    for row in hotspots.itertuples(index=False):
        lon_min = getattr(row, "Display_Lon_Min", row.Box_Lon_Min)
        lon_max = getattr(row, "Display_Lon_Max", row.Box_Lon_Max)
        lat_min = getattr(row, "Display_Lat_Min", row.Box_Lat_Min)
        lat_max = getattr(row, "Display_Lat_Max", row.Box_Lat_Max)

        width = lon_max - lon_min
        height = lat_max - lat_min
        halo = Rectangle(
            (lon_min, lat_min),
            width=width,
            height=height,
            transform=ccrs.PlateCarree(),
            facecolor="none",
            edgecolor=HOTSPOT_FRAME_SHADOW,
            linewidth=1.05,
            alpha=0.72,
            zorder=6,
        )
        outline = Rectangle(
            (lon_min, lat_min),
            width=width,
            height=height,
            transform=ccrs.PlateCarree(),
            facecolor="none",
            edgecolor=HOTSPOT_FRAME,
            linewidth=0.58,
            alpha=0.96,
            zorder=7,
        )
        ax.add_patch(halo)
        ax.add_patch(outline)
        ax.text(
            lon_min + 15,
            lat_max - 4,
            row.Hotspot_Label,
            transform=ccrs.PlateCarree(),
            ha="left",
            va="top",
            fontsize=6.0,
            fontweight="bold",
            color=NEUTRAL_DARK,
            bbox=dict(
                boxstyle="round,pad=0.13",
                facecolor="white",
                edgecolor=HOTSPOT_FRAME,
                linewidth=0.45,
                alpha=0.94,
            ),
            zorder=8,
        )


def add_map_panel(
    fig: plt.Figure,
    map_spec,
    cbar_spec,
    grid: np.ndarray,
    lat_edges: np.ndarray,
    lon_edges: np.ndarray,
    cmap,
    norm,
    title_label: str,
    title_text: str,
    cbar_label: str,
    low_support_mask: np.ndarray | None = None,
    cbar_formatter=None,
    cbar_ticks=None,
    cbar_boundaries=None,
    cbar_extend: str = "neither",
    hotspots: pd.DataFrame | None = None,
) -> None:
    ax = fig.add_subplot(map_spec, projection=ccrs.Robinson())
    plot_world_base(ax)
    if low_support_mask is not None:
        ax.pcolormesh(
            lon_edges,
            lat_edges,
            low_support_mask,
            transform=ccrs.PlateCarree(),
            cmap=LOW_SUPPORT_CMAP,
            shading="auto",
            alpha=0.96,
            rasterized=True,
            zorder=2,
        )
    mesh = ax.pcolormesh(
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
    if hotspots is not None:
        draw_common_hotspots(ax, hotspots)
    panel_title(ax, title_label, title_text, y=1.008)

    cax = fig.add_subplot(cbar_spec)
    cbar = fig.colorbar(
        mesh,
        cax=cax,
        orientation="horizontal",
        extend=cbar_extend,
        ticks=cbar_ticks,
        boundaries=cbar_boundaries,
        spacing="proportional",
    )
    cbar.outline.set_linewidth(0.35)
    cbar.ax.tick_params(length=2.0, width=0.35, pad=1.5)
    if cbar_formatter is not None:
        cbar.ax.xaxis.set_major_formatter(FuncFormatter(cbar_formatter))
    cbar.set_label(cbar_label, labelpad=1.5)


def export_source_data(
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
        "N_Valid",
        "N_HighDose",
        "HighDoseExposure",
        "HighDoseExposure_Reliable",
        "HighDoseExposure_LowSupport",
        "LowResistanceRisk",
        "LowResistanceRisk_Reliable",
        "LowResistanceRisk_LowSupport",
        "LowLowRisk",
        "LowLowRisk_Reliable",
        "LowLowRisk_LowSupport",
        "LowSupportFlag",
        "ReliableSupportFlag",
        "RiskSupportSamples",
        "RiskSupportPixels",
        "RiskSupportWeight",
        "HighDoseLowResistanceCases",
        "HighDoseLowLowCases",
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
    summary.to_frame("value").to_csv(SOURCE_SUMMARY)
    hotspots.to_csv(SOURCE_HOTSPOTS, index=False)


def build_figure() -> plt.Figure:
    configure_style()
    pixel, event, high_events, threshold, rt_threshold, rs_threshold = load_inputs()
    grid, lat_edges, lon_edges, grids, summary = aggregate_hotspots(
        pixel,
        event,
        high_events,
        threshold,
        rt_threshold,
        rs_threshold,
    )
    summary["dose_threshold"] = threshold
    summary["rt_threshold"] = rt_threshold
    summary["rs_threshold"] = rs_threshold
    hotspots = infer_common_hotspots(grid)
    summary["common_hotspot_count"] = int(len(hotspots))
    export_source_data(grid, high_events, summary, hotspots)

    fig = plt.figure(figsize=(mm_to_in(183), mm_to_in(128)), dpi=600)
    outer = fig.add_gridspec(
        nrows=2,
        ncols=2,
        left=0.035,
        right=0.965,
        top=0.995,
        bottom=0.135,
        hspace=0.150,
        wspace=0.070,
    )

    specs = []
    for i in range(2):
        for j in range(2):
            sub = outer[i, j].subgridspec(2, 1, height_ratios=[1.0, 0.025], hspace=-0.200)
            specs.append((sub[0], sub[1]))

    support_grid = grids["RiskSupportSamples"]
    exposure_bounds = np.array([0, 0.05, 0.10, 0.20, 0.35, 0.50, 0.70, 1.0001], dtype=float)
    risk_bounds = np.array([0, 0.2, 0.4, 0.6, 0.8, 1.0001], dtype=float)
    support_bounds = np.array([1, 2, 3, 5, 8, 13, 21, 34, 55], dtype=float)

    add_map_panel(
        fig,
        specs[0][0],
        specs[0][1],
        grids["HighDoseExposure_Reliable"],
        lat_edges,
        lon_edges,
        EXPOSURE_CMAP,
        BoundaryNorm(exposure_bounds, EXPOSURE_CMAP.N),
        "a",
        "High-dose exposure frequency",
        "High-dose / all valid samples",
        low_support_mask=grids["LowSupportMask"],
        cbar_formatter=percent_formatter,
        cbar_ticks=[0, 0.10, 0.20, 0.35, 0.50, 0.70, 1.0],
        cbar_boundaries=exposure_bounds,
        hotspots=hotspots,
    )
    add_map_panel(
        fig,
        specs[1][0],
        specs[1][1],
        grids["LowResistanceRisk_Reliable"],
        lat_edges,
        lon_edges,
        LOW_RT_CMAP,
        BoundaryNorm(risk_bounds, LOW_RT_CMAP.N),
        "b",
        "High-dose with low-Rt states",
        "High-dose low-Rt / all valid samples",
        low_support_mask=grids["LowSupportMask"],
        cbar_formatter=percent_formatter,
        cbar_ticks=[0, 0.2, 0.4, 0.6, 0.8, 1.0],
        cbar_boundaries=risk_bounds,
        hotspots=hotspots,
    )
    add_map_panel(
        fig,
        specs[2][0],
        specs[2][1],
        grids["LowLowRisk_Reliable"],
        lat_edges,
        lon_edges,
        LL_CMAP,
        BoundaryNorm(risk_bounds, LL_CMAP.N),
        "c",
        "High-dose with LL states",
        "High-dose LL / all valid samples",
        low_support_mask=grids["LowSupportMask"],
        cbar_formatter=percent_formatter,
        cbar_ticks=[0, 0.2, 0.4, 0.6, 0.8, 1.0],
        cbar_boundaries=risk_bounds,
        hotspots=hotspots,
    )
    add_map_panel(
        fig,
        specs[3][0],
        specs[3][1],
        support_grid,
        lat_edges,
        lon_edges,
        SUPPORT_CMAP,
        BoundaryNorm(support_bounds, SUPPORT_CMAP.N),
        "d",
        "Sample support for estimates",
        "Valid event-pixel samples per cell",
        cbar_formatter=support_formatter,
        cbar_ticks=[1, 2, 3, 5, 8, 13, 21, 34, 55],
        cbar_boundaries=support_bounds,
        cbar_extend="max",
        hotspots=hotspots,
    )
    fig.legend(
        handles=[
            Rectangle((0, 0), 1, 1, facecolor=LOW_SUPPORT_COLOR, edgecolor=LOW_SUPPORT_EDGE, linewidth=0.45, label="Low support (n = 1-2)"),
            Rectangle((0, 0), 1, 1, facecolor="none", edgecolor=HOTSPOT_FRAME, linewidth=0.75, label="H1-H4 diagnostic hotspots"),
        ],
        loc="lower center",
        bbox_to_anchor=(0.52, 0.040),
        ncol=2,
        frameon=False,
        handlelength=1.0,
        columnspacing=1.4,
        handletextpad=0.45,
        fontsize=5.7,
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
    print(f"Saved {SOURCE_EVENTS}")
    print(f"Saved {SOURCE_SUMMARY}")
    print(f"Saved {SOURCE_HOTSPOTS}")


if __name__ == "__main__":
    main()
