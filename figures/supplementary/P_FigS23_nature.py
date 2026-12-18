"""
Figure S23: Robustness of risk maps to minimum sample-count thresholds.

Panel map:
  a-d. Low-resistance risk under high-dose MYD at increasing grid-cell support thresholds.
  e-h. Low-low state risk under high-dose MYD at increasing grid-cell support thresholds.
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

OUT_BASE = OUT_DIR / "FigureS23_risk_map_min_sample_robustness_Nature"
SOURCE_GRID = OUT_DIR / "FigureS23_risk_map_min_sample_grid.csv"
SOURCE_SUMMARY = OUT_DIR / "FigureS23_risk_map_min_sample_summary.csv"
SOURCE_HOTSPOTS = OUT_DIR / "FigureS23_risk_map_min_sample_hotspots.csv"

MIN_EVENT_PIXEL_COUNT = 5
SUPPORT_THRESHOLDS = [1, 2, 3, 4]
MAIN_SUPPORT_THRESHOLD = 3
MAP_BIN_DEGREES = 0.5
LAT_MIN = -60.0
LAT_MAX = 82.0

COMMON_EXPOSURE_MIN = 5
COMMON_LOW_RT_MIN = 0.6
COMMON_LL_MIN = 0.3
MAX_COMMON_HOTSPOTS = 4

NEUTRAL_DARK = "#272727"
NEUTRAL_MID = "#6F6F6F"
HOTSPOT_FRAME = "#00A6B2"

LOW_RT_CMAP = LinearSegmentedColormap.from_list(
    "low_rt_risk_s26",
    ["#FCF8EF", "#EBD39A", "#D39961", "#B8584E", "#74313C"],
)
LL_CMAP = LinearSegmentedColormap.from_list(
    "ll_risk_s26",
    ["#FCF7F7", "#EAC0BB", "#D2837F", "#B64B4B", "#6F242E"],
)


def mm_to_in(value: float) -> float:
    return value / 25.4


def configure_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "font.size": 6.3,
            "axes.titlesize": 6.8,
            "axes.labelsize": 6.0,
            "xtick.labelsize": 5.2,
            "ytick.labelsize": 5.2,
            "legend.fontsize": 5.4,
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


def support_label(value: int) -> str:
    return f"n>={value}"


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
        0.075,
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


def aggregate_risk_grid(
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

    grids = {
        "LowResistanceRisk": grid_from_summary(grid, lat_edges, lon_edges, "LowResistanceRisk"),
        "LowLowRisk": grid_from_summary(grid, lat_edges, lon_edges, "LowLowRisk"),
        "RiskSupportSamples": grid_from_summary(grid, lat_edges, lon_edges, "RiskSupportSamples"),
        "ExposureFrequency": grid_from_summary(grid, lat_edges, lon_edges, "ExposureFrequency"),
    }
    summary = pd.Series(
        {
            "high_dose_event_count": int(len(high_events)),
            "high_dose_pixel_records": int(len(high_pixel)),
            "high_dose_unique_pixels": int(high_pixel[["Lat", "Lon"]].drop_duplicates().shape[0]),
            "state_ready_records": int(len(state_ready)),
            "state_ready_unique_pixels": int(state_ready[["Lat", "Lon"]].drop_duplicates().shape[0]),
            "low_resistance_fraction": float(state_ready["LowResistance"].mean()),
            "low_low_fraction": float(state_ready["LowLowState"].mean()),
        }
    )
    return grid, lat_edges, lon_edges, grids, summary


def infer_common_hotspots(grid: pd.DataFrame) -> pd.DataFrame:
    common = grid[
        (grid["ExposureFrequency"] >= COMMON_EXPOSURE_MIN)
        & (grid["RiskSupportSamples"] >= MAIN_SUPPORT_THRESHOLD)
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


def draw_map_panel(
    fig: plt.Figure,
    spec,
    risk_grid: np.ndarray,
    support_grid: np.ndarray,
    lat_edges: np.ndarray,
    lon_edges: np.ndarray,
    cmap,
    norm,
    support_threshold: int,
    label: str,
    title: str,
    hotspots: pd.DataFrame,
    show_hotspots: bool = False,
):
    ax = fig.add_subplot(spec, projection=ccrs.Robinson())
    plot_world_base(ax)

    masked = np.where(support_grid >= support_threshold, risk_grid, np.nan)

    mesh = ax.pcolormesh(
        lon_edges,
        lat_edges,
        masked,
        transform=ccrs.PlateCarree(),
        cmap=cmap,
        norm=norm,
        shading="auto",
        rasterized=True,
        zorder=2,
    )

    if show_hotspots:
        draw_hotspots(ax, hotspots)

    panel_title(ax, label, title)
    return mesh


def support_summary(grid: pd.DataFrame) -> pd.DataFrame:
    rows = []
    total_low_rt_cells = int(
        (grid["RiskSupportSamples"].ge(1) & grid["LowResistanceRisk"].notna()).sum()
    )
    total_ll_cells = int((grid["RiskSupportSamples"].ge(1) & grid["LowLowRisk"].notna()).sum())
    main_low_rt_high = set(
        grid.loc[
            grid["RiskSupportSamples"].ge(MAIN_SUPPORT_THRESHOLD)
            & grid["LowResistanceRisk"].ge(COMMON_LOW_RT_MIN),
            ["LatBin", "LonBin"],
        ].itertuples(index=False, name=None)
    )
    main_ll_high = set(
        grid.loc[
            grid["RiskSupportSamples"].ge(MAIN_SUPPORT_THRESHOLD)
            & grid["LowLowRisk"].ge(COMMON_LL_MIN),
            ["LatBin", "LonBin"],
        ].itertuples(index=False, name=None)
    )

    for support_threshold in SUPPORT_THRESHOLDS:
        for metric, high_cutoff, total_cells, main_high in [
            ("LowResistanceRisk", COMMON_LOW_RT_MIN, total_low_rt_cells, main_low_rt_high),
            ("LowLowRisk", COMMON_LL_MIN, total_ll_cells, main_ll_high),
        ]:
            visible = grid[grid["RiskSupportSamples"].ge(support_threshold) & grid[metric].notna()].copy()
            high_cells = set(
                visible.loc[visible[metric].ge(high_cutoff), ["LatBin", "LonBin"]].itertuples(
                    index=False,
                    name=None,
                )
            )
            rows.append(
                {
                    "metric": metric,
                    "support_threshold": support_threshold,
                    "visible_cells": int(len(visible)),
                    "retained_fraction_vs_n_ge_1": float(len(visible) / total_cells) if total_cells else np.nan,
                    "median_risk": float(visible[metric].median()) if len(visible) else np.nan,
                    "mean_risk": float(visible[metric].mean()) if len(visible) else np.nan,
                    "high_risk_cutoff": high_cutoff,
                    "high_risk_cells": int(len(high_cells)),
                    "main_high_risk_cells_retained": int(len(main_high & high_cells)),
                    "main_high_risk_retained_fraction": float(len(main_high & high_cells) / len(main_high))
                    if main_high
                    else np.nan,
                }
            )
    return pd.DataFrame(rows)


def export_source_tables(grid: pd.DataFrame, summary: pd.DataFrame, hotspots: pd.DataFrame) -> None:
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
        "RiskSupportSamples",
        "RiskSupportPixels",
        "RiskSupportWeight",
        "LowResistanceCases",
        "LowLowCases",
    ]
    grid[source_cols].sort_values(["LatBin", "LonBin"]).to_csv(SOURCE_GRID, index=False)
    summary.to_csv(SOURCE_SUMMARY, index=False)
    hotspots.to_csv(SOURCE_HOTSPOTS, index=False)


def build_figure() -> tuple[plt.Figure, pd.DataFrame]:
    configure_style()
    pixel, high_events, dose_threshold, rt_threshold, rs_threshold = load_inputs()
    grid, lat_edges, lon_edges, grids, base_summary = aggregate_risk_grid(
        pixel,
        high_events,
        rt_threshold,
        rs_threshold,
    )
    hotspots = infer_common_hotspots(grid)
    summary = support_summary(grid)
    for key, value in base_summary.items():
        summary[key] = value
    summary["dose_threshold"] = dose_threshold
    summary["rt_threshold"] = rt_threshold
    summary["rs_threshold"] = rs_threshold
    summary["min_event_pixel_count"] = MIN_EVENT_PIXEL_COUNT
    summary["main_support_threshold"] = MAIN_SUPPORT_THRESHOLD
    summary["common_hotspot_count"] = int(len(hotspots))
    export_source_tables(grid, summary, hotspots)

    risk_bounds = np.array([0, 0.2, 0.4, 0.6, 0.8, 1.0001], dtype=float)
    low_rt_norm = BoundaryNorm(risk_bounds, LOW_RT_CMAP.N)
    ll_norm = BoundaryNorm(risk_bounds, LL_CMAP.N)

    # 4 rows × 2 cols for maps, plus 1 narrow column for colorbars
    fig = plt.figure(figsize=(mm_to_in(183), mm_to_in(150)), dpi=600)
    gs = fig.add_gridspec(
        nrows=4,
        ncols=3,
        width_ratios=[1, 1, 0.035],
        left=0.035,
        right=0.965,
        bottom=0.055,
        top=0.96,
        wspace=0.045,
        hspace=0.11,
    )

    letters = list("abcdefgh")
    support_grid = grids["RiskSupportSamples"]

    # support thresholds in the order to display
    thresholds = SUPPORT_THRESHOLDS  # e.g. [1, 2, 3, 4]

    # map each threshold to its subplot position (4 rows × 2 cols)
    # top two rows: Low-Rt
    # bottom two rows: LL
    pos_map = {
        0: (0, 0),  # n>=1
        1: (0, 1),  # n>=2
        2: (1, 0),  # n>=3
        3: (1, 1),  # n>=4
    }

    low_mesh = None
    ll_mesh = None

    # ---------- top half: Low-Rt ----------
    for i, support_threshold in enumerate(thresholds):
        row, col = pos_map[i]
        title_suffix = f"n ≥ {support_threshold}"
        if support_threshold == MAIN_SUPPORT_THRESHOLD:
            title_suffix += " (main)"

        show_hotspots = support_threshold == MAIN_SUPPORT_THRESHOLD

        low_mesh = draw_map_panel(
            fig,
            gs[row, col],
            grids["LowResistanceRisk"],
            support_grid,
            lat_edges,
            lon_edges,
            LOW_RT_CMAP,
            low_rt_norm,
            support_threshold,
            letters[i],
            f"Low-Rt risk, {title_suffix}",
            hotspots,
            show_hotspots=show_hotspots,
        )

    # ---------- bottom half: LL ----------
    for i, support_threshold in enumerate(thresholds):
        row, col = pos_map[i]
        title_suffix = f"n ≥ {support_threshold}"
        if support_threshold == MAIN_SUPPORT_THRESHOLD:
            title_suffix += " (main)"

        show_hotspots = support_threshold == MAIN_SUPPORT_THRESHOLD

        ll_mesh = draw_map_panel(
            fig,
            gs[row + 2, col],
            grids["LowLowRisk"],
            support_grid,
            lat_edges,
            lon_edges,
            LL_CMAP,
            ll_norm,
            support_threshold,
            letters[i + 4],
            f"LL risk, {title_suffix}",
            hotspots,
            show_hotspots=show_hotspots,
        )

    # ---------- colorbars ----------
    # top colorbar for Low-Rt, spanning first two rows
    cax_low = fig.add_subplot(gs[0:2, 2])
    cbar_low = fig.colorbar(
        low_mesh,
        cax=cax_low,
        orientation="vertical",
        ticks=[0, 0.2, 0.4, 0.6, 0.8, 1.0],
        boundaries=risk_bounds,
        spacing="proportional",
    )
    cbar_low.outline.set_linewidth(0.35)
    cbar_low.ax.tick_params(length=2.0, width=0.35, pad=1.5, labelsize=5.8)
    cbar_low.ax.yaxis.set_major_formatter(FuncFormatter(percent_formatter))
    cbar_low.set_label("Low-Rt fraction", labelpad=2.0, fontsize=6.0)

    # bottom colorbar for LL, spanning last two rows
    cax_ll = fig.add_subplot(gs[2:4, 2])
    cbar_ll = fig.colorbar(
        ll_mesh,
        cax=cax_ll,
        orientation="vertical",
        ticks=[0, 0.2, 0.4, 0.6, 0.8, 1.0],
        boundaries=risk_bounds,
        spacing="proportional",
    )
    cbar_ll.outline.set_linewidth(0.35)
    cbar_ll.ax.tick_params(length=2.0, width=0.35, pad=1.5, labelsize=5.8)
    cbar_ll.ax.yaxis.set_major_formatter(FuncFormatter(percent_formatter))
    cbar_ll.set_label("LL fraction", labelpad=2.0, fontsize=6.0)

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

    main_rows = summary[summary["support_threshold"] == MAIN_SUPPORT_THRESHOLD]
    low_rt_cells = int(main_rows.loc[main_rows["metric"] == "LowResistanceRisk", "visible_cells"].iloc[0])
    ll_cells = int(main_rows.loc[main_rows["metric"] == "LowLowRisk", "visible_cells"].iloc[0])
    print(f"Saved {OUT_BASE}.svg/.pdf/.png/.tiff")
    print(f"main support n>={MAIN_SUPPORT_THRESHOLD}: Low-Rt cells={low_rt_cells}; LL cells={ll_cells}")
    print(f"Saved {SOURCE_GRID}")
    print(f"Saved {SOURCE_SUMMARY}")
    print(f"Saved {SOURCE_HOTSPOTS}")


if __name__ == "__main__":
    main()
