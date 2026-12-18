"""
Figure S21: Boundary values and structural zeros in threshold diagnostics.

Panel map:
  a. Raw Rt_Resistance distribution with the plotting boundary made explicit.
  b. Rt_Resistance quantile context for the global Rt threshold.
  c. Dose-wise frequency of structural zeros in LL_Ratio_w.
  d. Threshold diagnostic for LL occurrence, Has_LL = LL_Ratio_w > 0.
  e. Threshold diagnostic after retaining only positive LL_Ratio_w values.
  f. Event-zone minimum pixel-count sensitivity for LL threshold support.
"""

from __future__ import annotations

from pathlib import Path
import warnings

import matplotlib as mpl

mpl.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from matplotlib.lines import Line2D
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
EVENT_QUADRANT_CSV = (
    ROOT
    / "res"
    / "selected_scheme_runs"
    / "B_lag18_rec0p0_stable3_ecom0p05_mindur6_event_level_global_quadrant.csv"
)
EVENT_DOSE_CSV = (
    ROOT
    / "res"
    / "selected_scheme_runs"
    / "B_lag18_rec0p0_stable3_ecom0p05_mindur6_event_level_global_quadrant_with_dose.csv"
)
EVENT_ZONE_CSV = ROOT / "res" / "threshold_detection_diagnostics" / "B_event_zone_level_with_dose.csv"
MAIN_THRESHOLD_CSV = ROOT / "res" / "threshold_detection" / "B_main_threshold_result.csv"

OUT_BASE = OUT_DIR / "FigureS21_boundary_zero_sensitivity_Nature"
SOURCE_RT_HIST = OUT_DIR / "FigureS21_rt_resistance_histogram.csv"
SOURCE_RT_QUANTILES = OUT_DIR / "FigureS21_rt_resistance_quantiles.csv"
SOURCE_ZERO_BINS = OUT_DIR / "FigureS21_event_zero_dose_bins.csv"
SOURCE_THRESHOLD_FITS = OUT_DIR / "FigureS21_boundary_zero_threshold_fits.csv"
SOURCE_THRESHOLD_SCANS = OUT_DIR / "FigureS21_boundary_zero_threshold_scans.csv"
SOURCE_ZONE_SENSITIVITY = OUT_DIR / "FigureS21_event_zone_minpixel_threshold_sensitivity.csv"
SOURCE_ZONE_SENSITIVITY_COMPAT = OUT_DIR / "FigureS21_event_zone_minpixel_sensitivity.csv"
SOURCE_SUMMARY = OUT_DIR / "FigureS21_boundary_zero_summary.csv"

MIN_PIXEL_COUNT = 5
N_BINS = 12
N_BOOT = 400
RANDOM_STATE = 2407
EPS = 1.0e-4

RT_COLOR = "#5F7F99"
RT_BOUNDARY_COLOR = "#B35C48"
RT_THRESHOLD_COLOR = "#274B63"
ZERO_COLOR = "#7A6E9A"
OCCUR_COLOR = "#2F806F"
POSITIVE_COLOR = "#B64B4B"
HUMID_COLOR = "#3F7E98"
SEMI_COLOR = "#B7763A"
NEUTRAL_DARK = "#282828"
NEUTRAL_MID = "#707070"
NEUTRAL_LIGHT = "#D9D9D9"
PANEL_BG = "#FAFAFA"

ZONE_LABELS = {
    "humid_mask": "Humid",
    "semi_arid_mask": "Semi-arid",
}
ZONE_COLORS = {
    "humid_mask": HUMID_COLOR,
    "semi_arid_mask": SEMI_COLOR,
}


def mm_to_in(value: float) -> float:
    return value / 25.4


def configure_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "font.size": 6.5,
            "axes.titlesize": 7.0,
            "axes.labelsize": 6.3,
            "xtick.labelsize": 5.6,
            "ytick.labelsize": 5.6,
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
    return series.astype(str).str.lower().isin(["true", "1", "yes", "y"])


def require_columns(df: pd.DataFrame, cols: list[str], name: str) -> None:
    missing = [col for col in cols if col not in df.columns]
    if missing:
        raise ValueError(f"{name} missing required columns: {missing}")


def percent_formatter(value: float, _pos: int) -> str:
    return f"{value * 100:.0f}%"


def rt_transform(values: np.ndarray | pd.Series | float) -> np.ndarray:
    return np.log10(np.asarray(values, dtype=float) + 1.0)


def rt_tick_positions(max_rt: float) -> tuple[list[float], list[str]]:
    ticks = [0, 1, 10, 50, 100, 300, 1000]
    ticks = [value for value in ticks if value <= max_rt * 1.02]
    labels = [str(value) for value in ticks]
    return rt_transform(np.asarray(ticks)).tolist(), labels


def safe_logit(values: np.ndarray, eps: float = EPS) -> np.ndarray:
    clipped = np.clip(np.asarray(values, dtype=float), eps, 1.0 - eps)
    return np.log(clipped / (1.0 - clipped))


def expit(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    return 1.0 / (1.0 + np.exp(-values))


def design_matrix(x: np.ndarray, threshold: float | None = None) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    if threshold is None:
        return np.column_stack([np.ones_like(x), x])
    return np.column_stack([np.ones_like(x), x, np.maximum(0.0, x - threshold)])


def candidate_thresholds(x: np.ndarray) -> np.ndarray:
    qs = np.linspace(0.15, 0.85, 121)
    candidates = np.unique(np.nanquantile(x, qs))
    return candidates[np.isfinite(candidates)]


def weighted_mean(values: pd.Series, weights: pd.Series) -> float:
    v = values.to_numpy(dtype=float)
    w = weights.to_numpy(dtype=float)
    valid = np.isfinite(v) & np.isfinite(w) & (w > 0)
    if valid.sum() == 0:
        return np.nan
    return float(np.average(v[valid], weights=w[valid]))


def wilson_interval(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n <= 0:
        return np.nan, np.nan
    p = k / n
    denom = 1.0 + z**2 / n
    center = (p + z**2 / (2.0 * n)) / denom
    half = z * np.sqrt((p * (1.0 - p) / n) + (z**2 / (4.0 * n**2))) / denom
    return max(0.0, center - half), min(1.0, center + half)


def bootstrap_weighted_mean(values: np.ndarray, weights: np.ndarray, rng: np.random.Generator) -> tuple[float, float]:
    values = np.asarray(values, dtype=float)
    weights = np.asarray(weights, dtype=float)
    valid = np.isfinite(values) & np.isfinite(weights) & (weights > 0)
    values = values[valid]
    weights = weights[valid]
    if len(values) < 3:
        mean = float(np.average(values, weights=weights)) if len(values) else np.nan
        return mean, mean

    boot = np.empty(N_BOOT, dtype=float)
    for i in range(N_BOOT):
        idx = rng.integers(0, len(values), len(values))
        boot[i] = np.average(values[idx], weights=weights[idx])
    return float(np.nanpercentile(boot, 2.5)), float(np.nanpercentile(boot, 97.5))


def load_inputs() -> tuple[pd.DataFrame, float, pd.DataFrame, float, pd.DataFrame]:
    pixel_cols = [
        "Event_ID",
        "Lat",
        "Lon",
        "Rt_Resistance",
        "Rs_Resilience_for_state",
        "For_State_Analysis",
    ]
    pixel = pd.read_csv(PIXEL_STABILITY_CSV, usecols=pixel_cols).replace([np.inf, -np.inf], np.nan)
    require_columns(pixel, pixel_cols, "Pixel-level stability table")
    pixel["For_State_Analysis"] = as_bool(pixel["For_State_Analysis"])
    for col in ["Event_ID", "Lat", "Lon", "Rt_Resistance", "Rs_Resilience_for_state"]:
        pixel[col] = pd.to_numeric(pixel[col], errors="coerce")
    pixel = pixel[
        pixel["For_State_Analysis"]
        & pixel["Rt_Resistance"].notna()
        & pixel["Rs_Resilience_for_state"].notna()
        & (pixel["Rt_Resistance"] >= 0)
        & (pixel["Rs_Resilience_for_state"] > 0)
    ].copy()

    quadrant = pd.read_csv(EVENT_QUADRANT_CSV).replace([np.inf, -np.inf], np.nan)
    require_columns(quadrant, ["Rt_GlobalThreshold"], "Event-level quadrant table")
    rt_threshold = float(pd.to_numeric(quadrant["Rt_GlobalThreshold"], errors="coerce").dropna().iloc[0])

    event = pd.read_csv(EVENT_DOSE_CSV).replace([np.inf, -np.inf], np.nan)
    if "Dose_Total" not in event.columns:
        event["Dose_Total"] = np.log1p(pd.to_numeric(event["I_sum_abs"], errors="coerce"))
    require_columns(event, ["Event_ID", "Pixel_Count", "Dose_Total", "LL_Ratio_w", "AreaWeight_Sum"], "Event-dose table")
    for col in ["Event_ID", "Pixel_Count", "Dose_Total", "LL_Ratio_w", "AreaWeight_Sum"]:
        event[col] = pd.to_numeric(event[col], errors="coerce")
    event["LL_Ratio_w"] = event["LL_Ratio_w"].clip(0, 1)
    event = event[
        (event["Pixel_Count"] >= MIN_PIXEL_COUNT)
        & event["Dose_Total"].notna()
        & event["LL_Ratio_w"].notna()
        & event["AreaWeight_Sum"].notna()
    ].copy()
    event["Has_LL"] = event["LL_Ratio_w"] > 0
    event["Zero_LL"] = ~event["Has_LL"]

    main_threshold = float(pd.read_csv(MAIN_THRESHOLD_CSV).iloc[0]["threshold"])

    zone = pd.read_csv(
        EVENT_ZONE_CSV,
        usecols=["Event_ID", "AI_Zone", "Pixel_Count", "AreaWeight_Sum", "Dose_Total", "LL_Ratio_w"],
    ).replace([np.inf, -np.inf], np.nan)
    require_columns(
        zone,
        ["Event_ID", "AI_Zone", "Pixel_Count", "AreaWeight_Sum", "Dose_Total", "LL_Ratio_w"],
        "Event-zone table",
    )
    for col in ["Event_ID", "Pixel_Count", "AreaWeight_Sum", "Dose_Total", "LL_Ratio_w"]:
        zone[col] = pd.to_numeric(zone[col], errors="coerce")
    zone["LL_Ratio_w"] = zone["LL_Ratio_w"].clip(0, 1)
    zone = zone[
        zone["AI_Zone"].isin(ZONE_LABELS)
        & zone["Dose_Total"].notna()
        & zone["LL_Ratio_w"].notna()
        & zone["AreaWeight_Sum"].notna()
        & zone["Pixel_Count"].notna()
    ].copy()
    return pixel, rt_threshold, event, main_threshold, zone


def rt_histogram(pixel: pd.DataFrame) -> pd.DataFrame:
    rt = pixel["Rt_Resistance"].to_numpy(dtype=float)
    x = rt_transform(rt)
    x_max = float(np.nanmax(x))
    edges = np.linspace(0.0, x_max * 1.002, 58)
    weights = np.full(len(x), 1.0 / len(x))
    counts, edges = np.histogram(x, bins=edges, weights=weights)
    raw_left = (10.0**edges[:-1]) - 1.0
    raw_right = (10.0**edges[1:]) - 1.0
    return pd.DataFrame(
        {
            "bin_left_log10_1p_rt": edges[:-1],
            "bin_right_log10_1p_rt": edges[1:],
            "bin_mid_log10_1p_rt": (edges[:-1] + edges[1:]) / 2.0,
            "rt_left_raw": raw_left,
            "rt_right_raw": raw_right,
            "pixel_share": counts,
        }
    )


def rt_quantiles(pixel: pd.DataFrame, rt_threshold: float) -> pd.DataFrame:
    probs = np.array([0, 0.01, 0.05, 0.25, 0.50, 0.75, 0.95, 0.99, 1.00])
    values = np.nanquantile(pixel["Rt_Resistance"].to_numpy(dtype=float), probs)
    out = pd.DataFrame(
        {
            "quantile": probs,
            "Rt_Resistance": values,
            "log10_1p_Rt_Resistance": rt_transform(values),
        }
    )
    extra = pd.DataFrame(
        [
            {
                "quantile": np.nan,
                "Rt_Resistance": rt_threshold,
                "log10_1p_Rt_Resistance": float(rt_transform(rt_threshold)),
                "label": "Rt_GlobalThreshold",
            }
        ]
    )
    out["label"] = [f"q{int(p * 100):02d}" for p in probs]
    return pd.concat([out, extra], ignore_index=True)


def binary_dose_bins(event: pd.DataFrame, value_col: str) -> pd.DataFrame:
    work = event[["Dose_Total", value_col, "AreaWeight_Sum"]].replace([np.inf, -np.inf], np.nan).dropna().copy()
    work = work.sort_values("Dose_Total")
    work["Bin"] = pd.qcut(work["Dose_Total"], q=N_BINS, duplicates="drop")

    rows = []
    for bin_id, (_, group) in enumerate(work.groupby("Bin", observed=True), start=1):
        y = group[value_col].astype(bool)
        k = int(y.sum())
        n = int(len(group))
        lo, hi = wilson_interval(k, n)
        rows.append(
            {
                "bin_id": bin_id,
                "response": value_col,
                "Dose_Total": float(group["Dose_Total"].mean()),
                "proportion": k / n,
                "ci_low": lo,
                "ci_high": hi,
                "n_events": n,
                "weight_sum": float(group["AreaWeight_Sum"].sum()),
                "dose_min": float(group["Dose_Total"].min()),
                "dose_max": float(group["Dose_Total"].max()),
            }
        )
    return pd.DataFrame(rows)


def positive_ll_bins(event: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    work = event.loc[event["LL_Ratio_w"] > 0, ["Dose_Total", "LL_Ratio_w", "AreaWeight_Sum"]].dropna().copy()
    work = work.sort_values("Dose_Total")
    work["Bin"] = pd.qcut(work["Dose_Total"], q=N_BINS, duplicates="drop")

    rows = []
    for bin_id, (_, group) in enumerate(work.groupby("Bin", observed=True), start=1):
        y_lo, y_hi = bootstrap_weighted_mean(
            group["LL_Ratio_w"].to_numpy(dtype=float),
            group["AreaWeight_Sum"].to_numpy(dtype=float),
            rng,
        )
        rows.append(
            {
                "bin_id": bin_id,
                "response": "LL_Ratio_w_positive_only",
                "Dose_Total": weighted_mean(group["Dose_Total"], group["AreaWeight_Sum"]),
                "proportion": weighted_mean(group["LL_Ratio_w"], group["AreaWeight_Sum"]),
                "ci_low": y_lo,
                "ci_high": y_hi,
                "n_events": int(len(group)),
                "weight_sum": float(group["AreaWeight_Sum"].sum()),
                "dose_min": float(group["Dose_Total"].min()),
                "dose_max": float(group["Dose_Total"].max()),
            }
        )
    return pd.DataFrame(rows)


def fit_threshold_wls_logit(
    df: pd.DataFrame,
    response: str,
    y_col: str,
    x_col: str = "Dose_Total",
    weight_col: str = "AreaWeight_Sum",
    q_low: float = 0.10,
    q_high: float = 0.90,
    n_grid: int = 80,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Match the notebook threshold diagnostic: WLS on logit-transformed response."""
    data = df[[x_col, y_col, weight_col]].replace([np.inf, -np.inf], np.nan).dropna().copy()
    x = data[x_col].to_numpy(dtype=float)
    y = safe_logit(data[y_col].to_numpy(dtype=float))
    weights = data[weight_col].to_numpy(dtype=float)
    weights = np.where(np.isfinite(weights) & (weights > 0), weights, 1.0)
    n = len(data)

    linear = sm.WLS(y, design_matrix(x), weights=weights).fit()
    candidates = np.unique(np.quantile(x, np.linspace(q_low, q_high, n_grid)))
    scan_rows = []
    best_result = None
    best_threshold = np.nan

    for threshold in candidates:
        result = sm.WLS(y, design_matrix(x, threshold), weights=weights).fit()
        row = {
            "response": response,
            "threshold": float(threshold),
            "n_left": int(np.sum(x <= threshold)),
            "n_right": int(np.sum(x > threshold)),
            "aic": float(result.aic),
            "bic": float(result.bic),
            "p_slope_change": float(result.pvalues[2]),
        }
        scan_rows.append(row)
        if best_result is None or result.aic < best_result.aic:
            best_result = result
            best_threshold = float(threshold)

    if best_result is None:
        raise RuntimeError(f"No valid threshold fit for {response}")

    rows = [
        {
            "response": response,
            "model": "linear",
            "threshold": np.nan,
            "n": n,
            "aic": float(linear.aic),
            "bic": float(linear.bic),
            "p_slope_change": np.nan,
            "linear_slope": float(linear.params[1]),
            "linear_p_slope": float(linear.pvalues[1]),
            "slope_before": np.nan,
            "slope_after": np.nan,
            "slope_change": np.nan,
            "beta_0": float(linear.params[0]),
            "beta_1": float(linear.params[1]),
            "beta_2": np.nan,
        },
        {
            "response": response,
            "model": "piecewise",
            "threshold": best_threshold,
            "n": n,
            "aic": float(best_result.aic),
            "bic": float(best_result.bic),
            "p_slope_change": float(best_result.pvalues[2]),
            "linear_slope": float(linear.params[1]),
            "linear_p_slope": float(linear.pvalues[1]),
            "slope_before": float(best_result.params[1]),
            "slope_after": float(best_result.params[1] + best_result.params[2]),
            "slope_change": float(best_result.params[2]),
            "beta_0": float(best_result.params[0]),
            "beta_1": float(best_result.params[1]),
            "beta_2": float(best_result.params[2]),
        },
    ]
    summary = pd.DataFrame(rows)
    summary["delta_aic_linear_minus_piecewise"] = float(rows[0]["aic"] - rows[1]["aic"])
    summary["delta_bic_linear_minus_piecewise"] = float(rows[0]["bic"] - rows[1]["bic"])

    x_grid = np.linspace(float(np.nanmin(x)), float(np.nanmax(x)), 360)
    curves = pd.concat(
        [
            pd.DataFrame(
                {
                    "response": response,
                    "model": "linear",
                    "Dose_Total": x_grid,
                    "fit_response": expit(design_matrix(x_grid) @ linear.params),
                    "threshold": np.nan,
                }
            ),
            pd.DataFrame(
                {
                    "response": response,
                    "model": "piecewise",
                    "Dose_Total": x_grid,
                    "fit_response": expit(design_matrix(x_grid, best_threshold) @ best_result.params),
                    "threshold": best_threshold,
                }
            ),
        ],
        ignore_index=True,
    )
    return summary, curves, pd.DataFrame(scan_rows)


def fit_logistic_occurrence(event: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    return fit_threshold_wls_logit(event, response="Has_LL", y_col="Has_LL")


def fit_positive_ll(event: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    work = event.loc[event["LL_Ratio_w"] > 0].copy()
    return fit_threshold_wls_logit(work, response="LL_Ratio_w_positive_only", y_col="LL_Ratio_w")


def zone_minpixel_sensitivity(zone: pd.DataFrame) -> pd.DataFrame:
    thresholds = [1, 5, 10, 20]
    rows = []
    for min_pixels in thresholds:
        for zone_name, group in zone.groupby("AI_Zone", observed=True):
            sub = group[group["Pixel_Count"] >= min_pixels].copy()
            if len(sub) < 60:
                rows.append(
                    {
                        "AI_Zone": zone_name,
                        "zone_label": ZONE_LABELS[zone_name],
                        "min_pixel_count": min_pixels,
                        "n_event_zones": int(len(sub)),
                        "threshold": np.nan,
                        "delta_aic_linear_minus_piecewise": np.nan,
                        "delta_bic_linear_minus_piecewise": np.nan,
                        "p_slope_change": np.nan,
                        "threshold_supported": False,
                        "support_label": "too few",
                    }
                )
                continue
            fit_summary, _, _ = fit_threshold_wls_logit(
                sub,
                response=f"{zone_name}_LL_minpix{min_pixels}",
                y_col="LL_Ratio_w",
            )
            piece = fit_summary[fit_summary["model"] == "piecewise"].iloc[0]
            delta_aic = float(piece["delta_aic_linear_minus_piecewise"])
            delta_bic = float(piece["delta_bic_linear_minus_piecewise"])
            p_change = float(piece["p_slope_change"])
            supported = (delta_aic >= 2.0) and (delta_bic > 0.0) and (p_change < 0.05)
            rows.append(
                {
                    "AI_Zone": zone_name,
                    "zone_label": ZONE_LABELS[zone_name],
                    "min_pixel_count": min_pixels,
                    "n_event_zones": int(len(sub)),
                    "threshold": float(piece["threshold"]),
                    "delta_aic_linear_minus_piecewise": delta_aic,
                    "delta_bic_linear_minus_piecewise": delta_bic,
                    "p_slope_change": p_change,
                    "threshold_supported": bool(supported),
                    "support_label": "supported" if supported else "not supported",
                }
            )
    return pd.DataFrame(rows)


def summary_table(
    pixel: pd.DataFrame,
    event: pd.DataFrame,
    zone_sensitivity: pd.DataFrame,
    rt_threshold: float,
    main_threshold: float,
    fit_summary: pd.DataFrame,
) -> pd.DataFrame:
    rt = pixel["Rt_Resistance"].to_numpy(dtype=float)
    has_ll = fit_summary[(fit_summary["response"] == "Has_LL") & (fit_summary["model"] == "piecewise")].iloc[0]
    positive = fit_summary[
        (fit_summary["response"] == "LL_Ratio_w_positive_only")
        & (fit_summary["model"] == "piecewise")
    ].iloc[0]
    main_zone = zone_sensitivity[zone_sensitivity["min_pixel_count"] == 5]
    return pd.DataFrame(
        [
            {
                "n_state_pixels": int(len(pixel)),
                "rt_zero_pixels": int(np.sum(rt == 0)),
                "rt_le_1_share": float(np.mean(rt <= 1.0)),
                "rt_global_threshold": rt_threshold,
                "n_events": int(len(event)),
                "ll_zero_events": int((event["LL_Ratio_w"] <= 0).sum()),
                "ll_zero_share": float((event["LL_Ratio_w"] <= 0).mean()),
                "main_dose_threshold": main_threshold,
                "has_ll_threshold": float(has_ll["threshold"]),
                "has_ll_delta_aic": float(has_ll["delta_aic_linear_minus_piecewise"]),
                "positive_ll_threshold": float(positive["threshold"]),
                "positive_ll_delta_aic": float(positive["delta_aic_linear_minus_piecewise"]),
                "humid_minpix5_threshold": float(
                    main_zone.loc[main_zone["AI_Zone"] == "humid_mask", "threshold"].iloc[0]
                ),
                "humid_minpix5_delta_aic": float(
                    main_zone.loc[main_zone["AI_Zone"] == "humid_mask", "delta_aic_linear_minus_piecewise"].iloc[0]
                ),
                "humid_minpix5_threshold_supported": bool(
                    main_zone.loc[main_zone["AI_Zone"] == "humid_mask", "threshold_supported"].iloc[0]
                ),
                "semiarid_minpix5_threshold": float(
                    main_zone.loc[main_zone["AI_Zone"] == "semi_arid_mask", "threshold"].iloc[0]
                ),
                "semiarid_minpix5_delta_aic": float(
                    main_zone.loc[main_zone["AI_Zone"] == "semi_arid_mask", "delta_aic_linear_minus_piecewise"].iloc[0]
                ),
                "semiarid_minpix5_threshold_supported": bool(
                    main_zone.loc[main_zone["AI_Zone"] == "semi_arid_mask", "threshold_supported"].iloc[0]
                ),
            }
        ]
    )


def style_axis(ax: plt.Axes) -> None:
    ax.set_facecolor(PANEL_BG)
    ax.grid(axis="y", color="white", linewidth=0.85)
    ax.grid(axis="x", color="white", linewidth=0.5, alpha=0.9)
    ax.tick_params(length=2.5, width=0.45, color="#444444")


def panel_title(ax: plt.Axes, label: str, title: str, y: float = 1.035) -> None:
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
        0.050,
        y,
        title,
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=7.0,
        fontweight="bold",
        color="black",
    )


def draw_panel_a(ax: plt.Axes, hist: pd.DataFrame, pixel: pd.DataFrame, rt_threshold: float) -> None:
    rt = pixel["Rt_Resistance"].to_numpy(dtype=float)
    max_rt = float(np.nanmax(rt))
    boundary_x = float(rt_transform(1.0))
    threshold_x = float(rt_transform(rt_threshold))
    colors = np.where(hist["rt_right_raw"] <= 1.0, RT_BOUNDARY_COLOR, RT_COLOR)
    ax.bar(
        hist["bin_mid_log10_1p_rt"],
        hist["pixel_share"],
        width=hist["bin_right_log10_1p_rt"] - hist["bin_left_log10_1p_rt"],
        color=colors,
        edgecolor="white",
        linewidth=0.25,
        alpha=0.86,
        align="center",
        zorder=3,
    )
    ax.axvspan(0, boundary_x, color=RT_BOUNDARY_COLOR, alpha=0.12, lw=0, zorder=1)
    ax.axvline(threshold_x, color=RT_THRESHOLD_COLOR, lw=0.9, ls="--", zorder=4)
    ax.text(
        threshold_x,
        ax.get_ylim()[1] * 0.90,
        f"Rt T={rt_threshold:.1f}",
        ha="center",
        va="top",
        fontsize=5.2,
        color=RT_THRESHOLD_COLOR,
        bbox=dict(boxstyle="round,pad=0.12", fc="white", ec=RT_THRESHOLD_COLOR, lw=0.4, alpha=0.92),
        zorder=6,
    )
    ax.text(
        0.965,
        0.935,
        f"n={len(rt):,}\nRt<=1: {np.mean(rt <= 1.0) * 100:.1f}%",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=5.4,
        color=NEUTRAL_DARK,
        linespacing=1.15,
    )
    ticks, labels = rt_tick_positions(max_rt)
    ax.set_xticks(ticks)
    ax.set_xticklabels(labels)
    ax.set_xlim(-0.02, float(rt_transform(max_rt)) * 1.02)
    ax.set_xlabel("Raw Rt resistance (log-scaled axis)")
    ax.set_ylabel("Pixel share")
    ax.yaxis.set_major_formatter(FuncFormatter(percent_formatter))
    panel_title(ax, "a", "Rt boundary values in raw data")


def draw_panel_b(ax: plt.Axes, quant: pd.DataFrame, rt_threshold: float) -> None:
    q = quant.set_index("label")
    q01 = float(q.loc["q01", "log10_1p_Rt_Resistance"])
    q05 = float(q.loc["q05", "log10_1p_Rt_Resistance"])
    q25 = float(q.loc["q25", "log10_1p_Rt_Resistance"])
    q50 = float(q.loc["q50", "log10_1p_Rt_Resistance"])
    q75 = float(q.loc["q75", "log10_1p_Rt_Resistance"])
    q95 = float(q.loc["q95", "log10_1p_Rt_Resistance"])
    q99 = float(q.loc["q99", "log10_1p_Rt_Resistance"])
    x_thr = float(rt_transform(rt_threshold))
    max_rt = float(q.loc["q100", "Rt_Resistance"])

    ax.hlines(0.50, q01, q99, color=RT_COLOR, lw=3.0, alpha=0.28, zorder=2)
    ax.hlines(0.50, q05, q95, color=RT_COLOR, lw=8.0, alpha=0.32, zorder=3)
    ax.add_patch(Rectangle((q25, 0.37), q75 - q25, 0.26, facecolor=RT_COLOR, edgecolor="white", lw=0.65, alpha=0.62, zorder=4))
    ax.vlines(q50, 0.32, 0.68, color="white", lw=1.15, zorder=5)
    ax.vlines([q05, q25, q75, q95], 0.42, 0.58, color=RT_THRESHOLD_COLOR, lw=0.75, zorder=6)
    ax.axvline(x_thr, color=RT_THRESHOLD_COLOR, lw=0.95, ls="--", zorder=3)
    ax.scatter([x_thr], [0.50], s=31, facecolor="white", edgecolor=RT_THRESHOLD_COLOR, linewidth=0.9, zorder=7)

    text = (
        f"q50={q.loc['q50', 'Rt_Resistance']:.1f}\n"
        f"q95={q.loc['q95', 'Rt_Resistance']:.1f}\n"
        f"q99={q.loc['q99', 'Rt_Resistance']:.1f}"
    )
    ax.text(0.035, 0.91, text, transform=ax.transAxes, ha="left", va="top", fontsize=5.4, color=NEUTRAL_DARK)
    ax.text(
        x_thr,
        0.78,
        "global Rt T",
        ha="center",
        va="bottom",
        fontsize=5.2,
        color=RT_THRESHOLD_COLOR,
    )

    ticks, labels = rt_tick_positions(max_rt)
    ax.set_xticks(ticks)
    ax.set_xticklabels(labels)
    ax.set_xlim(-0.02, float(rt_transform(max_rt)) * 1.02)
    ax.set_ylim(0.0, 1.0)
    ax.set_yticks([])
    ax.set_xlabel("Raw Rt resistance (log-scaled axis)")
    panel_title(ax, "b", "Rt threshold against quantiles")


def draw_binary_bin_panel(
    ax: plt.Axes,
    bins: pd.DataFrame,
    main_threshold: float,
    color: str,
    ylabel: str,
    title_label: str,
    title: str,
) -> None:
    yerr = [
        np.maximum(0.0, bins["proportion"] - bins["ci_low"]),
        np.maximum(0.0, bins["ci_high"] - bins["proportion"]),
    ]
    ax.plot(bins["Dose_Total"], bins["proportion"], color=color, lw=1.25, alpha=0.75, zorder=3)
    ax.errorbar(
        bins["Dose_Total"],
        bins["proportion"],
        yerr=yerr,
        fmt="o",
        ms=3.5,
        mfc="white",
        mec=color,
        mew=0.8,
        ecolor=color,
        elinewidth=0.55,
        capsize=1.7,
        zorder=5,
    )
    ax.axvline(main_threshold, color=NEUTRAL_DARK, lw=0.75, ls="--", zorder=2)
    ax.text(
        main_threshold,
        0.965,
        f"main T={main_threshold:.2f}",
        transform=ax.get_xaxis_transform(),
        ha="center",
        va="top",
        fontsize=5.1,
        color=NEUTRAL_DARK,
        bbox=dict(boxstyle="round,pad=0.11", fc="white", ec=NEUTRAL_DARK, lw=0.35, alpha=0.90),
    )
    ax.set_xlim(4.15, 14.25)
    ax.set_ylim(-0.03, min(1.02, max(0.18, float(bins["ci_high"].max()) + 0.08)))
    ax.set_xlabel(r"MYD total dose, $\log(1+\Sigma |SPEI_{12}|)$")
    ax.set_ylabel(ylabel)
    ax.yaxis.set_major_formatter(FuncFormatter(percent_formatter))
    panel_title(ax, title_label, title)


def draw_panel_d(
    ax: plt.Axes,
    bins: pd.DataFrame,
    curves: pd.DataFrame,
    fit_summary: pd.DataFrame,
) -> None:
    yerr = [
        np.maximum(0.0, bins["proportion"] - bins["ci_low"]),
        np.maximum(0.0, bins["ci_high"] - bins["proportion"]),
    ]
    ax.plot(
        bins["Dose_Total"],
        bins["proportion"],
        color=OCCUR_COLOR,
        lw=1.25,
        alpha=0.68,
        zorder=3,
    )
    ax.errorbar(
        bins["Dose_Total"],
        bins["proportion"],
        yerr=yerr,
        fmt="o",
        ms=3.6,
        mfc="white",
        mec=OCCUR_COLOR,
        mew=0.8,
        ecolor=OCCUR_COLOR,
        elinewidth=0.55,
        capsize=1.7,
        zorder=5,
        label="Binned occurrence",
    )
    piece_summary = fit_summary[(fit_summary["response"] == "Has_LL") & (fit_summary["model"] == "piecewise")].iloc[0]
    threshold = float(piece_summary["threshold"])
    ax.axvline(threshold, color=OCCUR_COLOR, lw=0.9, ls="--", zorder=2, label="WLS-logit threshold")
    ax.text(
        0.04,
        0.09,
        "notebook WLS-logit\n"
        f"n={int(piece_summary['n'])}; T={threshold:.2f}\n"
        f"Delta AIC={piece_summary['delta_aic_linear_minus_piecewise']:.1f}",
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=5.4,
        color=NEUTRAL_DARK,
        linespacing=1.12,
    )
    ax.set_xlim(4.15, 14.25)
    ax.set_ylim(0.28, 1.03)
    ax.set_xlabel(r"MYD total dose, $\log(1+\Sigma |SPEI_{12}|)$")
    ax.set_ylabel("Probability LL present")
    ax.yaxis.set_major_formatter(FuncFormatter(percent_formatter))
    ax.legend(loc="lower right", handlelength=1.4, borderaxespad=0.22)
    panel_title(ax, "d", "Occurrence threshold: LL present")


def draw_panel_e(
    ax: plt.Axes,
    bins: pd.DataFrame,
    curves: pd.DataFrame,
    fit_summary: pd.DataFrame,
) -> None:
    yerr = [
        np.maximum(0.0, bins["proportion"] - bins["ci_low"]),
        np.maximum(0.0, bins["ci_high"] - bins["proportion"]),
    ]
    ax.errorbar(
        bins["Dose_Total"],
        bins["proportion"],
        yerr=yerr,
        fmt="o",
        ms=3.6,
        mfc="white",
        mec=POSITIVE_COLOR,
        mew=0.8,
        ecolor=POSITIVE_COLOR,
        elinewidth=0.55,
        capsize=1.7,
        zorder=5,
        label="Positive-only bins",
    )
    linear = curves[(curves["response"] == "LL_Ratio_w_positive_only") & (curves["model"] == "linear")]
    piece = curves[(curves["response"] == "LL_Ratio_w_positive_only") & (curves["model"] == "piecewise")]
    ax.plot(linear["Dose_Total"], linear["fit_response"], color=NEUTRAL_MID, lw=1.05, ls="--", zorder=3, label="Linear")
    ax.plot(piece["Dose_Total"], piece["fit_response"], color=POSITIVE_COLOR, lw=1.65, zorder=4, label="Piecewise")
    piece_summary = fit_summary[
        (fit_summary["response"] == "LL_Ratio_w_positive_only")
        & (fit_summary["model"] == "piecewise")
    ].iloc[0]
    threshold = float(piece_summary["threshold"])
    ax.axvline(threshold, color=POSITIVE_COLOR, lw=0.9, ls="--", zorder=2)
    ax.text(
        0.965,
        0.935,
        f"n={int(piece_summary['n'])}\nT={threshold:.2f}\nDelta AIC={piece_summary['delta_aic_linear_minus_piecewise']:.1f}",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=5.4,
        color=NEUTRAL_DARK,
        linespacing=1.12,
    )
    ax.set_xlim(4.15, 14.25)
    ax.set_ylim(-0.03, 0.98)
    ax.set_xlabel(r"MYD total dose, $\log(1+\Sigma |SPEI_{12}|)$")
    ax.set_ylabel("LL ratio | LL present")
    ax.yaxis.set_major_formatter(FuncFormatter(percent_formatter))
    ax.legend(loc="upper left", handlelength=1.4, borderaxespad=0.22)
    panel_title(ax, "e", "Positive-only LL response")


def draw_panel_f(ax: plt.Axes, sensitivity: pd.DataFrame) -> None:
    min_pixels = [1, 5, 10, 20]
    zone_order = ["semi_arid_mask", "humid_mask"]
    y_pos = {"semi_arid_mask": 0, "humid_mask": 1}

    ax.grid(False)
    ax.set_facecolor(PANEL_BG)
    for j, min_pixel in enumerate(min_pixels):
        for zone_name in zone_order:
            row = sensitivity[
                (sensitivity["AI_Zone"] == zone_name)
                & (sensitivity["min_pixel_count"] == min_pixel)
            ].iloc[0]
            supported = bool(row["threshold_supported"])
            face = ZONE_COLORS[zone_name] if supported else "#ECECEC"
            edge = ZONE_COLORS[zone_name] if supported else "#BDBDBD"
            text_color = "white" if supported else NEUTRAL_DARK
            rect = Rectangle(
                (j - 0.46, y_pos[zone_name] - 0.36),
                0.92,
                0.72,
                facecolor=face,
                edgecolor=edge,
                linewidth=0.85 if supported else 0.55,
                alpha=0.92 if supported else 1.0,
                zorder=2,
            )
            ax.add_patch(rect)
            delta_aic = row["delta_aic_linear_minus_piecewise"]
            delta_bic = row["delta_bic_linear_minus_piecewise"]
            if supported:
                label = f"T={row['threshold']:.2f}\ndAIC={delta_aic:.1f}\ndBIC={delta_bic:.1f}"
            else:
                label = f"ns\ndAIC={delta_aic:.1f}"
            ax.text(
                j,
                y_pos[zone_name],
                label,
                ha="center",
                va="center",
                fontsize=5.25,
                color=text_color,
                linespacing=1.05,
                zorder=4,
            )
            ax.text(
                j + 0.40,
                y_pos[zone_name] - 0.31,
                f"n={int(row['n_event_zones'])}",
                ha="right",
                va="bottom",
                fontsize=4.55,
                color=text_color if supported else NEUTRAL_MID,
                zorder=5,
            )

    ax.set_xlim(-0.55, len(min_pixels) - 0.45)
    ax.set_ylim(-0.55, 1.55)
    ax.set_xticks(range(len(min_pixels)))
    ax.set_xticklabels([f">={value}" for value in min_pixels])
    ax.set_yticks([0, 1])
    ax.set_yticklabels(["Semi-arid", "Humid"])
    ax.tick_params(axis="both", length=0)
    ax.set_xlabel("Minimum pixels per event-zone")
    ax.set_ylabel("AI zone")
    handles = [
        Patch(facecolor=HUMID_COLOR, edgecolor=HUMID_COLOR, label="Supported"),
        Patch(facecolor="#ECECEC", edgecolor="#BDBDBD", label="Not supported"),
    ]
    ax.legend(handles=handles, loc="upper right", bbox_to_anchor=(1.0, 1.12), handlelength=1.0, borderaxespad=0.20)
    ax.text(
        0.02,
        0.03,
        "support: dAIC>=2, dBIC>0, p<0.05",
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=4.85,
        color=NEUTRAL_MID,
    )
    panel_title(ax, "f", "Pixel-count sensitivity of LL threshold")


def export_source_tables(
    hist: pd.DataFrame,
    quant: pd.DataFrame,
    zero_bins: pd.DataFrame,
    has_ll_bins: pd.DataFrame,
    positive_bins_df: pd.DataFrame,
    fit_summary: pd.DataFrame,
    fit_curves: pd.DataFrame,
    fit_scans: pd.DataFrame,
    zone_sensitivity: pd.DataFrame,
    summary: pd.DataFrame,
) -> None:
    hist.to_csv(SOURCE_RT_HIST, index=False)
    quant.to_csv(SOURCE_RT_QUANTILES, index=False)
    pd.concat([zero_bins, has_ll_bins, positive_bins_df], ignore_index=True).to_csv(SOURCE_ZERO_BINS, index=False)
    pd.concat([fit_summary, fit_curves], ignore_index=True, sort=False).to_csv(SOURCE_THRESHOLD_FITS, index=False)
    fit_scans.to_csv(SOURCE_THRESHOLD_SCANS, index=False)
    zone_sensitivity.to_csv(SOURCE_ZONE_SENSITIVITY, index=False)
    zone_sensitivity.to_csv(SOURCE_ZONE_SENSITIVITY_COMPAT, index=False)
    summary.to_csv(SOURCE_SUMMARY, index=False)


def build_figure() -> tuple[plt.Figure, pd.DataFrame]:
    configure_style()
    pixel, rt_threshold, event, main_threshold, zone = load_inputs()
    rng = np.random.default_rng(RANDOM_STATE)

    hist = rt_histogram(pixel)
    quant = rt_quantiles(pixel, rt_threshold)
    zero_bins = binary_dose_bins(event, "Zero_LL")
    has_ll_bins = binary_dose_bins(event, "Has_LL")
    positive_bins_df = positive_ll_bins(event, rng)
    has_summary, has_curves, has_scans = fit_logistic_occurrence(event)
    pos_summary, pos_curves, pos_scans = fit_positive_ll(event)
    fit_summary = pd.concat([has_summary, pos_summary], ignore_index=True)
    fit_curves = pd.concat([has_curves, pos_curves], ignore_index=True)
    fit_scans = pd.concat([has_scans, pos_scans], ignore_index=True)
    zone_sensitivity = zone_minpixel_sensitivity(zone)
    summary = summary_table(pixel, event, zone_sensitivity, rt_threshold, main_threshold, fit_summary)

    fig = plt.figure(figsize=(mm_to_in(183), mm_to_in(164)), dpi=600)
    gs = fig.add_gridspec(
        3,
        2,
        left=0.075,
        right=0.985,
        bottom=0.072,
        top=0.942,
        wspace=0.285,
        hspace=0.50,
    )
    axes = [fig.add_subplot(gs[i, j]) for i in range(3) for j in range(2)]
    for ax in axes:
        style_axis(ax)

    draw_panel_a(axes[0], hist, pixel, rt_threshold)
    draw_panel_b(axes[1], quant, rt_threshold)
    draw_binary_bin_panel(axes[2], zero_bins, main_threshold, ZERO_COLOR, "Events with LL=0", "c", "Structural-zero frequency across dose")
    draw_panel_d(axes[3], has_ll_bins, fit_curves, fit_summary)
    draw_panel_e(axes[4], positive_bins_df, fit_curves, fit_summary)
    draw_panel_f(axes[5], zone_sensitivity)

    export_source_tables(
        hist,
        quant,
        zero_bins,
        has_ll_bins,
        positive_bins_df,
        fit_summary,
        fit_curves,
        fit_scans,
        zone_sensitivity,
        summary,
    )
    return fig, summary


def save_figure(fig: plt.Figure) -> None:
    fig.savefig(f"{OUT_BASE}.svg", bbox_inches="tight")
    fig.savefig(f"{OUT_BASE}.pdf", bbox_inches="tight")
    fig.savefig(f"{OUT_BASE}.png", dpi=600, bbox_inches="tight")
    fig.savefig(f"{OUT_BASE}.tiff", dpi=600, bbox_inches="tight")


def main() -> None:
    fig, summary = build_figure()
    save_figure(fig)
    plt.close(fig)

    row = summary.iloc[0]
    print(f"Saved {OUT_BASE}.svg/.pdf/.png/.tiff")
    print(f"n_pixels={int(row['n_state_pixels'])}; Rt<=1={row['rt_le_1_share']:.3f}")
    print(f"n_events={int(row['n_events'])}; LL_zero={row['ll_zero_share']:.3f}")
    print(f"Has_LL T={row['has_ll_threshold']:.3f}; DeltaAIC={row['has_ll_delta_aic']:.2f}")
    print(f"Positive LL T={row['positive_ll_threshold']:.3f}; DeltaAIC={row['positive_ll_delta_aic']:.2f}")


if __name__ == "__main__":
    main()
