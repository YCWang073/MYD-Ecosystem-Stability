"""
Figure S26: Event-dominant AI zoning versus Event_ID x AI_Zone partitioning.

Panel map:
  a. Dominant-zone event assignment and retained-sample support.
  b. Humid-zone LL dose response under two zoning definitions.
  c. Semi-arid LL dose response under two zoning definitions.
  d. Threshold-support summary across zoning definitions.
"""

from __future__ import annotations

from pathlib import Path
import warnings

import matplotlib as mpl

mpl.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter


warnings.filterwarnings("ignore", category=UserWarning)


ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "res" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

EVENT_GLOBAL_CSV = (
    ROOT
    / "res"
    / "selected_scheme_runs"
    / "B_lag18_rec0p0_stable3_ecom0p05_mindur6_event_level_global_quadrant_with_dose.csv"
)
EVENT_AI_ZONE_CSV = ROOT / "res" / "threshold_detection_diagnostics" / "check4_event_ai_zone.csv"
EVENT_ZONE_CSV = ROOT / "res" / "threshold_detection_diagnostics" / "B_event_zone_level_with_dose.csv"
DOMINANT_RESULTS_CSV = ROOT / "res" / "threshold_detection_diagnostics" / "check4_AI_zone_threshold_results.csv"
EVENT_ZONE_RESULTS_CSV = ROOT / "res" / "threshold_detection_diagnostics" / "check4_event_zone_AI_threshold_results.csv"

OUT_BASE = OUT_DIR / "FigureS26_dominant_vs_eventzone_AI_partition_Nature"
SOURCE_EVENTS = OUT_DIR / "FigureS26_partition_LL_event_values.csv"
SOURCE_BINS = OUT_DIR / "FigureS26_partition_LL_binned_means.csv"
SOURCE_FITS = OUT_DIR / "FigureS26_partition_LL_fits.csv"
SOURCE_RESULTS = OUT_DIR / "FigureS26_partition_model_results.csv"
SOURCE_ASSIGNMENT = OUT_DIR / "FigureS26_dominant_assignment_summary.csv"

MIN_PIXEL_COUNT = 5
DOMINANT_SHARE_MIN = 0.60
N_BINS = 10
N_BOOT = 500
RANDOM_STATE = 2929
EPS = 1.0e-4

ZONES = ["humid_mask", "semi_arid_mask"]
ZONE_LABELS = {"humid_mask": "Humid", "semi_arid_mask": "Semi-arid"}
METHODS = ["event_zone", "dominant_event"]
METHOD_LABELS = {
    "event_zone": "Event x AI zone",
    "dominant_event": "Event-dominant zone",
}
METHOD_STYLES = {
    "event_zone": {"color": "#3F7E98", "dark": "#174F66", "marker": "o", "linestyle": "-"},
    "dominant_event": {"color": "#B7763A", "dark": "#7C4A21", "marker": "s", "linestyle": "--"},
}

HUMID_COLOR = "#3F7E98"
SEMI_COLOR = "#B7763A"
DROP_COLOR = "#CFCFCF"
NEUTRAL_DARK = "#272727"
NEUTRAL_MID = "#757575"
PANEL_BG = "#FAFAFA"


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
            "xtick.labelsize": 5.65,
            "ytick.labelsize": 5.65,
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


def require_columns(df: pd.DataFrame, cols: list[str], table_name: str) -> None:
    missing = [col for col in cols if col not in df.columns]
    if missing:
        raise ValueError(f"{table_name} missing required columns: {missing}")


def percent_formatter(value: float, _pos: int) -> str:
    return f"{value * 100:.0f}%"


def p_formatter(value: float) -> str:
    if not np.isfinite(value):
        return "NA"
    if value < 0.001:
        return "p<0.001"
    return f"p={value:.3f}"


def safe_logit(values: np.ndarray, eps: float = EPS) -> np.ndarray:
    clipped = np.clip(np.asarray(values, dtype=float), eps, 1.0 - eps)
    return np.log(clipped / (1.0 - clipped))


def expit(values: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.asarray(values, dtype=float)))


def weighted_lstsq(x_design: np.ndarray, y: np.ndarray, weights: np.ndarray) -> np.ndarray:
    weights = np.where(np.isfinite(weights) & (weights > 0), weights, 1.0)
    w_sqrt = np.sqrt(weights)
    beta, *_ = np.linalg.lstsq(x_design * w_sqrt[:, None], y * w_sqrt, rcond=None)
    return beta


def linear_fit(x: np.ndarray, y_raw: np.ndarray, weights: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    y = safe_logit(y_raw)
    x_design = np.column_stack([np.ones_like(x), x])
    beta = weighted_lstsq(x_design, y, weights)
    x_grid = np.linspace(float(np.nanmin(x)), float(np.nanmax(x)), 360)
    y_grid = expit(np.column_stack([np.ones_like(x_grid), x_grid]) @ beta)
    return beta, x_grid, y_grid


def piecewise_fit_fixed_threshold(
    x: np.ndarray,
    y_raw: np.ndarray,
    weights: np.ndarray,
    threshold: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    y = safe_logit(y_raw)
    x_design = np.column_stack([np.ones_like(x), x, np.maximum(0.0, x - threshold)])
    beta = weighted_lstsq(x_design, y, weights)
    x_grid = np.linspace(float(np.nanmin(x)), float(np.nanmax(x)), 360)
    grid_design = np.column_stack([np.ones_like(x_grid), x_grid, np.maximum(0.0, x_grid - threshold)])
    y_grid = expit(grid_design @ beta)
    return beta, x_grid, y_grid


def weighted_mean(values: pd.Series, weights: pd.Series) -> float:
    v = values.to_numpy(dtype=float)
    w = weights.to_numpy(dtype=float)
    valid = np.isfinite(v) & np.isfinite(w) & (w > 0)
    if valid.sum() == 0:
        return np.nan
    return float(np.average(v[valid], weights=w[valid]))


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


def binned_weighted_means(df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    work = df[["Dose_Total", "LL_Ratio_w", "AreaWeight_Sum"]].replace([np.inf, -np.inf], np.nan).dropna().copy()
    work = work.sort_values("Dose_Total")
    work["Bin"] = pd.qcut(work["Dose_Total"], q=N_BINS, duplicates="drop")

    rows = []
    for bin_id, (_, group) in enumerate(work.groupby("Bin", observed=True), start=1):
        lo, hi = bootstrap_weighted_mean(
            group["LL_Ratio_w"].to_numpy(dtype=float),
            group["AreaWeight_Sum"].to_numpy(dtype=float),
            rng,
        )
        rows.append(
            {
                "bin_id": bin_id,
                "Dose_Total": weighted_mean(group["Dose_Total"], group["AreaWeight_Sum"]),
                "LL_Ratio_w": weighted_mean(group["LL_Ratio_w"], group["AreaWeight_Sum"]),
                "LL_Ratio_w_ci_low": lo,
                "LL_Ratio_w_ci_high": hi,
                "n": int(len(group)),
                "weight_sum": float(group["AreaWeight_Sum"].sum()),
                "dose_min": float(group["Dose_Total"].min()),
                "dose_max": float(group["Dose_Total"].max()),
            }
        )
    return pd.DataFrame(rows)


def panel_title(ax: plt.Axes, label: str, title: str, y: float = 1.020) -> None:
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
        fontsize=7.0,
        fontweight="bold",
        color="black",
    )


def load_inputs() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    event_global = pd.read_csv(EVENT_GLOBAL_CSV).replace([np.inf, -np.inf], np.nan)
    event_ai = pd.read_csv(EVENT_AI_ZONE_CSV).replace([np.inf, -np.inf], np.nan)
    event_zone = pd.read_csv(EVENT_ZONE_CSV).replace([np.inf, -np.inf], np.nan)
    dominant_results = pd.read_csv(DOMINANT_RESULTS_CSV).replace([np.inf, -np.inf], np.nan)
    event_zone_results = pd.read_csv(EVENT_ZONE_RESULTS_CSV).replace([np.inf, -np.inf], np.nan)

    require_columns(
        event_global,
        ["Event_ID", "Pixel_Count", "AreaWeight_Sum", "I_sum_abs", "LL_Ratio_w"],
        "Global event table",
    )
    require_columns(
        event_ai,
        ["Event_ID", "Dominant_AI_Zone", "Dominant_AI_Zone_Share", "SemiArid_Share", "Humid_Share"],
        "Event AI-zone table",
    )
    require_columns(
        event_zone,
        ["Event_ID", "AI_Zone", "Pixel_Count", "AreaWeight_Sum", "Dose_Total", "LL_Ratio_w"],
        "Event-zone table",
    )

    if "Dose_Total" not in event_global.columns:
        event_global["Dose_Total"] = np.log1p(pd.to_numeric(event_global["I_sum_abs"], errors="coerce"))

    for df, numeric_cols in [
        (
            event_global,
            ["Event_ID", "Pixel_Count", "AreaWeight_Sum", "I_sum_abs", "Dose_Total", "LL_Ratio_w"],
        ),
        (
            event_ai,
            ["Event_ID", "Dominant_AI_Zone_Share", "SemiArid_Share", "Humid_Share", "Outside_Masks_Share"],
        ),
        (
            event_zone,
            ["Event_ID", "Pixel_Count", "AreaWeight_Sum", "Dose_Total", "LL_Ratio_w"],
        ),
    ]:
        for col in numeric_cols:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")

    dominant = event_global.merge(event_ai, on="Event_ID", how="left")
    dominant = dominant[
        (dominant["Pixel_Count"] >= MIN_PIXEL_COUNT)
        & (dominant["Dominant_AI_Zone_Share"] >= DOMINANT_SHARE_MIN)
        & dominant["Dominant_AI_Zone"].isin(ZONES)
        & dominant["Dose_Total"].notna()
        & dominant["LL_Ratio_w"].notna()
        & dominant["AreaWeight_Sum"].notna()
    ].copy()
    dominant["method"] = "dominant_event"
    dominant["AI_Zone"] = dominant["Dominant_AI_Zone"]

    event_zone = event_zone[
        event_zone["AI_Zone"].isin(ZONES)
        & event_zone["Dose_Total"].notna()
        & event_zone["LL_Ratio_w"].notna()
        & event_zone["AreaWeight_Sum"].notna()
    ].copy()
    event_zone["method"] = "event_zone"

    event_values = pd.concat(
        [
            event_zone[
                ["method", "Event_ID", "AI_Zone", "Pixel_Count", "AreaWeight_Sum", "Dose_Total", "LL_Ratio_w"]
            ],
            dominant[
                ["method", "Event_ID", "AI_Zone", "Pixel_Count", "AreaWeight_Sum", "Dose_Total", "LL_Ratio_w"]
            ],
        ],
        ignore_index=True,
    )
    event_values["LL_Ratio_w"] = event_values["LL_Ratio_w"].clip(0, 1)

    for df in [dominant_results, event_zone_results]:
        for col in [
            "n",
            "threshold",
            "delta_aic_linear_minus_piecewise",
            "delta_bic_linear_minus_piecewise",
            "linear_slope",
            "linear_p_slope",
            "slope_before",
            "slope_after",
            "slope_change",
            "p_slope_change",
        ]:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors="coerce")
    dominant_results["method"] = "dominant_event"
    event_zone_results["method"] = "event_zone"
    results = pd.concat([event_zone_results, dominant_results], ignore_index=True)
    results = results[results["group"].isin(ZONES)].copy()
    return event_values, results, event_ai, event_global, event_zone


def result_for(results: pd.DataFrame, method: str, zone: str) -> pd.Series:
    match = results[(results["method"] == method) & (results["group"] == zone)]
    if match.empty:
        raise ValueError(f"Missing result for method={method}, zone={zone}")
    return match.iloc[0]


def draw_assignment_panel(ax: plt.Axes, event_ai: pd.DataFrame, event_global: pd.DataFrame) -> pd.DataFrame:
    work = event_global[["Event_ID", "Pixel_Count"]].merge(event_ai, on="Event_ID", how="left")
    work = work[work["Pixel_Count"] >= MIN_PIXEL_COUNT].copy()
    retained = work[
        work["Dominant_AI_Zone"].isin(ZONES)
        & (work["Dominant_AI_Zone_Share"] >= DOMINANT_SHARE_MIN)
    ].copy()
    dropped = work.drop(retained.index)

    rows = []
    for zone in ZONES:
        group = work[work["Dominant_AI_Zone"] == zone]
        keep = retained[retained["Dominant_AI_Zone"] == zone]
        rows.append(
            {
                "category": ZONE_LABELS[zone],
                "all_events": int(len(group)),
                "retained_events": int(len(keep)),
                "dropped_events": int(len(group) - len(keep)),
                "median_dominant_share": float(group["Dominant_AI_Zone_Share"].median()) if len(group) else np.nan,
            }
        )
    rows.append(
        {
            "category": "Mixed/outside",
            "all_events": int(len(dropped)),
            "retained_events": 0,
            "dropped_events": int(len(dropped)),
            "median_dominant_share": float(dropped["Dominant_AI_Zone_Share"].median()) if len(dropped) else np.nan,
        }
    )
    summary = pd.DataFrame(rows)

    ax.set_facecolor(PANEL_BG)
    y = np.arange(len(summary))
    keep_width = summary["retained_events"].to_numpy()
    drop_width = summary["dropped_events"].to_numpy()
    colors = [HUMID_COLOR, SEMI_COLOR, DROP_COLOR]
    ax.barh(y, keep_width, color=colors, alpha=0.86, edgecolor="white", linewidth=0.55, zorder=3)
    ax.barh(y, drop_width, left=keep_width, color="#E7E7E7", edgecolor="white", linewidth=0.55, zorder=3)
    for yi, row in enumerate(summary.itertuples(index=False)):
        ax.text(
            row.all_events + 4,
            yi,
            f"{row.retained_events}/{row.all_events}" if row.retained_events > 0 else f"{row.all_events} dropped",
            va="center",
            ha="left",
            fontsize=5.55,
            color=NEUTRAL_DARK,
        )
        if np.isfinite(row.median_dominant_share) and row.retained_events > 0:
            ax.text(
                2,
                yi,
                f"median share={row.median_dominant_share:.2f}",
                va="center",
                ha="left",
                fontsize=5.1,
                color="white" if row.category != "Mixed/outside" else NEUTRAL_MID,
            )

    ax.axvline(len(work), color=NEUTRAL_MID, lw=0.65, ls=":", zorder=2)
    ax.set_yticks(y)
    ax.set_yticklabels(summary["category"])
    ax.invert_yaxis()
    ax.set_xlim(0, max(430, float(summary["all_events"].max()) * 1.15))
    ax.set_xlabel("Number of main-scheme events")
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color="white", lw=0.8, zorder=0)
    ax.text(
        0.965,
        0.090,
        f"dominant share cutoff={DOMINANT_SHARE_MIN:.1f}\nretained={len(retained)}/{len(work)} events",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=5.35,
        color=NEUTRAL_DARK,
        bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="none", alpha=0.95),
    )
    panel_title(ax, "a", "Event-dominant AI-zone support")
    return summary


def draw_response_panel(
    ax: plt.Axes,
    zone: str,
    event_values: pd.DataFrame,
    results: pd.DataFrame,
    rng: np.random.Generator,
    label: str,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    ax.set_facecolor(PANEL_BG)
    all_bins = []
    all_fits = []
    for method in METHODS:
        data = event_values[(event_values["method"] == method) & (event_values["AI_Zone"] == zone)].copy()
        result = result_for(results, method, zone)
        style = METHOD_STYLES[method]
        x = data["Dose_Total"].to_numpy(dtype=float)
        y = data["LL_Ratio_w"].to_numpy(dtype=float)
        weights = data["AreaWeight_Sum"].to_numpy(dtype=float)

        bins = binned_weighted_means(data, rng)
        bins["method"] = method
        bins["AI_Zone"] = zone
        all_bins.append(bins)

        if float(result["delta_aic_linear_minus_piecewise"]) >= 2 and float(result["delta_bic_linear_minus_piecewise"]) > 0:
            beta, x_grid, y_grid = piecewise_fit_fixed_threshold(x, y, weights, float(result["threshold"]))
            ax.axvline(float(result["threshold"]), color=style["dark"], lw=0.75, ls=style["linestyle"], alpha=0.82, zorder=2)
            model_label = "piecewise"
        else:
            beta, x_grid, y_grid = linear_fit(x, y, weights)
            model_label = "linear"

        ax.plot(
            x_grid,
            y_grid,
            color=style["dark"],
            lw=1.45,
            ls=style["linestyle"],
            zorder=4,
            label=METHOD_LABELS[method],
        )
        ax.errorbar(
            bins["Dose_Total"],
            bins["LL_Ratio_w"],
            yerr=[
                np.maximum(0, bins["LL_Ratio_w"] - bins["LL_Ratio_w_ci_low"]),
                np.maximum(0, bins["LL_Ratio_w_ci_high"] - bins["LL_Ratio_w"]),
            ],
            fmt=style["marker"],
            ms=3.3,
            mfc="white",
            mec=style["dark"],
            mew=0.7,
            ecolor=style["dark"],
            elinewidth=0.55,
            capsize=1.6,
            alpha=0.95,
            zorder=5,
        )
        fit = pd.DataFrame(
            {
                "method": method,
                "AI_Zone": zone,
                "fit_model": model_label,
                "Dose_Total": x_grid,
                "LL_Ratio_w_fit": y_grid,
                "threshold": float(result["threshold"]) if model_label == "piecewise" else np.nan,
            }
        )
        for i, value in enumerate(beta):
            fit[f"beta_{i}"] = value
        all_fits.append(fit)

    ax.set_xlim(2.45, 14.25)
    ax.set_ylim(-0.035, 1.035)
    ax.yaxis.set_major_formatter(FuncFormatter(percent_formatter))
    ax.grid(color="white", lw=0.85)
    ax.set_xlabel(r"MYD total dose, $\log(1+\Sigma |SPEI_{12}|)$")
    ax.set_ylabel("LL ratio")
    panel_title(ax, label, f"{ZONE_LABELS[zone]} LL response by zoning definition")
    return pd.concat(all_bins, ignore_index=True), pd.concat(all_fits, ignore_index=True)


def draw_model_summary_panel(ax: plt.Axes, results: pd.DataFrame) -> pd.DataFrame:
    plot_rows = []
    for zone in ZONES:
        for method in METHODS:
            row = result_for(results, method, zone).copy()
            supported = (
                float(row["delta_aic_linear_minus_piecewise"]) >= 2
                and float(row["delta_bic_linear_minus_piecewise"]) > 0
                and float(row["p_slope_change"]) < 0.05
            )
            plot_rows.append(
                {
                    "AI_Zone": zone,
                    "zone_label": ZONE_LABELS[zone],
                    "method": method,
                    "method_label": METHOD_LABELS[method],
                    "n": int(row["n"]),
                    "threshold": float(row["threshold"]),
                    "delta_aic": float(row["delta_aic_linear_minus_piecewise"]),
                    "delta_bic": float(row["delta_bic_linear_minus_piecewise"]),
                    "p_slope_change": float(row["p_slope_change"]),
                    "linear_slope": float(row["linear_slope"]),
                    "linear_p_slope": float(row["linear_p_slope"]),
                    "supported": bool(supported),
                }
            )
    plot_df = pd.DataFrame(plot_rows)

    ax.set_facecolor(PANEL_BG)
    y_labels = [
        "Humid\nEvent x zone",
        "Humid\nDominant",
        "Semi-arid\nEvent x zone",
        "Semi-arid\nDominant",
    ]
    y = np.arange(len(plot_df))[::-1]
    colors = [
        METHOD_STYLES[row.method]["dark"] if row.supported else "#BDBDBD"
        for row in plot_df.itertuples(index=False)
    ]
    ax.barh(
        y,
        plot_df["delta_aic"],
        color=colors,
        edgecolor="white",
        linewidth=0.55,
        height=0.58,
        alpha=0.90,
        zorder=3,
    )
    ax.axvline(0, color=NEUTRAL_DARK, lw=0.55, zorder=1)
    ax.axvline(2, color=NEUTRAL_MID, lw=0.7, ls="--", zorder=1)
    for yi, row in zip(y, plot_df.itertuples(index=False)):
        label = f"T={row.threshold:.2f}\n{p_formatter(row.p_slope_change)}" if row.supported else f"linear\nn={row.n}"
        ax.text(
            row.delta_aic + 1.0 if row.delta_aic >= 0 else 1.0,
            yi,
            label,
            va="center",
            ha="left",
            fontsize=5.15,
            color=NEUTRAL_DARK,
            linespacing=1.05,
        )
    ax.set_yticks(y)
    ax.set_yticklabels(y_labels)
    ax.set_xlim(-4.5, max(38.0, float(plot_df["delta_aic"].max()) + 12.0))
    ax.set_xlabel("Delta AIC (linear - piecewise)")
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color="white", lw=0.85, zorder=0)
    panel_title(ax, "d", "Threshold support is robust to zoning definition")
    return plot_df


def add_shared_legend(fig: plt.Figure) -> None:
    handles = [
        Line2D([0], [0], color=METHOD_STYLES["event_zone"]["dark"], lw=1.5, ls="-", label="Event x AI zone"),
        Line2D([0], [0], color=METHOD_STYLES["dominant_event"]["dark"], lw=1.5, ls="--", label="Event-dominant zone"),
        Patch(facecolor=HUMID_COLOR, edgecolor="none", alpha=0.85, label="Dominant humid"),
        Patch(facecolor=SEMI_COLOR, edgecolor="none", alpha=0.85, label="Dominant semi-arid"),
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.54, 0.985),
        ncol=4,
        handlelength=1.35,
        columnspacing=1.05,
        handletextpad=0.35,
        fontsize=5.55,
        frameon=False,
    )


def export_source_data(
    event_values: pd.DataFrame,
    bins: pd.DataFrame,
    fits: pd.DataFrame,
    model_summary: pd.DataFrame,
    assignment: pd.DataFrame,
) -> None:
    event_values.to_csv(SOURCE_EVENTS, index=False)
    bins.to_csv(SOURCE_BINS, index=False)
    fits.to_csv(SOURCE_FITS, index=False)
    model_summary.to_csv(SOURCE_RESULTS, index=False)
    assignment.to_csv(SOURCE_ASSIGNMENT, index=False)


def build_figure() -> tuple[plt.Figure, pd.DataFrame]:
    configure_style()
    event_values, results, event_ai, event_global, _event_zone = load_inputs()
    rng = np.random.default_rng(RANDOM_STATE)

    fig = plt.figure(figsize=(mm_to_in(183), mm_to_in(142)), dpi=600)
    gs = fig.add_gridspec(
        nrows=2,
        ncols=2,
        left=0.073,
        right=0.985,
        bottom=0.085,
        top=0.890,
        hspace=0.335,
        wspace=0.235,
    )
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 0])
    ax_d = fig.add_subplot(gs[1, 1])

    assignment = draw_assignment_panel(ax_a, event_ai, event_global)
    bins_b, fits_b = draw_response_panel(ax_b, "humid_mask", event_values, results, rng, "b")
    bins_c, fits_c = draw_response_panel(ax_c, "semi_arid_mask", event_values, results, rng, "c")
    model_summary = draw_model_summary_panel(ax_d, results)
    add_shared_legend(fig)

    export_source_data(
        event_values,
        pd.concat([bins_b, bins_c], ignore_index=True),
        pd.concat([fits_b, fits_c], ignore_index=True),
        model_summary,
        assignment,
    )
    return fig, model_summary


def save_figure(fig: plt.Figure) -> None:
    fig.savefig(f"{OUT_BASE}.svg", dpi=600)
    fig.savefig(f"{OUT_BASE}.pdf", dpi=600)
    fig.savefig(f"{OUT_BASE}.png", dpi=300)
    fig.savefig(f"{OUT_BASE}.tiff", dpi=600)


def main() -> None:
    fig, model_summary = build_figure()
    save_figure(fig)
    plt.close(fig)

    humid_supported = model_summary[model_summary["AI_Zone"] == "humid_mask"]["supported"].sum()
    semi_supported = model_summary[model_summary["AI_Zone"] == "semi_arid_mask"]["supported"].sum()
    print(f"Saved {OUT_BASE}.svg/.pdf/.png/.tiff")
    print(f"humid supported methods={humid_supported}/2; semi-arid supported methods={semi_supported}/2")
    print(f"Saved {SOURCE_EVENTS}")
    print(f"Saved {SOURCE_BINS}")
    print(f"Saved {SOURCE_FITS}")
    print(f"Saved {SOURCE_RESULTS}")
    print(f"Saved {SOURCE_ASSIGNMENT}")


if __name__ == "__main__":
    main()
