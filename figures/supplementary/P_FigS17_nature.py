"""
Figure S17: GAM and LOWESS smooths for Dose_Total versus LL_Ratio_w.

Panel map:
  a. Event-level relationship with LOWESS and spline-GAM smooth curves.
  b. Threshold-window zoom of the two smooth curves.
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
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter
from patsy import build_design_matrices, dmatrix
from scipy.interpolate import PchipInterpolator
from statsmodels.nonparametric.smoothers_lowess import lowess


warnings.filterwarnings("ignore", category=UserWarning)


ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "res" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

EVENT_DOSE_CSV = (
    ROOT
    / "res"
    / "selected_scheme_runs"
    / "B_lag18_rec0p0_stable3_ecom0p05_mindur6_event_level_global_quadrant_with_dose.csv"
)
MAIN_RESULT_CSV = ROOT / "res" / "threshold_detection" / "B_main_threshold_result.csv"
BOOT_SUMMARY_CSV = ROOT / "res" / "threshold_detection" / "B_main_threshold_bootstrap_summary.csv"

OUT_BASE = OUT_DIR / "FigureS17_gam_lowess_smooth_Nature"
SOURCE_EVENTS = OUT_DIR / "FigureS17_gam_lowess_event_values.csv"
SOURCE_BINNED = OUT_DIR / "FigureS17_gam_lowess_binned_means.csv"
SOURCE_SMOOTH = OUT_DIR / "FigureS17_gam_lowess_smooth_curves.csv"
SOURCE_SUMMARY = OUT_DIR / "FigureS17_gam_lowess_summary.csv"

MIN_PIXEL_COUNT = 5
EPS = 1.0e-4
LOWESS_FRAC = 0.55
SPLINE_DF = 4

GAM_COLOR = "#4F78A8"
LOWESS_COLOR = "#2F806F"
THRESHOLD_COLOR = "#7F2F2F"
POINT_COLOR = "#8C8C8C"
BIN_COLOR = "#252525"
NEUTRAL_DARK = "#282828"
NEUTRAL_MID = "#707070"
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
            "xtick.labelsize": 5.6,
            "ytick.labelsize": 5.6,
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
        0.048,
        y,
        transform=ax.transAxes,
        s=title,
        ha="left",
        va="bottom",
        fontsize=7.0,
        fontweight="bold",
        color="black",
    )


def percent_formatter(value: float, _pos: int) -> str:
    return f"{value * 100:.0f}%"


def safe_logit(values: np.ndarray, eps: float = EPS) -> np.ndarray:
    clipped = np.clip(np.asarray(values, dtype=float), eps, 1.0 - eps)
    return np.log(clipped / (1.0 - clipped))


def expit(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    return 1.0 / (1.0 + np.exp(-values))


def load_inputs() -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    event = pd.read_csv(EVENT_DOSE_CSV).replace([np.inf, -np.inf], np.nan)
    if "Dose_Total" not in event.columns:
        event["Dose_Total"] = np.log1p(pd.to_numeric(event["I_sum_abs"], errors="coerce"))
    required = ["Event_ID", "Dose_Total", "LL_Ratio_w", "AreaWeight_Sum", "Pixel_Count"]
    missing = [col for col in required if col not in event.columns]
    if missing:
        raise ValueError(f"Event-dose table missing required columns: {missing}")
    for col in required:
        event[col] = pd.to_numeric(event[col], errors="coerce")
    event["LL_Ratio_w"] = event["LL_Ratio_w"].clip(0, 1)
    event = event[
        (event["Pixel_Count"] >= MIN_PIXEL_COUNT)
        & event["Dose_Total"].notna()
        & event["LL_Ratio_w"].notna()
        & event["AreaWeight_Sum"].notna()
        & (event["AreaWeight_Sum"] > 0)
    ].copy()
    main_result = pd.read_csv(MAIN_RESULT_CSV).iloc[0]
    boot_summary = pd.read_csv(BOOT_SUMMARY_CSV).iloc[0]
    return event, main_result, boot_summary


def weighted_mean(values: pd.Series, weights: pd.Series) -> float:
    valid = np.isfinite(values.to_numpy(dtype=float)) & np.isfinite(weights.to_numpy(dtype=float))
    if valid.sum() == 0:
        return np.nan
    v = values.to_numpy(dtype=float)[valid]
    w = weights.to_numpy(dtype=float)[valid]
    if np.nansum(w) <= 0:
        return float(np.nanmean(v))
    return float(np.average(v, weights=w))


def binned_weighted_means(event: pd.DataFrame, n_bins: int = 20) -> pd.DataFrame:
    work = event[["Dose_Total", "LL_Ratio_w", "AreaWeight_Sum"]].dropna().sort_values("Dose_Total").copy()
    work["Bin"] = pd.qcut(work["Dose_Total"], q=n_bins, duplicates="drop")
    return (
        work.groupby("Bin", observed=True)
        .apply(
            lambda g: pd.Series(
                {
                    "Dose_Total": weighted_mean(g["Dose_Total"], g["AreaWeight_Sum"]),
                    "LL_Ratio_w": weighted_mean(g["LL_Ratio_w"], g["AreaWeight_Sum"]),
                    "n_events": int(len(g)),
                    "weight_sum": float(g["AreaWeight_Sum"].sum()),
                    "dose_min": float(g["Dose_Total"].min()),
                    "dose_max": float(g["Dose_Total"].max()),
                }
            ),
            include_groups=False,
        )
        .reset_index(drop=True)
    )


def fit_lowess(binned: pd.DataFrame, x_grid: np.ndarray) -> tuple[np.ndarray, pd.DataFrame]:
    x = binned["Dose_Total"].to_numpy(dtype=float)
    y = binned["LL_Ratio_w"].to_numpy(dtype=float)
    order = np.argsort(x)
    smooth = lowess(y[order], x[order], frac=LOWESS_FRAC, it=0, return_sorted=True)
    smooth_x = smooth[:, 0]
    smooth_y = np.clip(smooth[:, 1], 0.0, 1.0)
    interpolator = PchipInterpolator(smooth_x, smooth_y, extrapolate=False)
    y_grid = interpolator(x_grid)
    y_grid = np.where(x_grid < smooth_x[0], smooth_y[0], y_grid)
    y_grid = np.where(x_grid > smooth_x[-1], smooth_y[-1], y_grid)
    y_grid = np.clip(y_grid, 0.0, 1.0)
    detail = pd.DataFrame({"Dose_Total": smooth_x, "LOWESS": smooth_y})
    return y_grid, detail


def fit_spline_gam(event: pd.DataFrame, x_grid: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, sm.regression.linear_model.RegressionResultsWrapper]:
    x = event["Dose_Total"].to_numpy(dtype=float)
    y = event["LL_Ratio_w"].to_numpy(dtype=float)
    weights = event["AreaWeight_Sum"].to_numpy(dtype=float)
    weights = weights / np.nanmedian(weights)
    x_min = float(np.nanmin(x))
    x_max = float(np.nanmax(x))
    formula = (
        "bs(x, df={df}, degree=3, include_intercept=False, "
        "lower_bound={x_min:.12f}, upper_bound={x_max:.12f})"
    ).format(df=SPLINE_DF, x_min=x_min, x_max=x_max)
    design = dmatrix(formula, {"x": x}, return_type="dataframe")
    result = sm.WLS(y, design, weights=weights).fit(cov_type="HC3")

    grid_design = build_design_matrices([design.design_info], {"x": x_grid})[0]
    prediction = result.get_prediction(np.asarray(grid_design)).summary_frame(alpha=0.05)
    mean = np.clip(prediction["mean"].to_numpy(dtype=float), 0.0, 1.0)
    lower = np.clip(prediction["mean_ci_lower"].to_numpy(dtype=float), 0.0, 1.0)
    upper = np.clip(prediction["mean_ci_upper"].to_numpy(dtype=float), 0.0, 1.0)
    return mean, lower, upper, result


def smooth_curves(event: pd.DataFrame, binned: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    x_grid = np.linspace(float(event["Dose_Total"].min()), float(event["Dose_Total"].max()), 360)
    lowess_y, lowess_detail = fit_lowess(binned, x_grid)
    gam_y, gam_low, gam_high, gam_result = fit_spline_gam(event, x_grid)
    curves = pd.DataFrame(
        {
            "Dose_Total": x_grid,
            "LOWESS": lowess_y,
            "Spline_GAM": gam_y,
            "Spline_GAM_ci_low": gam_low,
            "Spline_GAM_ci_high": gam_high,
            "LOWESS_slope": np.gradient(lowess_y, x_grid),
            "Spline_GAM_slope": np.gradient(gam_y, x_grid),
        }
    )
    coef = pd.DataFrame(
        {
            "term": gam_result.params.index,
            "coef_logit_scale": gam_result.params.to_numpy(dtype=float),
            "se_HC3": gam_result.bse.to_numpy(dtype=float),
            "t_value": gam_result.tvalues.to_numpy(dtype=float),
            "p_value": gam_result.pvalues.to_numpy(dtype=float),
        }
    )
    return curves, lowess_detail, coef


def summarize(event: pd.DataFrame, curves: pd.DataFrame, main_result: pd.Series, boot_summary: pd.Series) -> pd.DataFrame:
    threshold = float(main_result["threshold"])
    ci_low = float(boot_summary["threshold_q025"])
    ci_high = float(boot_summary["threshold_q975"])
    pre = curves["Dose_Total"] < threshold
    post = curves["Dose_Total"] >= threshold
    near_threshold = np.abs(curves["Dose_Total"] - threshold).idxmin()
    rows = [
        {
            "sample_filter": f"Pixel_Count >= {MIN_PIXEL_COUNT}; Dose_Total, LL_Ratio_w, AreaWeight_Sum finite",
            "n_events": int(len(event)),
            "threshold": threshold,
            "threshold_q025": ci_low,
            "threshold_q975": ci_high,
            "LOWESS_frac": LOWESS_FRAC,
            "Spline_GAM_df": SPLINE_DF,
            "LOWESS_mean_slope_before_threshold": float(curves.loc[pre, "LOWESS_slope"].mean()),
            "LOWESS_mean_slope_after_threshold": float(curves.loc[post, "LOWESS_slope"].mean()),
            "Spline_GAM_mean_slope_before_threshold": float(curves.loc[pre, "Spline_GAM_slope"].mean()),
            "Spline_GAM_mean_slope_after_threshold": float(curves.loc[post, "Spline_GAM_slope"].mean()),
            "LOWESS_value_at_threshold": float(curves.loc[near_threshold, "LOWESS"]),
            "Spline_GAM_value_at_threshold": float(curves.loc[near_threshold, "Spline_GAM"]),
            "method_note": "LOWESS is fitted to area-weighted dose bins; spline-GAM is area-weighted WLS on LL_Ratio_w.",
        }
    ]
    return pd.DataFrame(rows)


def write_source_tables(event: pd.DataFrame, binned: pd.DataFrame, curves: pd.DataFrame, lowess_detail: pd.DataFrame, gam_coef: pd.DataFrame, summary: pd.DataFrame) -> None:
    values = event[["Event_ID", "Dose_Total", "LL_Ratio_w", "AreaWeight_Sum", "Pixel_Count"]].copy()
    values.to_csv(SOURCE_EVENTS, index=False)
    binned.to_csv(SOURCE_BINNED, index=False)
    detail = lowess_detail.rename(columns={col: f"LOWESS_detail_{col}" for col in lowess_detail.columns})
    smooth = pd.concat([curves.reset_index(drop=True), detail.reset_index(drop=True)], axis=1)
    smooth.to_csv(SOURCE_SMOOTH, index=False)
    summary.to_csv(SOURCE_SUMMARY, index=False)
    gam_coef.to_csv(OUT_DIR / "FigureS17_gam_lowess_spline_gam_coefficients.csv", index=False)


def style_axis(ax: plt.Axes) -> None:
    ax.set_facecolor(PANEL_BG)
    ax.grid(axis="y", color="white", linewidth=0.8)
    ax.grid(axis="x", color="white", linewidth=0.45, alpha=0.8)
    ax.tick_params(length=2.5, width=0.45, color="#444444")


def draw_threshold(ax: plt.Axes, threshold: float, ci_low: float, ci_high: float) -> None:
    ax.axvspan(ci_low, ci_high, color=THRESHOLD_COLOR, alpha=0.09, lw=0, zorder=0)
    ax.axvline(threshold, color=THRESHOLD_COLOR, lw=0.9, ls="--", zorder=6)


def draw_panel_a(ax: plt.Axes, event: pd.DataFrame, binned: pd.DataFrame, curves: pd.DataFrame, summary: pd.DataFrame) -> None:
    threshold = float(summary.loc[0, "threshold"])
    ci_low = float(summary.loc[0, "threshold_q025"])
    ci_high = float(summary.loc[0, "threshold_q975"])
    draw_threshold(ax, threshold, ci_low, ci_high)

    weights = event["AreaWeight_Sum"].to_numpy(dtype=float)
    size = 5.0 + 38.0 * np.sqrt(weights / np.nanmax(weights))
    ax.scatter(
        event["Dose_Total"],
        event["LL_Ratio_w"],
        s=size,
        color=POINT_COLOR,
        alpha=0.18,
        linewidth=0,
        rasterized=True,
        zorder=1,
    )
    ax.scatter(
        binned["Dose_Total"],
        binned["LL_Ratio_w"],
        s=26,
        color="white",
        edgecolor=BIN_COLOR,
        linewidth=0.75,
        zorder=5,
    )
    ax.fill_between(
        curves["Dose_Total"],
        curves["Spline_GAM_ci_low"],
        curves["Spline_GAM_ci_high"],
        color=GAM_COLOR,
        alpha=0.13,
        lw=0,
        zorder=2,
    )
    ax.plot(curves["Dose_Total"], curves["Spline_GAM"], color=GAM_COLOR, lw=1.7, zorder=4)
    ax.plot(curves["Dose_Total"], curves["LOWESS"], color=LOWESS_COLOR, lw=1.55, zorder=4)
    ax.text(
        threshold,
        0.94,
        f"T={threshold:.2f}",
        ha="center",
        va="top",
        fontsize=5.5,
        color=THRESHOLD_COLOR,
        bbox=dict(boxstyle="round,pad=0.14", fc="white", ec=THRESHOLD_COLOR, lw=0.45, alpha=0.92),
        zorder=7,
    )
    ax.text(
        0.02,
        0.96,
        f"n={int(summary.loc[0, 'n_events'])}\n95% CI {ci_low:.2f}-{ci_high:.2f}",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=5.5,
        color=NEUTRAL_DARK,
        linespacing=1.15,
    )
    ax.set_xlim(4.1, 14.25)
    ax.set_ylim(-0.025, 0.99)
    ax.set_xlabel(r"MYD total dose, $\log(1+\Sigma |SPEI_{12}|)$")
    ax.set_ylabel("Low-resistance, low-resilience ratio")
    ax.yaxis.set_major_formatter(FuncFormatter(percent_formatter))
    ax.legend(
        handles=[
            Line2D([0], [0], color=GAM_COLOR, lw=1.7, label="Spline-GAM"),
            Line2D([0], [0], color=LOWESS_COLOR, lw=1.55, label="LOWESS"),
            Line2D([0], [0], marker="o", color="none", markerfacecolor="white", markeredgecolor=BIN_COLOR, markersize=4.2, label="Binned mean"),
            Patch(facecolor=THRESHOLD_COLOR, alpha=0.12, edgecolor="none", label="Threshold CI"),
        ],
        loc="upper right",
        handlelength=1.5,
        handletextpad=0.45,
        borderaxespad=0.3,
    )
    panel_title(ax, "a", "Smooth dose-response relation")


def draw_panel_b(ax: plt.Axes, binned: pd.DataFrame, curves: pd.DataFrame, summary: pd.DataFrame) -> None:
    threshold = float(summary.loc[0, "threshold"])
    ci_low = float(summary.loc[0, "threshold_q025"])
    ci_high = float(summary.loc[0, "threshold_q975"])
    draw_threshold(ax, threshold, ci_low, ci_high)
    zoom = curves[(curves["Dose_Total"] >= 5.0) & (curves["Dose_Total"] <= 10.2)].copy()
    binned_zoom = binned[(binned["Dose_Total"] >= 5.0) & (binned["Dose_Total"] <= 10.2)].copy()
    ax.fill_between(
        zoom["Dose_Total"],
        zoom["Spline_GAM_ci_low"],
        zoom["Spline_GAM_ci_high"],
        color=GAM_COLOR,
        alpha=0.13,
        lw=0,
        zorder=2,
    )
    ax.plot(zoom["Dose_Total"], zoom["Spline_GAM"], color=GAM_COLOR, lw=1.7, zorder=4)
    ax.plot(zoom["Dose_Total"], zoom["LOWESS"], color=LOWESS_COLOR, lw=1.55, zorder=4)
    ax.scatter(
        binned_zoom["Dose_Total"],
        binned_zoom["LL_Ratio_w"],
        s=30,
        color="white",
        edgecolor=BIN_COLOR,
        linewidth=0.75,
        zorder=5,
    )

    ax.text(
        0.03,
        0.96,
        f"At T\nGAM {summary.loc[0, 'Spline_GAM_value_at_threshold'] * 100:.1f}%\n"
        f"LOWESS {summary.loc[0, 'LOWESS_value_at_threshold'] * 100:.1f}%",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=5.3,
        color=NEUTRAL_DARK,
        linespacing=1.12,
    )
    ax.set_xlim(5.0, 10.2)
    y_values = pd.concat(
        [
            zoom["Spline_GAM"],
            zoom["Spline_GAM_ci_low"],
            zoom["Spline_GAM_ci_high"],
            zoom["LOWESS"],
            binned_zoom["LL_Ratio_w"],
        ],
        ignore_index=True,
    ).dropna()
    y_min = max(0.0, float(y_values.min()) - 0.045)
    y_max = min(0.55, float(y_values.max()) + 0.055)
    pad = (y_max - y_min) * 0.12
    ax.set_ylim(max(0.0, y_min - pad), min(0.65, y_max + pad))
    ax.set_xlabel(r"MYD total dose, $\log(1+\Sigma |SPEI_{12}|)$")
    ax.set_ylabel("Low-resistance, low-resilience ratio")
    ax.yaxis.set_major_formatter(FuncFormatter(percent_formatter))
    ax.legend(
        handles=[
            Line2D([0], [0], color=GAM_COLOR, lw=1.7, label="Spline-GAM"),
            Line2D([0], [0], color=LOWESS_COLOR, lw=1.55, label="LOWESS"),
            Line2D([0], [0], marker="o", color="none", markerfacecolor="white", markeredgecolor=BIN_COLOR, markersize=4.2, label="Binned mean"),
        ],
        loc="upper right",
        handlelength=1.5,
        borderaxespad=0.3,
    )
    panel_title(ax, "b", "Threshold-window zoom")


def save_figure(fig: plt.Figure) -> None:
    fig.savefig(f"{OUT_BASE}.svg", bbox_inches="tight")
    fig.savefig(f"{OUT_BASE}.pdf", bbox_inches="tight")
    fig.savefig(f"{OUT_BASE}.png", dpi=600, bbox_inches="tight")
    fig.savefig(f"{OUT_BASE}.tiff", dpi=600, bbox_inches="tight")


def main() -> None:
    configure_style()
    event, main_result, boot_summary = load_inputs()
    binned = binned_weighted_means(event)
    curves, lowess_detail, gam_coef = smooth_curves(event, binned)
    summary = summarize(event, curves, main_result, boot_summary)
    write_source_tables(event, binned, curves, lowess_detail, gam_coef, summary)

    fig = plt.figure(figsize=(mm_to_in(183), mm_to_in(84)))
    gs = fig.add_gridspec(
        1,
        2,
        left=0.062,
        right=0.99,
        bottom=0.16,
        top=0.88,
        wspace=0.26,
    )
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    for ax in (ax_a, ax_b):
        style_axis(ax)
    draw_panel_a(ax_a, event, binned, curves, summary)
    draw_panel_b(ax_b, binned, curves, summary)
    save_figure(fig)
    plt.close(fig)

    print(f"Saved {OUT_BASE}.svg/.pdf/.png/.tiff")
    print(f"n={len(event)}")
    print(f"threshold={summary.loc[0, 'threshold']:.6f}")
    print(
        "GAM slope before/after="
        f"{summary.loc[0, 'Spline_GAM_mean_slope_before_threshold']:.6f}/"
        f"{summary.loc[0, 'Spline_GAM_mean_slope_after_threshold']:.6f}"
    )


if __name__ == "__main__":
    main()
