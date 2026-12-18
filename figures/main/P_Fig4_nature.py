"""
Figure 4: Global dose threshold for low-resistance, low-resilience structure.

Panel map:
  a. Dose_Total versus LL_Ratio_w with weighted piecewise fit
  b. Bootstrap threshold uncertainty
  c. A/B/C scheme robustness
  d. Candidate dose-index comparison
"""

from __future__ import annotations

from pathlib import Path
import warnings

import matplotlib as mpl

mpl.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.ticker import FuncFormatter


plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["Arial", "DejaVu Sans", "Liberation Sans"]
plt.rcParams["svg.fonttype"] = "none"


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
BOOT_RAW_CSV = ROOT / "res" / "threshold_detection" / "B_main_threshold_bootstrap_raw.csv"
ABC_SCHEME_CSV = ROOT / "res" / "threshold_detection" / "ABC_scheme_threshold_comparison.csv"
DOSE_INDEX_CSV = ROOT / "res" / "threshold_detection" / "B_dose_index_threshold_comparison.csv"

OUT_BASE = OUT_DIR / "Figure4_global_dose_threshold_Nature"
SOURCE_A_EVENTS = OUT_DIR / "Figure4_panelA_event_data.csv"
SOURCE_A_FIT = OUT_DIR / "Figure4_panelA_fit_and_bins.csv"
SOURCE_B = OUT_DIR / "Figure4_panelB_bootstrap_thresholds.csv"
SOURCE_C = OUT_DIR / "Figure4_panelC_scheme_robustness.csv"
SOURCE_D = OUT_DIR / "Figure4_panelD_dose_index_comparison.csv"

MAIN_COLOR = "#B64B4B"
MAIN_DARK = "#7F2F2F"
ACCENT_COLOR = "#4F78A8"
NEUTRAL_DARK = "#272727"
NEUTRAL_MID = "#747474"
NEUTRAL_LIGHT = "#D8D8D8"
PANEL_BG = "#FAFAFA"

MIN_PIXEL_COUNT = 5
EPS = 1.0e-4


DOSE_LABELS = {
    "Dose_Total": "Total dose (primary)",
    "Dose_VolumeIntensity": "Volume-intensity dose",
    "log_Volume": "Log volume",
    "I_mean_abs": "Mean deficit",
    "I_max_abs": "Maximum deficit",
    "Duration_Months": "Duration",
    "Dose_ID": "Intensity-duration",
    "Dose_AreaTimeIntensity": "Area-time intensity",
    "log_Max_Area": "Maximum area",
}

SCHEME_LABELS = {
    "B_main": "B main",
    "A_strict": "A strict",
    "C_mindur3": "C short",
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
            "axes.labelsize": 6.4,
            "xtick.labelsize": 5.7,
            "ytick.labelsize": 5.7,
            "legend.fontsize": 5.6,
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


def safe_logit(values: np.ndarray, eps: float = EPS) -> np.ndarray:
    clipped = np.clip(np.asarray(values, dtype=float), eps, 1.0 - eps)
    return np.log(clipped / (1.0 - clipped))


def expit(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    return 1.0 / (1.0 + np.exp(-values))


def weighted_lstsq(x_design: np.ndarray, y: np.ndarray, weights: np.ndarray) -> np.ndarray:
    weights = np.asarray(weights, dtype=float)
    weights = np.where(np.isfinite(weights) & (weights > 0), weights, 1.0)
    w_sqrt = np.sqrt(weights)
    beta, *_ = np.linalg.lstsq(x_design * w_sqrt[:, None], y * w_sqrt, rcond=None)
    return beta


def piecewise_fit_fixed_threshold(
    x: np.ndarray,
    y_raw: np.ndarray,
    weights: np.ndarray,
    threshold: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    y = safe_logit(y_raw)
    x_design = np.column_stack([np.ones_like(x), x, np.maximum(0.0, x - threshold)])
    beta = weighted_lstsq(x_design, y, weights)
    x_grid = np.linspace(np.nanmin(x), np.nanmax(x), 400)
    grid_design = np.column_stack([np.ones_like(x_grid), x_grid, np.maximum(0.0, x_grid - threshold)])
    y_grid = expit(grid_design @ beta)
    return beta, x_grid, y_grid


def linear_fit(
    x: np.ndarray,
    y_raw: np.ndarray,
    weights: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    y = safe_logit(y_raw)
    x_design = np.column_stack([np.ones_like(x), x])
    beta = weighted_lstsq(x_design, y, weights)
    x_grid = np.linspace(np.nanmin(x), np.nanmax(x), 400)
    y_grid = expit(np.column_stack([np.ones_like(x_grid), x_grid]) @ beta)
    return beta, x_grid, y_grid


def weighted_mean(values: pd.Series, weights: pd.Series) -> float:
    valid = np.isfinite(values.to_numpy(dtype=float)) & np.isfinite(weights.to_numpy(dtype=float))
    if valid.sum() == 0:
        return np.nan
    v = values.to_numpy(dtype=float)[valid]
    w = weights.to_numpy(dtype=float)[valid]
    if np.nansum(w) <= 0:
        return float(np.nanmean(v))
    return float(np.average(v, weights=w))


def binned_weighted_means(
    df: pd.DataFrame,
    x_col: str = "Dose_Total",
    y_col: str = "LL_Ratio_w",
    weight_col: str = "AreaWeight_Sum",
    n_bins: int = 18,
) -> pd.DataFrame:
    work = df[[x_col, y_col, weight_col]].replace([np.inf, -np.inf], np.nan).dropna().copy()
    work = work.sort_values(x_col)
    work["Bin"] = pd.qcut(work[x_col], q=n_bins, duplicates="drop")

    binned = (
        work.groupby("Bin", observed=True)
        .apply(
            lambda g: pd.Series(
                {
                    "Dose_Total": weighted_mean(g[x_col], g[weight_col]),
                    "LL_Ratio_w": weighted_mean(g[y_col], g[weight_col]),
                    "n_events": len(g),
                    "weight_sum": g[weight_col].sum(),
                    "x_min": g[x_col].min(),
                    "x_max": g[x_col].max(),
                }
            ),
            include_groups=False,
        )
        .reset_index(drop=True)
    )
    return binned


def load_inputs() -> tuple[pd.DataFrame, pd.Series, pd.Series, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    event = pd.read_csv(EVENT_DOSE_CSV).replace([np.inf, -np.inf], np.nan)
    if "Dose_Total" not in event.columns:
        event["Dose_Total"] = np.log1p(pd.to_numeric(event["I_sum_abs"], errors="coerce"))
    for col in ["Dose_Total", "LL_Ratio_w", "AreaWeight_Sum", "Pixel_Count"]:
        event[col] = pd.to_numeric(event[col], errors="coerce")
    event["LL_Ratio_w"] = event["LL_Ratio_w"].clip(0, 1)
    event = event[
        (event["Pixel_Count"] >= MIN_PIXEL_COUNT)
        & event["Dose_Total"].notna()
        & event["LL_Ratio_w"].notna()
        & event["AreaWeight_Sum"].notna()
    ].copy()

    main_result = pd.read_csv(MAIN_RESULT_CSV).iloc[0]
    boot_summary = pd.read_csv(BOOT_SUMMARY_CSV).iloc[0]
    boot_raw = pd.read_csv(BOOT_RAW_CSV)
    schemes = pd.read_csv(ABC_SCHEME_CSV)
    dose_index = pd.read_csv(DOSE_INDEX_CSV)
    return event, main_result, boot_summary, boot_raw, schemes, dose_index


def panel_title(ax, label: str, title: str, y: float = 1.018) -> None:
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
        0.045,
        y,
        title,
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=7.0,
        fontweight="bold",
        color="black",
    )


def percent_formatter(value: float, _pos: int) -> str:
    return f"{value * 100:.0f}%"


def draw_panel_a(
    ax,
    event: pd.DataFrame,
    main_result: pd.Series,
    boot_summary: pd.Series,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    threshold = float(main_result["threshold"])
    ci_low = float(boot_summary["threshold_q025"])
    ci_high = float(boot_summary["threshold_q975"])

    x = event["Dose_Total"].to_numpy(dtype=float)
    y = event["LL_Ratio_w"].to_numpy(dtype=float)
    w = event["AreaWeight_Sum"].to_numpy(dtype=float)

    _, x_pw, y_pw = piecewise_fit_fixed_threshold(x, y, w, threshold)
    _, x_lin, y_lin = linear_fit(x, y, w)
    binned = binned_weighted_means(event)

    size = 5.0 + 38.0 * np.sqrt(w / np.nanmax(w))
    ax.scatter(
        x,
        y,
        s=size,
        color="#9B9B9B",
        alpha=0.22,
        linewidths=0,
        rasterized=True,
        zorder=1,
    )
    ax.scatter(
        binned["Dose_Total"],
        binned["LL_Ratio_w"],
        s=20 + 1.4 * binned["n_events"],
        color="white",
        edgecolor=MAIN_DARK,
        linewidth=0.75,
        zorder=4,
        label="Binned weighted mean",
    )
    ax.plot(x_lin, y_lin, color=NEUTRAL_MID, lw=1.1, ls="--", alpha=0.85, label="Linear fit", zorder=2)
    ax.plot(x_pw, y_pw, color=MAIN_COLOR, lw=1.8, label="Piecewise fit", zorder=5)
    ax.axvspan(ci_low, ci_high, color=MAIN_COLOR, alpha=0.10, lw=0, zorder=0)
    ax.axvline(threshold, color=MAIN_DARK, lw=1.0, ls="--", zorder=6)

    ax.set_xlabel(r"Total MYD dose, $D=\log(1+\sum |SPEI_{12}|)$")
    ax.set_ylabel("LL fraction")
    ax.set_xlim(4.1, 14.25)
    ax.set_ylim(-0.025, 0.99)
    ax.yaxis.set_major_formatter(FuncFormatter(percent_formatter))
    ax.grid(True, color="0.88", lw=0.35, zorder=0)
    ax.text(
        threshold,
        0.945,
        f"Breakpoint\n{threshold:.2f}",
        ha="center",
        va="top",
        fontsize=5.6,
        color=MAIN_DARK,
        bbox=dict(boxstyle="round,pad=0.16", fc="white", ec=MAIN_DARK, lw=0.45, alpha=0.92),
        zorder=7,
    )
    legend = ax.legend(
        loc="upper right",
        handlelength=1.25,
        borderaxespad=0.2,
        title=f"n={int(main_result['n'])}\nDelta AIC={main_result['delta_aic_linear_minus_piecewise']:.1f}\nDelta BIC={main_result['delta_bic_linear_minus_piecewise']:.1f}",
    )
    legend._legend_box.align = "left"
    panel_title(ax, "a", "Global statistical breakpoint in LL fraction")

    fit_df = pd.DataFrame(
        {
            "Dose_Total": x_pw,
            "LL_Ratio_w_piecewise_fit": y_pw,
            "LL_Ratio_w_linear_fit": np.interp(x_pw, x_lin, y_lin),
            "threshold": threshold,
            "threshold_q025": ci_low,
            "threshold_q975": ci_high,
        }
    )
    binned_out = binned.copy()
    binned_out["source"] = "binned_weighted_mean"
    fit_df["source"] = "model_fit"
    source_fit = pd.concat([fit_df, binned_out], ignore_index=True, sort=False)
    return event, source_fit


def draw_panel_b(ax, boot_raw: pd.DataFrame, boot_summary: pd.Series, main_result: pd.Series) -> None:
    values = pd.to_numeric(boot_raw["threshold"], errors="coerce").dropna().to_numpy()
    threshold = float(main_result["threshold"])
    median = float(boot_summary["threshold_median"])
    q025 = float(boot_summary["threshold_q025"])
    q975 = float(boot_summary["threshold_q975"])

    bins = np.linspace(np.nanmin(values), np.nanmax(values), 28)
    ax.hist(values, bins=bins, color="#D9AAA6", edgecolor="white", linewidth=0.45)
    ax.axvspan(q025, q975, color=MAIN_COLOR, alpha=0.12, lw=0)
    ax.axvline(median, color=MAIN_COLOR, lw=1.2, label="Bootstrap median")
    ax.axvline(threshold, color=NEUTRAL_DARK, lw=0.9, ls="--", label="Main estimate")
    ax.set_xlabel("Bootstrap threshold")
    ax.set_ylabel("Frequency")
    ax.grid(axis="y", color="0.88", lw=0.35)
    legend = ax.legend(
        loc="upper left",
        handlelength=1.2,
        title=f"Bootstrap 95% interval: {q025:.2f}-{q975:.2f}\nDelta AIC > 2: {boot_summary['share_delta_aic_gt_2']:.0%}",
    )
    legend._legend_box.align = "left"
    panel_title(ax, "b", "Bootstrap support for the estimated breakpoint")


def draw_panel_c(ax, schemes: pd.DataFrame, main_result: pd.Series, boot_summary: pd.Series) -> None:
    plot_df = schemes.copy()
    plot_df["scheme_label"] = plot_df["scheme"].map(SCHEME_LABELS).fillna(plot_df["scheme"])
    plot_df = plot_df.sort_values("threshold", ascending=False).reset_index(drop=True)
    y = np.arange(len(plot_df))

    q025 = float(boot_summary["threshold_q025"])
    q975 = float(boot_summary["threshold_q975"])
    ax.axvspan(q025, q975, color=MAIN_COLOR, alpha=0.08, lw=0, zorder=0)
    ax.axvline(float(main_result["threshold"]), color=MAIN_DARK, lw=0.9, ls="--", zorder=1)

    for yi, row in zip(y, plot_df.itertuples(index=False)):
        color = MAIN_COLOR if row.scheme == "B_main" else ACCENT_COLOR
        ax.plot([float(main_result["threshold"]), row.threshold], [yi, yi], color="0.78", lw=0.8, zorder=1)
        ax.scatter(row.threshold, yi, s=52, color=color, edgecolor="white", linewidth=0.55, zorder=3)
        ax.text(
            row.threshold + 0.05,
            yi,
            f"Delta AIC {row.delta_aic_linear_minus_piecewise:.1f}; Delta BIC {row.delta_bic_linear_minus_piecewise:.1f}",
            ha="left",
            va="center",
            fontsize=5.4,
            color=NEUTRAL_DARK,
        )

    ax.set_yticks(y)
    ax.set_yticklabels(plot_df["scheme_label"])
    ax.invert_yaxis()
    ax.set_xlabel("Estimated breakpoint")
    ax.set_xlim(min(7.55, q025 - 0.20), max(9.35, q975 + 0.20))
    ax.grid(axis="x", color="0.88", lw=0.35)
    ax.tick_params(axis="y", length=0)
    panel_title(ax, "c", "Breakpoint robustness across screening schemes", y=1.070)


def draw_panel_d(ax, dose_index: pd.DataFrame) -> None:
    plot_df = dose_index.copy()
    plot_df["label"] = plot_df["x_col"].map(DOSE_LABELS).fillna(plot_df["x_col"])
    plot_df = plot_df.sort_values("delta_aic_linear_minus_piecewise", ascending=True).reset_index(drop=True)
    y = np.arange(len(plot_df))

    colors = np.where(plot_df["x_col"] == "Dose_Total", MAIN_COLOR, ACCENT_COLOR)
    ax.barh(
        y,
        plot_df["delta_aic_linear_minus_piecewise"],
        color=colors,
        alpha=0.86,
        height=0.56,
        edgecolor="white",
        linewidth=0.5,
    )
    ax.scatter(
        plot_df["delta_bic_linear_minus_piecewise"],
        y,
        color=NEUTRAL_DARK,
        s=13,
        zorder=4,
        label="Delta BIC",
    )
    ax.axvline(2, color="0.55", lw=0.8, ls="--")
    ax.axvline(10, color="0.55", lw=0.8, ls=":")
    ax.text(2, len(plot_df) - 0.05, "2", ha="center", va="bottom", fontsize=5.2, color="0.35")
    ax.text(10, len(plot_df) - 0.05, "10", ha="center", va="bottom", fontsize=5.2, color="0.35")

    ax.set_yticks(y)
    ax.set_yticklabels(plot_df["label"])
    ax.set_xlabel("Delta IC = IC_linear - IC_piecewise")
    ax.set_xlim(0, max(16.0, plot_df["delta_aic_linear_minus_piecewise"].max() + 1.0))
    ax.grid(axis="x", color="0.88", lw=0.35)
    ax.tick_params(axis="y", length=0)
    ax.text(
        0.98,
        0.045,
        "Red = theory-primary total dose\nBlue = alternative metrics\nDots = Delta BIC",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=5.2,
        color=NEUTRAL_DARK,
        bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="0.75", lw=0.35, alpha=0.92),
    )
    panel_title(ax, "d", "Dose-index comparison", y=1.070)


def export_source_tables(
    event_source: pd.DataFrame,
    panel_a_fit: pd.DataFrame,
    boot_raw: pd.DataFrame,
    schemes: pd.DataFrame,
    dose_index: pd.DataFrame,
) -> None:
    event_source[
        [
            "Event_ID",
            "Dose_Total",
            "LL_Ratio_w",
            "AreaWeight_Sum",
            "Pixel_Count",
            "I_sum_abs",
            "Duration_Months",
            "Max_Area_km2",
            "I_mean_abs",
            "I_max_abs",
            "Volume_Voxels",
        ]
    ].to_csv(SOURCE_A_EVENTS, index=False)
    panel_a_fit.to_csv(SOURCE_A_FIT, index=False)
    boot_raw.to_csv(SOURCE_B, index=False)
    schemes.to_csv(SOURCE_C, index=False)
    dose_index.to_csv(SOURCE_D, index=False)


def build_figure() -> plt.Figure:
    configure_style()
    event, main_result, boot_summary, boot_raw, schemes, dose_index = load_inputs()

    fig = plt.figure(figsize=(mm_to_in(183), mm_to_in(132)), dpi=600)
    grid = fig.add_gridspec(
        nrows=2,
        ncols=2,
        width_ratios=[1.28, 1.00],
        height_ratios=[1.05, 0.95],
        left=0.070,
        right=0.985,
        top=0.955,
        bottom=0.095,
        hspace=0.365,
        wspace=0.330,
    )

    ax_a = fig.add_subplot(grid[0, 0])
    ax_b = fig.add_subplot(grid[0, 1])
    ax_c = fig.add_subplot(grid[1, 0])
    ax_d = fig.add_subplot(grid[1, 1])

    event_source, panel_a_fit = draw_panel_a(ax_a, event, main_result, boot_summary)
    draw_panel_b(ax_b, boot_raw, boot_summary, main_result)
    draw_panel_c(ax_c, schemes, main_result, boot_summary)
    draw_panel_d(ax_d, dose_index)
    export_source_tables(event_source, panel_a_fit, boot_raw, schemes, dose_index)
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
    print(f"Saved {SOURCE_A_EVENTS}")
    print(f"Saved {SOURCE_A_FIT}")
    print(f"Saved {SOURCE_B}")
    print(f"Saved {SOURCE_C}")
    print(f"Saved {SOURCE_D}")


if __name__ == "__main__":
    main()
