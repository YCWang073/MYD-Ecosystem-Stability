"""
Figure S31: Proportional-response model robustness.

Panel map:
  a. Breakpoint estimates from alternative proportional-response models.
  b. Information-criterion support for the piecewise form.
  c. Event-level bootstrap for the count-binomial/quasibinomial model.
  d. Minimum event-pixel threshold sensitivity across model families.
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


warnings.filterwarnings("ignore", category=UserWarning)


ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "res" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)
DIAG_DIR = ROOT / "res" / "threshold_detection_diagnostics"

MODEL_CSV = DIAG_DIR / "C4_proportion_model_robustness_results.csv"
MINPIX_CSV = DIAG_DIR / "C4_min_pixel_global_threshold_sensitivity.csv"
BOOT_RAW_CSV = DIAG_DIR / "C4_binomial_event_bootstrap_raw.csv"
BOOT_SUMMARY_CSV = DIAG_DIR / "C4_binomial_event_bootstrap_summary.csv"
EVENT_SUMMARY_CSV = DIAG_DIR / "C4_event_sample_summary.csv"
ZERO_SUMMARY_CSV = DIAG_DIR / "C4_reused_FigureS21_zero_boundary_summary.csv"

OUT_BASE = OUT_DIR / "FigureS31_proportional_response_model_robustness_Nature"
SOURCE_MODELS = OUT_DIR / "FigureS31_proportional_model_results.csv"
SOURCE_MINPIX = OUT_DIR / "FigureS31_proportional_model_minpixel_sensitivity.csv"
SOURCE_BOOT = OUT_DIR / "FigureS31_binomial_event_bootstrap.csv"
SOURCE_SUMMARY = OUT_DIR / "FigureS31_proportional_model_summary.csv"

MAIN_COLOR = "#B64B4B"
FRAC_COLOR = "#3F7E98"
COUNT_COLOR = "#2F806F"
POS_COLOR = "#7A6E9A"
OCCUR_COLOR = "#B7763A"
NEUTRAL_DARK = "#272727"
NEUTRAL_MID = "#747474"
PANEL_BG = "#FAFAFA"

MODEL_ORDER = [
    "main_wls_logit_area_weighted",
    "fractional_logit_area_weighted_HC1",
    "binomial_counts_quasi",
    "has_ll_logit_event_HC1",
    "positive_fractional_logit_area_weighted_HC1",
    "positive_beta_regression",
]
MODEL_LABELS = {
    "main_wls_logit_area_weighted": "Main WLS-logit",
    "fractional_logit_area_weighted_HC1": "Fractional logit",
    "binomial_counts_quasi": "Count-binomial",
    "has_ll_logit_event_HC1": "LL occurrence",
    "positive_fractional_logit_area_weighted_HC1": "Positive fractional",
    "positive_beta_regression": "Positive beta",
}
MODEL_COLORS = {
    "main_wls_logit_area_weighted": MAIN_COLOR,
    "fractional_logit_area_weighted_HC1": FRAC_COLOR,
    "binomial_counts_quasi": COUNT_COLOR,
    "has_ll_logit_event_HC1": OCCUR_COLOR,
    "positive_fractional_logit_area_weighted_HC1": POS_COLOR,
    "positive_beta_regression": POS_COLOR,
}
MINPIX_MODELS = [
    "main_wls_logit_area_weighted",
    "fractional_logit_area_weighted_HC1",
    "binomial_counts_quasi",
]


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


def panel_title(ax: plt.Axes, label: str, title: str, y: float = 1.020) -> None:
    ax.text(0.0, y, label, transform=ax.transAxes, ha="left", va="bottom", fontsize=8.0, fontweight="bold")
    ax.text(0.052, y, title, transform=ax.transAxes, ha="left", va="bottom", fontsize=7.0, fontweight="bold")


def load_inputs() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series, pd.DataFrame, pd.DataFrame]:
    models = pd.read_csv(MODEL_CSV).replace([np.inf, -np.inf], np.nan)
    minpix = pd.read_csv(MINPIX_CSV).replace([np.inf, -np.inf], np.nan)
    boot_raw = pd.read_csv(BOOT_RAW_CSV).replace([np.inf, -np.inf], np.nan)
    boot_summary = pd.read_csv(BOOT_SUMMARY_CSV).replace([np.inf, -np.inf], np.nan).iloc[0]
    event_summary = pd.read_csv(EVENT_SUMMARY_CSV).replace([np.inf, -np.inf], np.nan)
    zero_summary = pd.read_csv(ZERO_SUMMARY_CSV).replace([np.inf, -np.inf], np.nan)

    numeric_cols = [
        "min_pixel_count",
        "n",
        "threshold",
        "delta_aic_linear_minus_piecewise",
        "delta_bic_linear_minus_piecewise",
        "slope_change",
        "slope_change_ci_low",
        "slope_change_ci_high",
        "p_slope_change",
    ]
    for df in [models, minpix]:
        for col in numeric_cols:
            if col in df:
                df[col] = pd.to_numeric(df[col], errors="coerce")
    for col in ["threshold", "delta_aic_linear_minus_piecewise", "delta_bic_linear_minus_piecewise"]:
        boot_raw[col] = pd.to_numeric(boot_raw[col], errors="coerce")
    return models, minpix, boot_raw, boot_summary, event_summary, zero_summary


def model_subset(models: pd.DataFrame) -> pd.DataFrame:
    plot_df = models[(models["min_pixel_count"] == 5) & (models["model_name"].isin(MODEL_ORDER))].copy()
    plot_df["label"] = plot_df["model_name"].map(MODEL_LABELS)
    plot_df["order"] = plot_df["model_name"].map({name: i for i, name in enumerate(MODEL_ORDER)})
    return plot_df.sort_values("order")


def draw_panel_a(ax: plt.Axes, models: pd.DataFrame, event_summary: pd.DataFrame, zero_summary: pd.DataFrame) -> None:
    plot_df = model_subset(models)
    y = np.arange(len(plot_df))[::-1]
    ax.set_facecolor(PANEL_BG)
    ax.axvline(7.88053, color=MAIN_COLOR, lw=0.85, ls="--", alpha=0.75)
    colors = [MODEL_COLORS[name] for name in plot_df["model_name"]]
    sizes = 24 + 2.0 * np.clip(plot_df["delta_aic_linear_minus_piecewise"].to_numpy(dtype=float), 0, 30)
    ax.scatter(plot_df["threshold"], y, s=sizes, color=colors, edgecolor="white", linewidth=0.55, zorder=3)
    for yi, row in zip(y, plot_df.itertuples(index=False)):
        ax.text(row.threshold + 0.08, yi, f"{row.threshold:.2f}", ha="left", va="center", fontsize=5.3, color=NEUTRAL_DARK)
    ax.set_yticks(y)
    ax.set_yticklabels(plot_df["label"])
    ax.set_xlabel("Estimated total MYD dose breakpoint")
    ax.set_xlim(6.7, 9.65)
    ax.grid(axis="x", color="0.88", lw=0.35)
    ax.tick_params(axis="y", length=0)
    summary = event_summary.iloc[0]
    reused = zero_summary.iloc[0]
    ax.text(
        0.97,
        0.04,
        f"n={int(summary['n_events'])}; LL zero share={summary['ll_zero_share']:.1%}\n"
        f"Has-LL diagnostic Delta AIC={reused['has_ll_delta_aic']:.1f}",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=5.3,
        color=NEUTRAL_DARK,
        bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="0.78", lw=0.35, alpha=0.92),
    )
    panel_title(ax, "a", "Alternative proportional-model breakpoints")


def draw_panel_b(ax: plt.Axes, models: pd.DataFrame) -> None:
    plot_df = model_subset(models).sort_values("delta_aic_linear_minus_piecewise", ascending=True)
    y = np.arange(len(plot_df))
    colors = [MODEL_COLORS[name] for name in plot_df["model_name"]]
    ax.set_facecolor(PANEL_BG)
    ax.axvline(0, color="0.55", lw=0.7)
    ax.axvline(2, color="0.60", lw=0.7, ls="--")
    ax.barh(y, plot_df["delta_aic_linear_minus_piecewise"], color=colors, alpha=0.82, height=0.55, label="Delta AIC")
    ax.scatter(plot_df["delta_bic_linear_minus_piecewise"], y, color=NEUTRAL_DARK, s=16, zorder=4, label="Delta BIC")
    ax.set_yticks(y)
    ax.set_yticklabels(plot_df["label"])
    ax.set_xlabel("Delta IC = IC_linear - IC_piecewise")
    ax.set_xlim(-1.5, max(62, float(plot_df["delta_aic_linear_minus_piecewise"].max()) + 4))
    ax.grid(axis="x", color="0.88", lw=0.35)
    ax.tick_params(axis="y", length=0)
    ax.legend(loc="lower right", handlelength=1.1)
    panel_title(ax, "b", "Piecewise-model support")


def draw_panel_c(ax: plt.Axes, boot_raw: pd.DataFrame, boot_summary: pd.Series) -> None:
    values = boot_raw["threshold"].dropna().to_numpy(dtype=float)
    q025 = float(boot_summary["threshold_q025"])
    q975 = float(boot_summary["threshold_q975"])
    median = float(boot_summary["threshold_median"])
    ax.set_facecolor(PANEL_BG)
    ax.hist(values, bins=26, color="#A7D0C0", edgecolor="white", linewidth=0.45)
    ax.axvspan(q025, q975, color=COUNT_COLOR, alpha=0.13, lw=0)
    ax.axvline(median, color=COUNT_COLOR, lw=1.15)
    ax.set_xlabel("Count-binomial bootstrap breakpoint")
    ax.set_ylabel("Frequency")
    ax.grid(axis="y", color="0.88", lw=0.35)
    ax.text(
        0.04,
        0.96,
        f"median={median:.2f}\nbootstrap 95% interval={q025:.2f}-{q975:.2f}\nDelta AIC > 2: {boot_summary['share_delta_aic_gt_2']:.0%}",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=5.5,
        color=NEUTRAL_DARK,
    )
    panel_title(ax, "c", "Event-level count-binomial bootstrap")


def draw_panel_d(ax: plt.Axes, minpix: pd.DataFrame) -> None:
    plot_df = minpix[minpix["model_name"].isin(MINPIX_MODELS)].copy()
    ax.set_facecolor(PANEL_BG)
    ax.axhline(0, color="0.55", lw=0.7)
    ax.axhline(2, color="0.60", lw=0.7, ls="--")
    for model in MINPIX_MODELS:
        sub = plot_df[plot_df["model_name"] == model].sort_values("min_pixel_count")
        color = MODEL_COLORS[model]
        ax.plot(sub["min_pixel_count"], sub["delta_aic_linear_minus_piecewise"], color=color, lw=1.2, marker="o", ms=3.6, label=MODEL_LABELS[model])
        for row in sub.itertuples(index=False):
            if row.min_pixel_count in {5, 50, 100}:
                ax.text(row.min_pixel_count, row.delta_aic_linear_minus_piecewise + 3.0, f"{row.threshold:.1f}", ha="center", va="bottom", fontsize=4.8, color=color)
    ax.set_xscale("log")
    ax.set_xticks([5, 10, 20, 50, 100])
    ax.set_xticklabels(["5", "10", "20", "50", "100"])
    ax.set_xlabel("Minimum event-pixel count")
    ax.set_ylabel("Delta AIC")
    ax.set_ylim(-6, max(128, float(plot_df["delta_aic_linear_minus_piecewise"].max()) + 12))
    ax.grid(color="0.88", lw=0.35)
    ax.legend(loc="upper left", handlelength=1.3)
    panel_title(ax, "d", "Minimum sample-support sensitivity")


def export_source_data(
    models: pd.DataFrame,
    minpix: pd.DataFrame,
    boot_raw: pd.DataFrame,
    event_summary: pd.DataFrame,
    zero_summary: pd.DataFrame,
) -> None:
    models.to_csv(SOURCE_MODELS, index=False)
    minpix.to_csv(SOURCE_MINPIX, index=False)
    boot_raw.to_csv(SOURCE_BOOT, index=False)
    pd.concat(
        [
            event_summary.assign(source_table="event_sample_summary"),
            zero_summary.assign(source_table="zero_boundary_summary"),
        ],
        ignore_index=True,
        sort=False,
    ).to_csv(SOURCE_SUMMARY, index=False)


def build_figure() -> plt.Figure:
    configure_style()
    models, minpix, boot_raw, boot_summary, event_summary, zero_summary = load_inputs()
    fig = plt.figure(figsize=(mm_to_in(183), mm_to_in(144)), dpi=600)
    grid = fig.add_gridspec(2, 2, left=0.095, right=0.980, top=0.950, bottom=0.090, hspace=0.38, wspace=0.40)
    ax_a = fig.add_subplot(grid[0, 0])
    ax_b = fig.add_subplot(grid[0, 1])
    ax_c = fig.add_subplot(grid[1, 0])
    ax_d = fig.add_subplot(grid[1, 1])

    draw_panel_a(ax_a, models, event_summary, zero_summary)
    draw_panel_b(ax_b, models)
    draw_panel_c(ax_c, boot_raw, boot_summary)
    draw_panel_d(ax_d, minpix)
    export_source_data(models, minpix, boot_raw, event_summary, zero_summary)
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
    print(f"Saved {SOURCE_MODELS}")
    print(f"Saved {SOURCE_MINPIX}")
    print(f"Saved {SOURCE_BOOT}")
    print(f"Saved {SOURCE_SUMMARY}")


if __name__ == "__main__":
    main()
