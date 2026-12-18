"""
Figure S18: Overview of multi-response threshold detection results.

Panel map:
  a. Estimated Dose_Total thresholds across response variables.
  b. Information-criterion support for piecewise models.
  c. Direction and significance of slope changes at the estimated thresholds.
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

MULTI_RESPONSE_CSV = ROOT / "res" / "threshold_detection" / "B_multi_response_threshold_results.csv"
MAIN_RESULT_CSV = ROOT / "res" / "threshold_detection" / "B_main_threshold_result.csv"

OUT_BASE = OUT_DIR / "FigureS18_multi_response_threshold_overview_Nature"
SOURCE_RESULTS = OUT_DIR / "FigureS18_multi_response_threshold_results.csv"
SOURCE_SUMMARY = OUT_DIR / "FigureS18_multi_response_threshold_summary.csv"

MAIN_RESPONSE = "LL_Ratio_w"

METRIC_ORDER = [
    "LL_Ratio_w",
    "Unrecovered_Ratio_w",
    "Loss_abs_wmean",
    "Rs_Resilience_for_state_wmean",
    "Rt_Resistance_wmean",
    "T2_for_state_wmean",
    "HH_Ratio_w",
]

METRIC_LABELS = {
    "LL_Ratio_w": "Low Rt / low Rs",
    "Unrecovered_Ratio_w": "Unrecovered",
    "Loss_abs_wmean": "Loss",
    "Rs_Resilience_for_state_wmean": "Rs resilience",
    "Rt_Resistance_wmean": "Rt resistance",
    "T2_for_state_wmean": "Recovery time T2",
    "HH_Ratio_w": "High Rt / high Rs",
}

METRIC_FAMILY = {
    "LL_Ratio_w": "State fraction",
    "HH_Ratio_w": "State fraction",
    "Unrecovered_Ratio_w": "Recovery outcome",
    "T2_for_state_wmean": "Recovery outcome",
    "Loss_abs_wmean": "Impact magnitude",
    "Rt_Resistance_wmean": "Stability metric",
    "Rs_Resilience_for_state_wmean": "Stability metric",
}

FAMILY_COLORS = {
    "State fraction": "#B35C48",
    "Recovery outcome": "#7A6E9A",
    "Impact magnitude": "#A87C4F",
    "Stability metric": "#4F78A8",
}

SUPPORT_COLORS = {
    "Strong": "#2F806F",
    "Moderate": "#9AA968",
    "Weak": "#B8B8B8",
}

POS_COLOR = "#2F806F"
NEG_COLOR = "#B35C48"
NEUTRAL_DARK = "#282828"
NEUTRAL_MID = "#707070"
PANEL_BG = "#FAFAFA"
THRESHOLD_COLOR = "#7F2F2F"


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
        title,
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=7.0,
        fontweight="bold",
        color="black",
    )


def p_formatter(value: float) -> str:
    if not np.isfinite(value):
        return "NA"
    if value < 0.001:
        return "p<0.001"
    return f"p={value:.3f}"


def load_results() -> tuple[pd.DataFrame, float]:
    df = pd.read_csv(MULTI_RESPONSE_CSV).replace([np.inf, -np.inf], np.nan)
    required = [
        "y_col",
        "n",
        "delta_aic_linear_minus_piecewise",
        "delta_bic_linear_minus_piecewise",
        "threshold",
        "slope_before",
        "slope_after",
        "slope_change",
        "p_slope_change",
    ]
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"Multi-response threshold table missing columns: {missing}")
    numeric_cols = [col for col in required if col != "y_col"]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df[df["y_col"].isin(METRIC_ORDER)].copy()
    df["metric_label"] = df["y_col"].map(METRIC_LABELS)
    df["metric_family"] = df["y_col"].map(METRIC_FAMILY)
    df["family_color"] = df["metric_family"].map(FAMILY_COLORS)
    df["support_class"] = np.select(
        [
            df["delta_aic_linear_minus_piecewise"] >= 10,
            df["delta_aic_linear_minus_piecewise"] >= 2,
        ],
        ["Strong", "Moderate"],
        default="Weak",
    )
    df["support_color"] = df["support_class"].map(SUPPORT_COLORS)
    df["slope_direction"] = np.where(df["slope_change"] >= 0, "Increase after threshold", "Decrease after threshold")
    df["signed_neglog10_p"] = np.sign(df["slope_change"]) * -np.log10(df["p_slope_change"].clip(lower=1.0e-300))
    df["significant_005"] = df["p_slope_change"] < 0.05
    order_map = {metric: idx for idx, metric in enumerate(METRIC_ORDER)}
    df["display_order"] = df["y_col"].map(order_map)
    df = df.sort_values("display_order").reset_index(drop=True)

    main_threshold = float(pd.read_csv(MAIN_RESULT_CSV).iloc[0]["threshold"])
    return df, main_threshold


def write_source_tables(df: pd.DataFrame, main_threshold: float) -> pd.DataFrame:
    summary = pd.DataFrame(
        [
            {
                "n_responses": int(len(df)),
                "n_events": int(df["n"].dropna().iloc[0]) if df["n"].notna().any() else np.nan,
                "main_response": MAIN_RESPONSE,
                "main_threshold": main_threshold,
                "n_delta_aic_ge_2": int((df["delta_aic_linear_minus_piecewise"] >= 2).sum()),
                "n_delta_aic_ge_10": int((df["delta_aic_linear_minus_piecewise"] >= 10).sum()),
                "n_slope_change_p_lt_0p05": int((df["p_slope_change"] < 0.05).sum()),
                "earliest_threshold_metric": df.loc[df["threshold"].idxmin(), "y_col"],
                "earliest_threshold": float(df["threshold"].min()),
                "latest_threshold_metric": df.loc[df["threshold"].idxmax(), "y_col"],
                "latest_threshold": float(df["threshold"].max()),
            }
        ]
    )
    df.to_csv(SOURCE_RESULTS, index=False)
    summary.to_csv(SOURCE_SUMMARY, index=False)
    return summary


def style_axis(ax: plt.Axes) -> None:
    ax.set_facecolor(PANEL_BG)
    ax.grid(axis="x", color="white", linewidth=0.8)
    ax.grid(axis="y", color="white", linewidth=0.45, alpha=0.8)
    ax.tick_params(length=2.5, width=0.45, color="#444444")


def y_positions(df: pd.DataFrame) -> np.ndarray:
    return np.arange(len(df))[::-1]


def draw_panel_a(ax: plt.Axes, df: pd.DataFrame, main_threshold: float) -> None:
    plot_df = df.sort_values("threshold", ascending=True).reset_index(drop=True)
    y = y_positions(plot_df)
    delta = plot_df["delta_aic_linear_minus_piecewise"].to_numpy(dtype=float)
    sizes = 38 + 7.0 * np.clip(delta, 0, 16)

    ax.axvline(main_threshold, color=THRESHOLD_COLOR, lw=0.85, ls="--", zorder=1)
    ax.scatter(
        plot_df["threshold"],
        y,
        s=sizes,
        color=plot_df["family_color"],
        edgecolor="white",
        linewidth=0.65,
        alpha=0.92,
        zorder=3,
    )
    for yi, row in zip(y, plot_df.itertuples(index=False)):
        ax.text(row.threshold + 0.075, yi, f"{row.threshold:.2f}", ha="left", va="center", fontsize=5.2, color=NEUTRAL_DARK)
    ax.set_yticks(y)
    ax.set_yticklabels(plot_df["metric_label"])
    ax.set_xlabel("Estimated Dose_Total threshold")
    ax.set_xlim(7.55, 9.55)
    ax.tick_params(axis="y", length=0)
    handles = [Patch(facecolor=color, edgecolor="none", label=family) for family, color in FAMILY_COLORS.items()]
    ax.legend(handles=handles, loc="upper right", handlelength=1.0, borderaxespad=0.25)
    panel_title(ax, "a", "Threshold sequence")


def draw_panel_b(ax: plt.Axes, df: pd.DataFrame) -> None:
    plot_df = df.sort_values("delta_aic_linear_minus_piecewise", ascending=True).reset_index(drop=True)
    y = y_positions(plot_df)
    aic = plot_df["delta_aic_linear_minus_piecewise"].to_numpy(dtype=float)
    bic = plot_df["delta_bic_linear_minus_piecewise"].to_numpy(dtype=float)
    colors = plot_df["support_class"].map(SUPPORT_COLORS).to_list()

    ax.barh(y, aic, height=0.58, color=colors, edgecolor="white", linewidth=0.55, zorder=3)
    ax.scatter(bic, y, color=NEUTRAL_DARK, s=16, zorder=5, label="Delta BIC")
    ax.axvline(0, color=NEUTRAL_DARK, lw=0.6, zorder=2)
    ax.axvline(2, color=NEUTRAL_MID, lw=0.7, ls="--", zorder=2)
    ax.axvline(10, color=NEUTRAL_MID, lw=0.7, ls=":", zorder=2)
    ax.text(2, len(plot_df) - 0.25, "2", ha="center", va="bottom", fontsize=5.0, color=NEUTRAL_MID)
    ax.text(10, len(plot_df) - 0.25, "10", ha="center", va="bottom", fontsize=5.0, color=NEUTRAL_MID)
    for yi, value in zip(y, aic):
        x_text = value + 0.35 if value >= 0 else value - 0.35
        ha = "left" if value >= 0 else "right"
        ax.text(x_text, yi, f"{value:.1f}", ha=ha, va="center", fontsize=5.1, color=NEUTRAL_DARK)

    ax.set_yticks(y)
    ax.set_yticklabels(plot_df["metric_label"])
    ax.set_xlabel("Piecewise support, Delta information criterion")
    ax.set_xlim(-3.4, 17.5)
    ax.tick_params(axis="y", length=0)
    handles = [
        Patch(facecolor=SUPPORT_COLORS["Strong"], edgecolor="none", label="Delta AIC >= 10"),
        Patch(facecolor=SUPPORT_COLORS["Moderate"], edgecolor="none", label="Delta AIC 2-10"),
        Patch(facecolor=SUPPORT_COLORS["Weak"], edgecolor="none", label="Delta AIC < 2"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=NEUTRAL_DARK, markeredgecolor=NEUTRAL_DARK, markersize=3.8, label="Delta BIC"),
    ]
    ax.legend(handles=handles, loc="upper right", handlelength=1.0, borderaxespad=0.25)
    panel_title(ax, "b", "Evidence for threshold model")


def draw_panel_c(ax: plt.Axes, df: pd.DataFrame) -> None:
    plot_df = df.sort_values("threshold", ascending=True).reset_index(drop=True)
    y = y_positions(plot_df)
    signed = plot_df["signed_neglog10_p"].to_numpy(dtype=float)
    colors = np.where(
        plot_df["p_slope_change"] < 0.05,
        np.where(plot_df["slope_change"] >= 0, POS_COLOR, NEG_COLOR),
        "#B8B8B8",
    )
    sizes = 42 + 6.5 * np.clip(plot_df["delta_aic_linear_minus_piecewise"].to_numpy(dtype=float), 0, 16)

    ax.axvline(0, color=NEUTRAL_DARK, lw=0.65, zorder=2)
    cutoff = -np.log10(0.05)
    ax.axvline(cutoff, color=NEUTRAL_MID, lw=0.7, ls="--", zorder=1)
    ax.axvline(-cutoff, color=NEUTRAL_MID, lw=0.7, ls="--", zorder=1)
    ax.scatter(signed, y, s=sizes, color=colors, edgecolor="white", linewidth=0.65, zorder=4)
    for yi, row in zip(y, plot_df.itertuples(index=False)):
        x = row.signed_neglog10_p
        if x < -4.15:
            ha = "left"
            offset = 0.12
        elif x > 4.15:
            ha = "right"
            offset = -0.12
        else:
            ha = "left" if x >= 0 else "right"
            offset = 0.12 if x >= 0 else -0.12
        ax.text(x + offset, yi, p_formatter(row.p_slope_change), ha=ha, va="center", fontsize=5.0, color=NEUTRAL_DARK)

    ax.set_yticks(y)
    ax.set_yticklabels(plot_df["metric_label"])
    ax.set_xlabel(r"Signed $-\log_{10}(p)$ for slope change")
    ax.set_xlim(-4.8, 4.8)
    ax.tick_params(axis="y", length=0)
    ax.text(0.02, 0.98, "weaker after T", transform=ax.transAxes, ha="left", va="top", fontsize=5.2, color=NEG_COLOR)
    ax.text(0.98, 0.98, "stronger after T", transform=ax.transAxes, ha="right", va="top", fontsize=5.2, color=POS_COLOR)
    handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor=NEG_COLOR, markeredgecolor="white", markersize=7.0, label="Negative change"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=POS_COLOR, markeredgecolor="white", markersize=7.0, label="Positive change"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="#B8B8B8", markeredgecolor="white", markersize=7.0, label="p >= 0.05"),
    ]
    ax.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.27),
        ncol=3,
        handlelength=0.8,
        borderaxespad=0.2,
    )
    panel_title(ax, "c", "Slope-change direction")


def save_figure(fig: plt.Figure) -> None:
    fig.savefig(f"{OUT_BASE}.svg", bbox_inches="tight")
    fig.savefig(f"{OUT_BASE}.pdf", bbox_inches="tight")
    fig.savefig(f"{OUT_BASE}.png", dpi=600, bbox_inches="tight")
    fig.savefig(f"{OUT_BASE}.tiff", dpi=600, bbox_inches="tight")


def main() -> None:
    configure_style()
    results, main_threshold = load_results()
    summary = write_source_tables(results, main_threshold)

    fig = plt.figure(figsize=(mm_to_in(183), mm_to_in(126)))
    gs = fig.add_gridspec(
        2,
        2,
        left=0.115,
        right=0.985,
        bottom=0.145,
        top=0.925,
        wspace=0.34,
        hspace=0.42,
        height_ratios=[1.0, 1.05],
    )
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, :])
    for ax in (ax_a, ax_b, ax_c):
        style_axis(ax)

    draw_panel_a(ax_a, results, main_threshold)
    draw_panel_b(ax_b, results)
    draw_panel_c(ax_c, results)
    save_figure(fig)
    plt.close(fig)

    print(f"Saved {OUT_BASE}.svg/.pdf/.png/.tiff")
    print(f"responses={len(results)}")
    print(f"Delta AIC >= 10: {int(summary.loc[0, 'n_delta_aic_ge_10'])}")
    print(f"slope-change p < 0.05: {int(summary.loc[0, 'n_slope_change_p_lt_0p05'])}")


if __name__ == "__main__":
    main()
