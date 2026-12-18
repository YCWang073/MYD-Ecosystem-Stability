"""
Figure S30: Area-weighted total-dose robustness.

Panel map:
  a. Concordance between original Dose_Total and area-weighted Dose_Total_area.
  b. Global LL breakpoint support for original and area-weighted dose.
  c. Bootstrap distribution for the area-weighted-dose breakpoint.
  d. Top-ranked event comparison under the two dose definitions.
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
from matplotlib.ticker import FuncFormatter


warnings.filterwarnings("ignore", category=UserWarning)


ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "res" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)
DIAG_DIR = ROOT / "res" / "threshold_detection_diagnostics"

EVENT_CSV = DIAG_DIR / "C1_event_level_with_area_dose.csv"
CORR_CSV = DIAG_DIR / "C1_dose_total_area_correlations.csv"
OVERLAP_CSV = DIAG_DIR / "C1_high_dose_group_overlap.csv"
THRESHOLD_CSV = DIAG_DIR / "C1_global_LL_threshold_DoseTotal_vs_area.csv"
BOOT_RAW_CSV = DIAG_DIR / "C1_Dose_Total_area_bootstrap_raw.csv"
BOOT_SUMMARY_CSV = DIAG_DIR / "C1_Dose_Total_area_bootstrap_summary.csv"
TOP10_CSV = DIAG_DIR / "C1_top10_dose_ranking_comparison.csv"

OUT_BASE = OUT_DIR / "FigureS30_area_weighted_dose_robustness_Nature"
SOURCE_EVENTS = OUT_DIR / "FigureS30_area_weighted_dose_event_values.csv"
SOURCE_RESULTS = OUT_DIR / "FigureS30_area_weighted_dose_threshold_results.csv"
SOURCE_BOOT = OUT_DIR / "FigureS30_area_weighted_dose_bootstrap.csv"
SOURCE_TOP10 = OUT_DIR / "FigureS30_area_weighted_dose_top_rank_comparison.csv"
SOURCE_SUMMARY = OUT_DIR / "FigureS30_area_weighted_dose_summary.csv"

MAIN_COLOR = "#B64B4B"
AREA_COLOR = "#4F78A8"
AREA_DARK = "#274B63"
NEUTRAL_DARK = "#272727"
NEUTRAL_MID = "#747474"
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


def panel_title(ax: plt.Axes, label: str, title: str, y: float = 1.020) -> None:
    ax.text(0.0, y, label, transform=ax.transAxes, ha="left", va="bottom", fontsize=8.0, fontweight="bold")
    ax.text(0.052, y, title, transform=ax.transAxes, ha="left", va="bottom", fontsize=7.0, fontweight="bold")


def load_inputs() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.Series, pd.DataFrame]:
    event = pd.read_csv(EVENT_CSV).replace([np.inf, -np.inf], np.nan)
    corr = pd.read_csv(CORR_CSV).replace([np.inf, -np.inf], np.nan)
    overlap = pd.read_csv(OVERLAP_CSV).replace([np.inf, -np.inf], np.nan)
    threshold = pd.read_csv(THRESHOLD_CSV).replace([np.inf, -np.inf], np.nan)
    boot_raw = pd.read_csv(BOOT_RAW_CSV).replace([np.inf, -np.inf], np.nan)
    boot_summary = pd.read_csv(BOOT_SUMMARY_CSV).replace([np.inf, -np.inf], np.nan).iloc[0]
    top10 = pd.read_csv(TOP10_CSV).replace([np.inf, -np.inf], np.nan)

    for col in ["Dose_Total", "Dose_Total_area", "LL_Ratio_w", "AreaWeight_Sum", "Pixel_Count"]:
        event[col] = pd.to_numeric(event[col], errors="coerce")
    for col in ["threshold", "delta_aic_linear_minus_piecewise", "delta_bic_linear_minus_piecewise"]:
        threshold[col] = pd.to_numeric(threshold[col], errors="coerce")
    for col in ["threshold", "delta_aic", "slope_change"]:
        boot_raw[col] = pd.to_numeric(boot_raw[col], errors="coerce")

    return event, corr, overlap, threshold, boot_raw, boot_summary, top10


def draw_panel_a(ax: plt.Axes, event: pd.DataFrame, corr: pd.DataFrame, overlap: pd.DataFrame) -> pd.DataFrame:
    plot_df = event[["Event_ID", "Dose_Total", "Dose_Total_area", "AreaWeight_Sum", "Pixel_Count"]].dropna().copy()
    ax.set_facecolor(PANEL_BG)
    sizes = 5.0 + 18.0 * np.sqrt(plot_df["AreaWeight_Sum"].clip(lower=0) / plot_df["AreaWeight_Sum"].quantile(0.95))
    sizes = np.clip(sizes, 5, 24)
    ax.scatter(plot_df["Dose_Total"], plot_df["Dose_Total_area"], s=sizes, color=NEUTRAL_MID, alpha=0.22, linewidths=0, rasterized=True)
    coef = np.polyfit(plot_df["Dose_Total"], plot_df["Dose_Total_area"], deg=1)
    x_grid = np.linspace(plot_df["Dose_Total"].min(), plot_df["Dose_Total"].max(), 200)
    ax.plot(x_grid, coef[0] * x_grid + coef[1], color=AREA_DARK, lw=1.3)
    ax.set_xlabel("Original total MYD dose")
    ax.set_ylabel("Area-weighted total MYD dose")
    ax.grid(color="0.88", lw=0.35)

    threshold_row = corr.loc[corr["scope"] == "threshold_sample"].iloc[0]
    overlap_row = overlap.iloc[0]
    ax.text(
        0.04,
        0.96,
        f"n={int(threshold_row['n'])}\nPearson r={threshold_row['pearson_Dose_Total_vs_area']:.3f}\n"
        f"Spearman r={threshold_row['spearman_Dose_Total_vs_area']:.3f}\nTop-quartile agreement={overlap_row['agreement_fraction']:.2%}",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=5.5,
        color=NEUTRAL_DARK,
        bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="0.78", lw=0.35, alpha=0.92),
    )
    panel_title(ax, "a", "Dose concordance")
    return plot_df


def draw_panel_b(ax: plt.Axes, threshold: pd.DataFrame) -> None:
    plot_df = threshold.copy()
    labels = {"Dose_Total": "Original dose", "Dose_Total_area": "Area-weighted dose"}
    colors = {"Dose_Total": MAIN_COLOR, "Dose_Total_area": AREA_COLOR}
    y = np.arange(len(plot_df))[::-1]
    ax.set_facecolor(PANEL_BG)
    ax.axvline(0, color="0.55", lw=0.7)
    ax.axvline(2, color="0.60", lw=0.7, ls="--")
    ax.barh(y + 0.13, plot_df["delta_aic_linear_minus_piecewise"], height=0.23, color=[colors[v] for v in plot_df["x_col"]], alpha=0.82, label="Delta AIC")
    ax.barh(y - 0.13, plot_df["delta_bic_linear_minus_piecewise"], height=0.23, color=[colors[v] for v in plot_df["x_col"]], alpha=0.42, label="Delta BIC")
    for yi, row in zip(y, plot_df.itertuples(index=False)):
        ax.text(
            max(row.delta_aic_linear_minus_piecewise, row.delta_bic_linear_minus_piecewise) + 0.25,
            yi,
            f"breakpoint {row.threshold:.2f}",
            ha="left",
            va="center",
            fontsize=5.4,
            color=NEUTRAL_DARK,
        )
    ax.set_yticks(y)
    ax.set_yticklabels([labels[v] for v in plot_df["x_col"]])
    ax.set_xlabel("Delta IC = IC_linear - IC_piecewise")
    ax.set_xlim(-0.5, max(10, float(plot_df["delta_aic_linear_minus_piecewise"].max()) + 2.6))
    ax.grid(axis="x", color="0.88", lw=0.35)
    ax.tick_params(axis="y", length=0)
    ax.legend(loc="lower right", handlelength=1.1)
    panel_title(ax, "b", "Global LL breakpoint support")


def draw_panel_c(ax: plt.Axes, boot_raw: pd.DataFrame, boot_summary: pd.Series) -> None:
    values = boot_raw["threshold"].dropna().to_numpy(dtype=float)
    q025 = float(boot_summary["threshold_q025"])
    q975 = float(boot_summary["threshold_q975"])
    median = float(boot_summary["threshold_median"])
    ax.set_facecolor(PANEL_BG)
    ax.hist(values, bins=28, color="#A9C4D7", edgecolor="white", linewidth=0.45)
    ax.axvspan(q025, q975, color=AREA_COLOR, alpha=0.13, lw=0)
    ax.axvline(median, color=AREA_DARK, lw=1.15)
    ax.set_xlabel("Area-weighted-dose breakpoint")
    ax.set_ylabel("Bootstrap frequency")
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
    panel_title(ax, "c", "Area-weighted-dose bootstrap")


def draw_panel_d(ax: plt.Axes, top10: pd.DataFrame) -> None:
    plot_df = top10.copy()
    plot_df["Event_Label"] = plot_df["Event_ID"].astype(int).astype(str)
    y = np.arange(len(plot_df))[::-1]
    ax.set_facecolor(PANEL_BG)
    for yi, row in zip(y, plot_df.itertuples(index=False)):
        color = MAIN_COLOR if bool(row.in_top10_Dose_Total) and bool(row.in_top10_Dose_Total_area) else AREA_COLOR
        ax.plot([row.rank_Dose_Total, row.rank_Dose_Total_area], [yi, yi], color="0.70", lw=0.8, zorder=1)
        ax.scatter(row.rank_Dose_Total, yi, s=24, color=MAIN_COLOR, edgecolor="white", linewidth=0.45, zorder=3)
        ax.scatter(row.rank_Dose_Total_area, yi, s=24, color=color, edgecolor="white", linewidth=0.45, zorder=3)
    ax.invert_xaxis()
    ax.set_yticks(y)
    ax.set_yticklabels(plot_df["Event_Label"])
    ax.set_xlabel("Rank among highest-dose events")
    ax.set_ylabel("Event ID")
    ax.set_xlim(15.8, 0.2)
    ax.grid(axis="x", color="0.88", lw=0.35)
    handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor=MAIN_COLOR, markeredgecolor="white", markersize=4.5, label="Original dose rank"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=AREA_COLOR, markeredgecolor="white", markersize=4.5, label="Area-weighted rank"),
    ]
    ax.legend(handles=handles, loc="upper left", handlelength=0.8)
    panel_title(ax, "d", "Top-ranked event comparison")


def export_source_data(
    event_source: pd.DataFrame,
    threshold: pd.DataFrame,
    boot_raw: pd.DataFrame,
    top10: pd.DataFrame,
    corr: pd.DataFrame,
    overlap: pd.DataFrame,
) -> None:
    event_source.to_csv(SOURCE_EVENTS, index=False)
    threshold.to_csv(SOURCE_RESULTS, index=False)
    boot_raw.to_csv(SOURCE_BOOT, index=False)
    top10.to_csv(SOURCE_TOP10, index=False)
    pd.concat(
        [
            corr.assign(source_table="dose_correlations"),
            overlap.assign(source_table="high_dose_overlap"),
        ],
        ignore_index=True,
        sort=False,
    ).to_csv(SOURCE_SUMMARY, index=False)


def build_figure() -> plt.Figure:
    configure_style()
    event, corr, overlap, threshold, boot_raw, boot_summary, top10 = load_inputs()
    fig = plt.figure(figsize=(mm_to_in(183), mm_to_in(132)), dpi=600)
    grid = fig.add_gridspec(2, 2, left=0.080, right=0.980, top=0.950, bottom=0.095, hspace=0.36, wspace=0.31)
    ax_a = fig.add_subplot(grid[0, 0])
    ax_b = fig.add_subplot(grid[0, 1])
    ax_c = fig.add_subplot(grid[1, 0])
    ax_d = fig.add_subplot(grid[1, 1])

    event_source = draw_panel_a(ax_a, event, corr, overlap)
    draw_panel_b(ax_b, threshold)
    draw_panel_c(ax_c, boot_raw, boot_summary)
    draw_panel_d(ax_d, top10)
    export_source_data(event_source, threshold, boot_raw, top10, corr, overlap)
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
    print(f"Saved {SOURCE_EVENTS}")
    print(f"Saved {SOURCE_RESULTS}")
    print(f"Saved {SOURCE_BOOT}")
    print(f"Saved {SOURCE_TOP10}")
    print(f"Saved {SOURCE_SUMMARY}")


if __name__ == "__main__":
    main()
