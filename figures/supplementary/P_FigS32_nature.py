"""
Figure S32: Event-cluster and event-zone dependency robustness.

Panel map:
  a. Event-cluster bootstrap breakpoint distributions for humid and semi-arid zones.
  b. Cluster-bootstrap support summaries by moisture zone.
  c. Pooled GEE cluster-robust coefficients.
  d. Paired split-event semi-arid minus humid differences.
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

BOOT_RAW_CSV = DIAG_DIR / "C5_zone_threshold_cluster_bootstrap_raw.csv"
BOOT_SUMMARY_CSV = DIAG_DIR / "C5_zone_threshold_cluster_bootstrap_summary.csv"
REFERENCE_CSV = DIAG_DIR / "C5_zone_threshold_reference_minpix5.csv"
GEE_CSV = DIAG_DIR / "C5_pooled_GEE_event_cluster_results.csv"
PAIRED_CSV = DIAG_DIR / "C5_paired_zone_differences_cluster_bootstrap_summary.csv"
SAMPLE_CSV = DIAG_DIR / "C5_event_zone_cluster_sample_summary.csv"

OUT_BASE = OUT_DIR / "FigureS32_event_cluster_zone_dependency_robustness_Nature"
SOURCE_BOOT_RAW = OUT_DIR / "FigureS32_event_cluster_bootstrap_raw.csv"
SOURCE_BOOT_SUMMARY = OUT_DIR / "FigureS32_event_cluster_bootstrap_summary.csv"
SOURCE_GEE = OUT_DIR / "FigureS32_event_cluster_GEE_coefficients.csv"
SOURCE_PAIRED = OUT_DIR / "FigureS32_paired_split_event_differences.csv"
SOURCE_SAMPLE = OUT_DIR / "FigureS32_event_cluster_sample_summary.csv"

HUMID_COLOR = "#3F7E98"
HUMID_DARK = "#174F66"
SEMI_COLOR = "#B7763A"
SEMI_DARK = "#7C4A21"
NEUTRAL_DARK = "#272727"
NEUTRAL_MID = "#747474"
PANEL_BG = "#FAFAFA"

ZONE_COLORS = {"humid_mask": HUMID_COLOR, "semi_arid_mask": SEMI_COLOR}
ZONE_DARK = {"humid_mask": HUMID_DARK, "semi_arid_mask": SEMI_DARK}
TERM_LABELS = {
    "Dose_Total": "Dose",
    "semi_arid": "Semi-arid",
    "dose_x_semi_arid": "Dose x semi-arid",
    "hinge_humid": "Humid hinge",
    "hinge_semi_arid": "Semi-arid hinge",
}
METRIC_LABELS = {
    "HH_Ratio_w": "HH ratio",
    "LH_Ratio_w": "LH ratio",
    "LL_Ratio_w": "LL ratio",
    "Unrecovered_Ratio_w": "Unrecovered ratio",
}
DOSE_GROUP_LABELS = {
    "all": "All split events",
    "above_global_main_threshold": "Above global breakpoint",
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
            "xtick.labelsize": 5.55,
            "ytick.labelsize": 5.55,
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


def load_inputs() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    boot_raw = pd.read_csv(BOOT_RAW_CSV).replace([np.inf, -np.inf], np.nan)
    boot_summary = pd.read_csv(BOOT_SUMMARY_CSV).replace([np.inf, -np.inf], np.nan)
    reference = pd.read_csv(REFERENCE_CSV).replace([np.inf, -np.inf], np.nan)
    gee = pd.read_csv(GEE_CSV).replace([np.inf, -np.inf], np.nan)
    paired = pd.read_csv(PAIRED_CSV).replace([np.inf, -np.inf], np.nan)
    sample = pd.read_csv(SAMPLE_CSV).replace([np.inf, -np.inf], np.nan)

    for df in [boot_raw, boot_summary, reference]:
        for col in ["threshold", "threshold_median", "threshold_q025", "threshold_q975", "delta_aic_median", "share_delta_aic_gt_2", "share_delta_bic_gt_0"]:
            if col in df:
                df[col] = pd.to_numeric(df[col], errors="coerce")
    for col in ["coef", "ci_low", "ci_high", "p_value"]:
        gee[col] = pd.to_numeric(gee[col], errors="coerce")
    for col in ["observed_mean_semi_minus_humid", "mean_diff_q025", "mean_diff_q975", "n_paired_events", "share_boot_mean_gt_0"]:
        paired[col] = pd.to_numeric(paired[col], errors="coerce")
    return boot_raw, boot_summary, reference, gee, paired, sample


def draw_panel_a(ax: plt.Axes, boot_raw: pd.DataFrame, boot_summary: pd.DataFrame, sample: pd.DataFrame) -> None:
    ax.set_facecolor(PANEL_BG)
    bins = np.linspace(6.2, 11.4, 30)
    for group, label in [("humid_mask", "Humid"), ("semi_arid_mask", "Semi-arid")]:
        sub = boot_raw[boot_raw["group"] == group]
        color = ZONE_COLORS[group]
        dark = ZONE_DARK[group]
        ax.hist(sub["threshold"].dropna(), bins=bins, density=True, color=color, alpha=0.28, edgecolor="white", linewidth=0.35)
        med = float(boot_summary.loc[boot_summary["group"] == group, "threshold_median"].iloc[0])
        ax.axvline(med, color=dark, lw=1.15, label=f"{label} median")
    ax.set_xlabel("Cluster-bootstrap breakpoint")
    ax.set_ylabel("Density")
    ax.grid(axis="y", color="0.88", lw=0.35)
    sample_all = sample[sample["scope"] == "all_min_pixel_event_zones"].iloc[0]
    ax.text(
        0.04,
        0.96,
        f"{int(sample_all['n_event_zone_rows'])} event-zone rows\n{int(sample_all['n_unique_events'])} unique events\n"
        f"{int(sample_all['n_split_events_with_both_zones'])} split events",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=5.4,
        color=NEUTRAL_DARK,
    )
    ax.legend(loc="upper right", handlelength=1.2)
    panel_title(ax, "a", "Event-cluster breakpoint distributions")


def draw_panel_b(ax: plt.Axes, boot_summary: pd.DataFrame, reference: pd.DataFrame) -> None:
    plot_df = boot_summary.copy()
    plot_df = plot_df.merge(reference[["group", "threshold", "delta_aic_linear_minus_piecewise"]], on="group", how="left", suffixes=("", "_reference"))
    y = np.arange(len(plot_df))[::-1]
    ax.set_facecolor(PANEL_BG)
    ax.axvline(0, color="0.55", lw=0.7)
    support_lines = []
    for yi, row in zip(y, plot_df.itertuples(index=False)):
        color = ZONE_COLORS[row.group]
        ax.plot([row.delta_aic_q025, row.delta_aic_q975], [yi, yi], color=color, lw=1.4)
        ax.scatter(row.delta_aic_median, yi, s=38, color=color, edgecolor="white", linewidth=0.55, zorder=3)
        zone_label = "Humid" if row.group == "humid_mask" else "Semi-arid"
        support_lines.append(f"{zone_label}: AIC>2 {row.share_delta_aic_gt_2:.0%}; BIC>0 {row.share_delta_bic_gt_0:.0%}")
    ax.set_yticks(y)
    ax.set_yticklabels(plot_df["zone_label"])
    ax.set_xlabel("Cluster-bootstrap Delta AIC")
    ax.set_xlim(min(-2.5, float(plot_df["delta_aic_q025"].min()) - 1), max(48, float(plot_df["delta_aic_q975"].max()) + 13))
    ax.grid(axis="x", color="0.88", lw=0.35)
    ax.tick_params(axis="y", length=0)
    ax.text(
        0.98,
        0.07,
        "\n".join(support_lines),
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=5.25,
        color=NEUTRAL_DARK,
        bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="0.85", lw=0.3, alpha=0.88),
    )
    panel_title(ax, "b", "Cluster-bootstrap model support")


def draw_panel_c(ax: plt.Axes, gee: pd.DataFrame) -> None:
    plot_df = gee[(gee["response"] == "LL_Ratio_w") & (gee["term"].isin(TERM_LABELS))].copy()
    plot_df["label"] = plot_df["term"].map(TERM_LABELS)
    plot_df["order"] = plot_df["term"].map({term: i for i, term in enumerate(TERM_LABELS)})
    plot_df = plot_df.sort_values("order")
    y = np.arange(len(plot_df))[::-1]
    ax.set_facecolor(PANEL_BG)
    ax.axvline(0, color="0.55", lw=0.75, ls="--")
    for yi, row in zip(y, plot_df.itertuples(index=False)):
        color = SEMI_COLOR if "semi" in row.term else HUMID_COLOR
        ax.plot([row.ci_low, row.ci_high], [yi, yi], color=color, lw=1.3)
        ax.scatter(row.coef, yi, s=30, color=color, edgecolor="white", linewidth=0.55, zorder=3)
        p_text = "P < 0.001" if row.p_value < 0.001 else f"P = {row.p_value:.3f}"
        ax.text(row.ci_high + 0.16, yi, p_text, ha="left", va="center", fontsize=5.1, color=NEUTRAL_DARK)
    ax.set_yticks(y)
    ax.set_yticklabels(plot_df["label"])
    ax.set_xlabel("GEE coefficient, cluster-robust interval")
    ax.set_xlim(min(-1.1, float(plot_df["ci_low"].min()) - 0.25), max(7.2, float(plot_df["ci_high"].max()) + 0.8))
    ax.grid(axis="x", color="0.88", lw=0.35)
    ax.tick_params(axis="y", length=0)
    panel_title(ax, "c", "Pooled GEE with Event_ID clusters")


def draw_panel_d(ax: plt.Axes, paired: pd.DataFrame) -> None:
    plot_df = paired[
        paired["metric"].isin(["HH_Ratio_w", "LH_Ratio_w", "LL_Ratio_w", "Unrecovered_Ratio_w"])
        & paired["dose_group"].isin(["all", "above_global_main_threshold"])
    ].copy()
    plot_df["metric_label"] = plot_df["metric"].map(METRIC_LABELS)
    plot_df["dose_label"] = plot_df["dose_group"].map(DOSE_GROUP_LABELS)
    metric_order = ["HH_Ratio_w", "LH_Ratio_w", "LL_Ratio_w", "Unrecovered_Ratio_w"]
    rows = []
    for metric in metric_order:
        for dose_group in ["all", "above_global_main_threshold"]:
            match = plot_df[(plot_df["metric"] == metric) & (plot_df["dose_group"] == dose_group)]
            if not match.empty:
                rows.append(match.iloc[0])
    plot_df = pd.DataFrame(rows)
    y = np.arange(len(plot_df))[::-1]
    ax.set_facecolor(PANEL_BG)
    ax.axvline(0, color="0.55", lw=0.75, ls="--")
    for yi, row in zip(y, plot_df.itertuples(index=False)):
        color = SEMI_COLOR if row.dose_group == "above_global_main_threshold" else NEUTRAL_MID
        ax.plot([row.mean_diff_q025, row.mean_diff_q975], [yi, yi], color=color, lw=1.25)
        ax.scatter(row.observed_mean_semi_minus_humid, yi, s=28, color=color, edgecolor="white", linewidth=0.55, zorder=3)
    labels = [f"{row.metric_label}\n{row.dose_label}, n={int(row.n_paired_events)}" for row in plot_df.itertuples(index=False)]
    ax.set_yticks(y)
    ax.set_yticklabels(labels)
    ax.set_xlabel("Semi-arid minus humid event-paired difference")
    ax.set_xlim(-0.12, 0.13)
    ax.grid(axis="x", color="0.88", lw=0.35)
    ax.tick_params(axis="y", length=0)
    handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor=NEUTRAL_MID, markeredgecolor="white", markersize=4.5, label="All split events"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=SEMI_COLOR, markeredgecolor="white", markersize=4.5, label="Above global breakpoint"),
    ]
    ax.legend(handles=handles, loc="lower right", handlelength=0.8)
    panel_title(ax, "d", "Paired split-event zone differences")


def export_source_data(
    boot_raw: pd.DataFrame,
    boot_summary: pd.DataFrame,
    gee: pd.DataFrame,
    paired: pd.DataFrame,
    sample: pd.DataFrame,
) -> None:
    boot_raw.to_csv(SOURCE_BOOT_RAW, index=False)
    boot_summary.to_csv(SOURCE_BOOT_SUMMARY, index=False)
    gee.to_csv(SOURCE_GEE, index=False)
    paired.to_csv(SOURCE_PAIRED, index=False)
    sample.to_csv(SOURCE_SAMPLE, index=False)


def build_figure() -> plt.Figure:
    configure_style()
    boot_raw, boot_summary, reference, gee, paired, sample = load_inputs()
    fig = plt.figure(figsize=(mm_to_in(183), mm_to_in(150)), dpi=600)
    grid = fig.add_gridspec(2, 2, left=0.105, right=0.980, top=0.950, bottom=0.090, hspace=0.38, wspace=0.40)
    ax_a = fig.add_subplot(grid[0, 0])
    ax_b = fig.add_subplot(grid[0, 1])
    ax_c = fig.add_subplot(grid[1, 0])
    ax_d = fig.add_subplot(grid[1, 1])

    draw_panel_a(ax_a, boot_raw, boot_summary, sample)
    draw_panel_b(ax_b, boot_summary, reference)
    draw_panel_c(ax_c, gee)
    draw_panel_d(ax_d, paired)
    export_source_data(boot_raw, boot_summary, gee, paired, sample)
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
    print(f"Saved {SOURCE_BOOT_RAW}")
    print(f"Saved {SOURCE_BOOT_SUMMARY}")
    print(f"Saved {SOURCE_GEE}")
    print(f"Saved {SOURCE_PAIRED}")
    print(f"Saved {SOURCE_SAMPLE}")


if __name__ == "__main__":
    main()
