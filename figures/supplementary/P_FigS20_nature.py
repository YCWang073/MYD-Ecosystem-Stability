"""
Figure S20: High-dose tail leverage and leave-top-k robustness.

Panel map:
  a. Event-level dose-LL relation with high-dose and large-area events highlighted.
  b. Top-k concentration among above-threshold events.
  c. Threshold estimates after removing top-k events.
  d. Information-criterion support after removing top-k events.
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

EVENT_DOSE_CSV = (
    ROOT
    / "res"
    / "selected_scheme_runs"
    / "B_lag18_rec0p0_stable3_ecom0p05_mindur6_event_level_global_quadrant_with_dose.csv"
)
MAIN_RESULT_CSV = ROOT / "res" / "threshold_detection" / "B_main_threshold_result.csv"
DOMINANCE_CSV = ROOT / "res" / "threshold_detection_diagnostics" / "check3_high_dose_dominance_summary.csv"
LEAVE_TOPK_CSV = ROOT / "res" / "threshold_detection_diagnostics" / "check3_leave_topk_sensitivity.csv"
EFFECTIVE_N_CSV = ROOT / "res" / "threshold_detection_diagnostics" / "check3_high_dose_effective_n.csv"

OUT_BASE = OUT_DIR / "FigureS20_high_dose_tail_leave_topk_Nature"
SOURCE_EVENTS = OUT_DIR / "FigureS20_high_dose_event_values.csv"
SOURCE_TOP_EVENTS = OUT_DIR / "FigureS20_high_dose_top_events.csv"
SOURCE_DOMINANCE = OUT_DIR / "FigureS20_high_dose_dominance.csv"
SOURCE_LEAVE_TOPK = OUT_DIR / "FigureS20_leave_topk_sensitivity.csv"
SOURCE_SUMMARY = OUT_DIR / "FigureS20_high_dose_tail_summary.csv"

MIN_PIXEL_COUNT = 5

BELOW_COLOR = "#B9C2CE"
ABOVE_COLOR = "#B64B4B"
DOSE_COLOR = "#7A6E9A"
AREA_COLOR = "#4F78A8"
LL_COLOR = "#2F806F"
NEUTRAL_DARK = "#282828"
NEUTRAL_MID = "#707070"
PANEL_BG = "#FAFAFA"
THRESHOLD_COLOR = "#7F2F2F"

RANK_LABELS = {
    "I_sum_abs": "ranked by dose",
    "Dose_Total": "ranked by dose",
    "AreaWeight_Sum": "ranked by area",
    "LL_weighted_contribution": "ranked by LL contribution",
}

SHARE_LABELS = {
    "topk_Isum_share": "Dose share",
    "topk_area_share": "Area share",
    "topk_LL_contribution_share": "LL contribution share",
}

SHARE_COLORS = {
    "topk_Isum_share": DOSE_COLOR,
    "topk_area_share": AREA_COLOR,
    "topk_LL_contribution_share": LL_COLOR,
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


def percent_formatter(value: float, _pos: int) -> str:
    return f"{value * 100:.0f}%"


def load_inputs() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame, float]:
    event = pd.read_csv(EVENT_DOSE_CSV).replace([np.inf, -np.inf], np.nan)
    if "Dose_Total" not in event.columns:
        event["Dose_Total"] = np.log1p(pd.to_numeric(event["I_sum_abs"], errors="coerce"))

    required = [
        "Event_ID",
        "Dose_Total",
        "LL_Ratio_w",
        "AreaWeight_Sum",
        "Pixel_Count",
        "I_sum_abs",
        "Max_Area_km2",
        "Duration_Months",
    ]
    missing = [col for col in required if col not in event.columns]
    if missing:
        raise ValueError(f"Event-dose table missing required columns: {missing}")
    for col in required:
        event[col] = pd.to_numeric(event[col], errors="coerce")
    event = event[
        (event["Pixel_Count"] >= MIN_PIXEL_COUNT)
        & event["Dose_Total"].notna()
        & event["LL_Ratio_w"].notna()
        & event["AreaWeight_Sum"].notna()
        & event["I_sum_abs"].notna()
    ].copy()
    event["LL_weighted_contribution"] = event["LL_Ratio_w"] * event["AreaWeight_Sum"]
    event["rank_I_sum_abs"] = event["I_sum_abs"].rank(ascending=False, method="first")
    event["rank_area"] = event["AreaWeight_Sum"].rank(ascending=False, method="first")
    event["rank_LL_contribution"] = event["LL_weighted_contribution"].rank(ascending=False, method="first")

    threshold = float(pd.read_csv(MAIN_RESULT_CSV).iloc[0]["threshold"])
    event["Above_Threshold"] = event["Dose_Total"] > threshold

    dominance = pd.read_csv(DOMINANCE_CSV).replace([np.inf, -np.inf], np.nan)
    leave_topk = pd.read_csv(LEAVE_TOPK_CSV).replace([np.inf, -np.inf], np.nan)
    effective_n = pd.read_csv(EFFECTIVE_N_CSV).replace([np.inf, -np.inf], np.nan)
    return event, dominance, leave_topk, effective_n, threshold


def clean_leave_topk(leave_topk: pd.DataFrame) -> pd.DataFrame:
    numeric_cols = [
        "top_k_removed",
        "n",
        "threshold",
        "delta_aic",
        "delta_bic",
        "slope_before",
        "slope_after",
        "p_slope_change",
    ]
    for col in numeric_cols:
        leave_topk[col] = pd.to_numeric(leave_topk[col], errors="coerce")

    baseline = leave_topk[leave_topk["removed_by"] == "none"].head(1).copy()
    rows = []
    for removed_by in ["AreaWeight_Sum", "I_sum_abs"]:
        base = baseline.copy()
        base["removed_by"] = removed_by
        base["removed_label"] = RANK_LABELS[removed_by]
        base["removed_event_ids"] = ""
        rows.append(base)
        sub = leave_topk[leave_topk["removed_by"] == removed_by].copy()
        sub["removed_label"] = RANK_LABELS[removed_by]
        rows.append(sub)
    out = pd.concat(rows, ignore_index=True)
    out = out.sort_values(["removed_by", "top_k_removed"]).reset_index(drop=True)
    return out


def source_tables(
    event: pd.DataFrame,
    dominance: pd.DataFrame,
    leave_topk: pd.DataFrame,
    effective_n: pd.DataFrame,
    threshold: float,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    high = event[event["Above_Threshold"]].copy()
    top_event_ids = set()
    for col in ["rank_I_sum_abs", "rank_area", "rank_LL_contribution"]:
        top_event_ids.update(high.loc[high[col] <= 20, "Event_ID"].astype(int).tolist())
    top_events = event[event["Event_ID"].astype(int).isin(top_event_ids)].copy()
    top_events = top_events.sort_values(["Above_Threshold", "Dose_Total"], ascending=[False, False])

    dominance = dominance.copy()
    for col in ["top_k", "n_above", "topk_area_share", "topk_LL_contribution_share", "topk_Isum_share"]:
        dominance[col] = pd.to_numeric(dominance[col], errors="coerce")
    leave_clean = clean_leave_topk(leave_topk)

    baseline = leave_clean[(leave_clean["top_k_removed"] == 0) & (leave_clean["removed_by"] == "AreaWeight_Sum")].iloc[0]
    dose10 = leave_clean[(leave_clean["top_k_removed"] == 10) & (leave_clean["removed_by"] == "I_sum_abs")].iloc[0]
    area10 = leave_clean[(leave_clean["top_k_removed"] == 10) & (leave_clean["removed_by"] == "AreaWeight_Sum")].iloc[0]
    summary = pd.DataFrame(
        [
            {
                "n_events": int(len(event)),
                "n_above_threshold": int(event["Above_Threshold"].sum()),
                "threshold": threshold,
                "area_weight_effective_n_above": float(effective_n["area_weight_effective_n"].iloc[0]),
                "area_weight_hhi_above": float(effective_n["area_weight_hhi"].iloc[0]),
                "baseline_delta_aic": float(baseline["delta_aic"]),
                "baseline_delta_bic": float(baseline["delta_bic"]),
                "baseline_p_slope_change": float(baseline["p_slope_change"]),
                "leave_top10_area_threshold": float(area10["threshold"]),
                "leave_top10_area_delta_aic": float(area10["delta_aic"]),
                "leave_top10_area_p_slope_change": float(area10["p_slope_change"]),
                "leave_top10_dose_threshold": float(dose10["threshold"]),
                "leave_top10_dose_delta_aic": float(dose10["delta_aic"]),
                "leave_top10_dose_p_slope_change": float(dose10["p_slope_change"]),
            }
        ]
    )

    event.to_csv(SOURCE_EVENTS, index=False)
    top_events.to_csv(SOURCE_TOP_EVENTS, index=False)
    dominance.to_csv(SOURCE_DOMINANCE, index=False)
    leave_clean.to_csv(SOURCE_LEAVE_TOPK, index=False)
    summary.to_csv(SOURCE_SUMMARY, index=False)
    return leave_clean, summary


def style_axis(ax: plt.Axes) -> None:
    ax.set_facecolor(PANEL_BG)
    ax.grid(axis="y", color="white", linewidth=0.8)
    ax.grid(axis="x", color="white", linewidth=0.45, alpha=0.8)
    ax.tick_params(length=2.5, width=0.45, color="#444444")


def draw_panel_a(ax: plt.Axes, event: pd.DataFrame, threshold: float) -> None:
    size = 5.5 + 44.0 * np.sqrt(event["AreaWeight_Sum"] / event["AreaWeight_Sum"].max())
    colors = np.where(event["Above_Threshold"], ABOVE_COLOR, BELOW_COLOR)
    ax.scatter(
        event["Dose_Total"],
        event["LL_Ratio_w"],
        s=size,
        color=colors,
        alpha=0.28,
        linewidth=0,
        rasterized=True,
        zorder=1,
    )
    high = event[event["Above_Threshold"]].copy()
    top_dose = high[high["rank_I_sum_abs"] <= 5]
    top_area = high[high["rank_area"] <= 5]
    ax.scatter(
        top_area["Dose_Total"],
        top_area["LL_Ratio_w"],
        s=55,
        marker="s",
        facecolor="none",
        edgecolor=AREA_COLOR,
        linewidth=0.95,
        zorder=4,
    )
    ax.scatter(
        top_dose["Dose_Total"],
        top_dose["LL_Ratio_w"],
        s=62,
        marker="D",
        facecolor="none",
        edgecolor=DOSE_COLOR,
        linewidth=1.0,
        zorder=5,
    )

    offsets = {
        310: (0.05, 0.035),
        15: (0.05, -0.060),
        261: (0.05, -0.050),
        488: (0.07, -0.025),
        676: (0.05, 0.070),
    }
    for row in top_dose.itertuples(index=False):
        dx, dy = offsets.get(int(row.Event_ID), (0.05, 0.03))
        ax.text(
            row.Dose_Total + dx,
            row.LL_Ratio_w + dy,
            f"E{int(row.Event_ID)}",
            fontsize=5.0,
            color=DOSE_COLOR,
            ha="left",
            va="center",
        )

    ax.axvline(threshold, color=THRESHOLD_COLOR, lw=0.9, ls="--", zorder=3)
    ax.text(
        threshold,
        0.94,
        f"T={threshold:.2f}",
        ha="center",
        va="top",
        fontsize=5.4,
        color=THRESHOLD_COLOR,
        bbox=dict(boxstyle="round,pad=0.14", fc="white", ec=THRESHOLD_COLOR, lw=0.45, alpha=0.90),
        zorder=6,
    )
    ax.set_xlim(4.1, 14.35)
    ax.set_ylim(-0.03, 0.99)
    ax.set_xlabel(r"MYD total dose, $\log(1+\Sigma |SPEI_{12}|)$")
    ax.set_ylabel("LL ratio")
    ax.yaxis.set_major_formatter(FuncFormatter(percent_formatter))
    handles = [
        Patch(facecolor=BELOW_COLOR, edgecolor="none", alpha=0.55, label="Below T"),
        Patch(facecolor=ABOVE_COLOR, edgecolor="none", alpha=0.55, label="Above T"),
        Line2D([0], [0], marker="D", color="none", markerfacecolor="none", markeredgecolor=DOSE_COLOR, markersize=4.8, label="Top 5 dose"),
        Line2D([0], [0], marker="s", color="none", markerfacecolor="none", markeredgecolor=AREA_COLOR, markersize=4.8, label="Top 5 area"),
    ]
    ax.legend(handles=handles, loc="upper right", handlelength=1.0, borderaxespad=0.25)
    panel_title(ax, "a", "High-dose events in dose-response space")


def draw_panel_b(ax: plt.Axes, dominance: pd.DataFrame, summary: pd.DataFrame) -> None:
    plot_df = dominance[dominance["rank_by"].isin(["I_sum_abs", "AreaWeight_Sum"])].copy()
    plot_df = plot_df[plot_df["top_k"].isin([1, 3, 5, 10, 20])]
    linestyles = {"I_sum_abs": "-", "AreaWeight_Sum": "--"}
    markers = {"I_sum_abs": "o", "AreaWeight_Sum": "s"}

    for rank_by in ["I_sum_abs", "AreaWeight_Sum"]:
        sub = plot_df[plot_df["rank_by"] == rank_by].sort_values("top_k")
        for share_col in ["topk_Isum_share", "topk_area_share", "topk_LL_contribution_share"]:
            ax.plot(
                sub["top_k"],
                sub[share_col],
                color=SHARE_COLORS[share_col],
                lw=1.25,
                ls=linestyles[rank_by],
                marker=markers[rank_by],
                ms=3.2,
                mfc="white",
                mec=SHARE_COLORS[share_col],
                mew=0.75,
                zorder=3,
            )

    ax.set_xscale("log")
    ax.set_xticks([1, 3, 5, 10, 20])
    ax.set_xticklabels(["1", "3", "5", "10", "20"])
    ax.set_xlim(0.85, 23)
    ax.set_ylim(0, 0.86)
    ax.set_xlabel("Top-k above-threshold events")
    ax.set_ylabel("Cumulative share")
    ax.yaxis.set_major_formatter(FuncFormatter(percent_formatter))
    ax.text(
        0.04,
        0.95,
        f"Above-threshold effective n={summary.loc[0, 'area_weight_effective_n_above']:.1f}\nsolid=dose rank; dashed=area rank",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=5.3,
        color=NEUTRAL_DARK,
        linespacing=1.15,
    )
    share_handles = [Line2D([0], [0], color=color, lw=1.4, label=label) for col, label in SHARE_LABELS.items() for color in [SHARE_COLORS[col]]]
    ax.legend(handles=share_handles, loc="lower right", handlelength=1.4, borderaxespad=0.25)
    panel_title(ax, "b", "Top-k concentration in the high-dose tail")


def draw_panel_c(ax: plt.Axes, leave_topk: pd.DataFrame, threshold: float) -> None:
    colors = {"AreaWeight_Sum": AREA_COLOR, "I_sum_abs": DOSE_COLOR}
    markers = {"AreaWeight_Sum": "s", "I_sum_abs": "D"}
    for removed_by in ["AreaWeight_Sum", "I_sum_abs"]:
        sub = leave_topk[leave_topk["removed_by"] == removed_by].sort_values("top_k_removed")
        ax.plot(
            sub["top_k_removed"],
            sub["threshold"],
            color=colors[removed_by],
            lw=1.45,
            marker=markers[removed_by],
            ms=4.0,
            mfc="white",
            mec=colors[removed_by],
            mew=0.8,
            label=RANK_LABELS[removed_by],
            zorder=4,
        )
    ax.axhline(threshold, color=THRESHOLD_COLOR, lw=0.85, ls="--", zorder=2)
    ax.text(10.2, threshold + 0.012, "full data", ha="right", va="bottom", fontsize=5.2, color=THRESHOLD_COLOR)
    ax.set_xticks([0, 1, 3, 5, 10])
    ax.set_xlim(-0.4, 10.5)
    ax.set_ylim(7.52, 7.93)
    ax.set_xlabel("Top-k events removed")
    ax.set_ylabel("Estimated threshold")
    ax.legend(loc="lower right", handlelength=1.5, borderaxespad=0.25)
    panel_title(ax, "c", "Threshold stability under leave-top-k")


def draw_panel_d(ax: plt.Axes, leave_topk: pd.DataFrame) -> None:
    colors = {"AreaWeight_Sum": AREA_COLOR, "I_sum_abs": DOSE_COLOR}
    markers = {"AreaWeight_Sum": "s", "I_sum_abs": "D"}
    for removed_by in ["AreaWeight_Sum", "I_sum_abs"]:
        sub = leave_topk[leave_topk["removed_by"] == removed_by].sort_values("top_k_removed")
        ax.plot(
            sub["top_k_removed"],
            sub["delta_aic"],
            color=colors[removed_by],
            lw=1.45,
            marker=markers[removed_by],
            ms=4.0,
            mfc=colors[removed_by],
            mec="white",
            mew=0.55,
            label=RANK_LABELS[removed_by],
            zorder=4,
        )
    ax.axhline(0, color=NEUTRAL_DARK, lw=0.65, zorder=1)
    ax.axhline(2, color=NEUTRAL_MID, lw=0.7, ls="--", zorder=1)
    ax.axhline(10, color=NEUTRAL_MID, lw=0.7, ls=":", zorder=1)
    ax.text(10.25, 2, "2", ha="right", va="bottom", fontsize=5.1, color=NEUTRAL_MID)
    ax.text(10.25, 10, "10", ha="right", va="bottom", fontsize=5.1, color=NEUTRAL_MID)
    ax.text(
        0.04,
        0.07,
        "slope-change p<0.05\nfor all leave-top-k runs",
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=5.3,
        color=NEUTRAL_DARK,
        linespacing=1.12,
    )
    ax.set_xticks([0, 1, 3, 5, 10])
    ax.set_xlim(-0.4, 10.5)
    ax.set_ylim(-3.0, 11.4)
    ax.set_xlabel("Top-k events removed")
    ax.set_ylabel("Delta AIC: linear - piecewise")
    ax.legend(loc="upper right", handlelength=1.5, borderaxespad=0.25)
    panel_title(ax, "d", "Model support after removing extremes")


def save_figure(fig: plt.Figure) -> None:
    fig.savefig(f"{OUT_BASE}.svg", bbox_inches="tight")
    fig.savefig(f"{OUT_BASE}.pdf", bbox_inches="tight")
    fig.savefig(f"{OUT_BASE}.png", dpi=600, bbox_inches="tight")
    fig.savefig(f"{OUT_BASE}.tiff", dpi=600, bbox_inches="tight")


def main() -> None:
    configure_style()
    event, dominance, leave_topk_raw, effective_n, threshold = load_inputs()
    leave_topk, summary = source_tables(event, dominance, leave_topk_raw, effective_n, threshold)

    fig = plt.figure(figsize=(mm_to_in(183), mm_to_in(122)))
    gs = fig.add_gridspec(
        2,
        2,
        left=0.075,
        right=0.987,
        bottom=0.090,
        top=0.925,
        wspace=0.28,
        hspace=0.42,
    )
    axes = [fig.add_subplot(gs[i, j]) for i in range(2) for j in range(2)]
    for ax in axes:
        style_axis(ax)

    draw_panel_a(axes[0], event, threshold)
    draw_panel_b(axes[1], dominance, summary)
    draw_panel_c(axes[2], leave_topk, threshold)
    draw_panel_d(axes[3], leave_topk)
    save_figure(fig)
    plt.close(fig)

    print(f"Saved {OUT_BASE}.svg/.pdf/.png/.tiff")
    print(f"n={len(event)}; above={int(event['Above_Threshold'].sum())}")
    print(f"effective n above={summary.loc[0, 'area_weight_effective_n_above']:.2f}")
    print(f"leave top10 dose threshold={summary.loc[0, 'leave_top10_dose_threshold']:.3f}")


if __name__ == "__main__":
    main()
