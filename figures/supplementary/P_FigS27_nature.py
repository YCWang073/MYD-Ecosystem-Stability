"""
Figure S27: Zone-specific multi-response threshold overview.

Panel map:
  a. Threshold-support matrix across responses and moisture zones.
  b. Estimated thresholds for supported piecewise responses.
  c. Direction and significance of slope changes at estimated thresholds.
  d. Supported-response counts by response family.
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
from matplotlib.patches import Patch, Rectangle


warnings.filterwarnings("ignore", category=UserWarning)


ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "res" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

RESULTS_CSV = ROOT / "res" / "threshold_detection_diagnostics" / "check4_event_zone_AI_multi_response_results.csv"

OUT_BASE = OUT_DIR / "FigureS27_zone_specific_multi_response_threshold_Nature"
SOURCE_RESULTS = OUT_DIR / "FigureS27_zone_specific_multi_response_results.csv"
SOURCE_SUMMARY = OUT_DIR / "FigureS27_zone_specific_multi_response_summary.csv"

ZONES = ["humid_mask", "semi_arid_mask"]
ZONE_LABELS = {"humid_mask": "Humid", "semi_arid_mask": "Semi-arid"}
ZONE_COLORS = {"humid_mask": "#3F7E98", "semi_arid_mask": "#B7763A"}
ZONE_DARK = {"humid_mask": "#174F66", "semi_arid_mask": "#7C4A21"}

METRIC_ORDER = [
    "LL_Ratio_w",
    "LH_Ratio_w",
    "HH_Ratio_w",
    "HL_Ratio_w",
    "Loss_abs_wmean",
    "Rt_Resistance_wmean",
    "Rs_Resilience_for_state_wmean",
    "T2_for_state_wmean",
    "Unrecovered_Ratio_w",
]

METRIC_LABELS = {
    "LL_Ratio_w": "LL state",
    "LH_Ratio_w": "LH state",
    "HH_Ratio_w": "HH state",
    "HL_Ratio_w": "HL state",
    "Loss_abs_wmean": "Loss",
    "Rt_Resistance_wmean": "Rt resistance",
    "Rs_Resilience_for_state_wmean": "Rs resilience",
    "T2_for_state_wmean": "Recovery time T2",
    "Unrecovered_Ratio_w": "Unrecovered",
}

METRIC_FAMILY = {
    "LL_Ratio_w": "State fraction",
    "LH_Ratio_w": "State fraction",
    "HH_Ratio_w": "State fraction",
    "HL_Ratio_w": "State fraction",
    "Loss_abs_wmean": "Impact magnitude",
    "Rt_Resistance_wmean": "Stability metric",
    "Rs_Resilience_for_state_wmean": "Stability metric",
    "T2_for_state_wmean": "Recovery outcome",
    "Unrecovered_Ratio_w": "Recovery outcome",
}

FAMILY_ORDER = ["State fraction", "Impact magnitude", "Stability metric", "Recovery outcome"]
FAMILY_COLORS = {
    "State fraction": "#B35C48",
    "Impact magnitude": "#A87C4F",
    "Stability metric": "#4F78A8",
    "Recovery outcome": "#7A6E9A",
}
SUPPORT_COLORS = {"Strong": "#2F806F", "Moderate": "#9AA968", "Weak": "#D8D8D8"}
POS_COLOR = "#2F806F"
NEG_COLOR = "#B35C48"
NEUTRAL_DARK = "#272727"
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


def panel_title(ax: plt.Axes, label: str, title: str, y: float = 1.030) -> None:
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
        0.060,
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


def support_label(row: pd.Series) -> str:
    if bool(row["threshold_supported"]):
        return "Strong" if row["delta_aic_linear_minus_piecewise"] >= 10 else "Moderate"
    return "Weak"


def signed_logp(row: pd.Series) -> float:
    p_value = max(float(row["p_slope_change"]), 1.0e-300)
    return float(np.sign(row["slope_change"]) * -np.log10(p_value))


def load_results() -> pd.DataFrame:
    df = pd.read_csv(RESULTS_CSV).replace([np.inf, -np.inf], np.nan)
    required = [
        "y_col",
        "n",
        "delta_aic_linear_minus_piecewise",
        "delta_bic_linear_minus_piecewise",
        "threshold",
        "linear_slope",
        "linear_p_slope",
        "slope_before",
        "slope_after",
        "slope_change",
        "p_slope_change",
        "group",
        "status",
    ]
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"Zone multi-response table missing columns: {missing}")

    for col in required:
        if col not in ("y_col", "group", "status"):
            df[col] = pd.to_numeric(df[col], errors="coerce")

    df = df[df["group"].isin(ZONES) & df["y_col"].isin(METRIC_ORDER)].copy()
    df["metric_label"] = df["y_col"].map(METRIC_LABELS)
    df["metric_family"] = df["y_col"].map(METRIC_FAMILY)
    df["zone_label"] = df["group"].map(ZONE_LABELS)
    df["threshold_supported"] = (
        (df["delta_aic_linear_minus_piecewise"] >= 2)
        & (df["delta_bic_linear_minus_piecewise"] > 0)
        & (df["p_slope_change"] < 0.05)
    )
    df["support_class"] = df.apply(support_label, axis=1)
    df["signed_neglog10_p"] = df.apply(signed_logp, axis=1)
    df["slope_direction"] = np.where(df["slope_change"] >= 0, "positive", "negative")
    order_map = {metric: idx for idx, metric in enumerate(METRIC_ORDER)}
    zone_map = {zone: idx for idx, zone in enumerate(ZONES)}
    df["metric_order"] = df["y_col"].map(order_map)
    df["zone_order"] = df["group"].map(zone_map)
    return df.sort_values(["metric_order", "zone_order"]).reset_index(drop=True)


def source_summary(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for zone, group in df.groupby("group", observed=True):
        rows.append(
            {
                "AI_Zone": zone,
                "zone_label": ZONE_LABELS[zone],
                "n_responses": int(len(group)),
                "n_supported": int(group["threshold_supported"].sum()),
                "n_strong": int((group["support_class"] == "Strong").sum()),
                "n_moderate": int((group["support_class"] == "Moderate").sum()),
                "n_weak": int((group["support_class"] == "Weak").sum()),
                "supported_metrics": ";".join(group.loc[group["threshold_supported"], "y_col"].tolist()),
                "LL_threshold_supported": bool(
                    group.loc[group["y_col"] == "LL_Ratio_w", "threshold_supported"].iloc[0]
                ),
                "LL_threshold": float(group.loc[group["y_col"] == "LL_Ratio_w", "threshold"].iloc[0]),
                "LL_delta_aic": float(
                    group.loc[group["y_col"] == "LL_Ratio_w", "delta_aic_linear_minus_piecewise"].iloc[0]
                ),
            }
        )
    return pd.DataFrame(rows)


def export_source_data(df: pd.DataFrame, summary: pd.DataFrame) -> None:
    df.to_csv(SOURCE_RESULTS, index=False)
    summary.to_csv(SOURCE_SUMMARY, index=False)


def style_axis(ax: plt.Axes, grid_axis: str = "both") -> None:
    ax.set_facecolor(PANEL_BG)
    if grid_axis in ("both", "x"):
        ax.grid(axis="x", color="white", lw=0.85, zorder=0)
    if grid_axis in ("both", "y"):
        ax.grid(axis="y", color="white", lw=0.55, zorder=0)
    ax.tick_params(length=2.5, width=0.45, color="#444444")


def draw_support_matrix(ax: plt.Axes, df: pd.DataFrame) -> None:
    ax.set_facecolor(PANEL_BG)
    for i, metric in enumerate(METRIC_ORDER):
        y = len(METRIC_ORDER) - 1 - i
        family = METRIC_FAMILY[metric]
        ax.add_patch(
            Rectangle(
                (-0.88, y - 0.43),
                0.16,
                0.86,
                facecolor=FAMILY_COLORS[family],
                edgecolor="none",
                alpha=0.86,
                zorder=2,
            )
        )
        for j, zone in enumerate(ZONES):
            row = df[(df["y_col"] == metric) & (df["group"] == zone)].iloc[0]
            color = SUPPORT_COLORS[row["support_class"]]
            ax.add_patch(
                Rectangle(
                    (j - 0.42, y - 0.42),
                    0.84,
                    0.84,
                    facecolor=color,
                    edgecolor="white",
                    linewidth=0.65,
                    zorder=3,
                )
            )
            if row["threshold_supported"]:
                text = f"T={row['threshold']:.2f}\ndAIC={row['delta_aic_linear_minus_piecewise']:.0f}"
                txt_color = "white" if row["support_class"] == "Strong" else NEUTRAL_DARK
            else:
                text = f"linear\nn={int(row['n'])}"
                txt_color = NEUTRAL_DARK
            ax.text(
                j,
                y,
                text,
                ha="center",
                va="center",
                fontsize=4.95,
                color=txt_color,
                linespacing=1.05,
                zorder=4,
            )
    ax.set_xlim(-0.92, 1.48)
    ax.set_ylim(-0.55, len(METRIC_ORDER) - 0.45)
    ax.set_xticks(range(len(ZONES)))
    ax.set_xticklabels([ZONE_LABELS[zone] for zone in ZONES])
    ax.set_yticks(np.arange(len(METRIC_ORDER))[::-1])
    ax.set_yticklabels([METRIC_LABELS[metric] for metric in METRIC_ORDER])
    ax.tick_params(axis="both", length=0)
    handles = [
        Patch(facecolor=SUPPORT_COLORS["Strong"], edgecolor="none", label="Strong"),
        Patch(facecolor=SUPPORT_COLORS["Moderate"], edgecolor="none", label="Moderate"),
        Patch(facecolor=SUPPORT_COLORS["Weak"], edgecolor="none", label="Weak/linear"),
    ]
    ax.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.50, -0.105),
        ncol=3,
        handlelength=0.85,
        handletextpad=0.30,
        columnspacing=0.75,
        borderaxespad=0.0,
    )
    panel_title(ax, "a", "Threshold-support matrix")


def draw_threshold_panel(ax: plt.Axes, df: pd.DataFrame) -> None:
    style_axis(ax, "x")
    y = np.arange(len(METRIC_ORDER))[::-1]
    for i, metric in enumerate(METRIC_ORDER):
        metric_y = len(METRIC_ORDER) - 1 - i
        for zone in ZONES:
            row = df[(df["y_col"] == metric) & (df["group"] == zone)].iloc[0]
            zone_offset = -0.16 if zone == "humid_mask" else 0.16
            if row["threshold_supported"]:
                ax.scatter(
                    row["threshold"],
                    metric_y + zone_offset,
                    s=48 if row["support_class"] == "Strong" else 36,
                    color=ZONE_COLORS[zone],
                    edgecolor="white",
                    linewidth=0.65,
                    zorder=4,
                    marker="o" if zone == "humid_mask" else "s",
                )
                ax.plot(
                    [row["threshold"], row["threshold"]],
                    [metric_y - 0.23, metric_y + 0.23],
                    color=ZONE_COLORS[zone],
                    lw=0.75,
                    alpha=0.6,
                    zorder=3,
                )
            else:
                ax.scatter(
                    row["threshold"],
                    metric_y + zone_offset,
                    s=24,
                    facecolor="white",
                    edgecolor="#BDBDBD",
                    linewidth=0.65,
                    zorder=2,
                    marker="o" if zone == "humid_mask" else "s",
                )
    ax.set_yticks(y)
    ax.set_yticklabels([METRIC_LABELS[metric] for metric in METRIC_ORDER])
    ax.set_xlabel("Estimated Dose_Total threshold")
    ax.set_xlim(4.85, 10.25)
    ax.tick_params(axis="y", length=0)
    handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor=ZONE_COLORS["humid_mask"], markeredgecolor="white", markersize=5.2, label="Humid"),
        Line2D([0], [0], marker="s", color="none", markerfacecolor=ZONE_COLORS["semi_arid_mask"], markeredgecolor="white", markersize=5.2, label="Semi-arid"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor="white", markeredgecolor="#BDBDBD", markersize=4.2, label="Unsupported"),
    ]
    ax.legend(handles=handles, loc="upper right", handlelength=0.8)
    panel_title(ax, "b", "Threshold locations")


def draw_slope_panel(ax: plt.Axes, df: pd.DataFrame) -> None:
    style_axis(ax, "x")
    y = np.arange(len(METRIC_ORDER))[::-1]
    cutoff = -np.log10(0.05)
    ax.axvline(0, color=NEUTRAL_DARK, lw=0.6, zorder=2)
    ax.axvline(cutoff, color=NEUTRAL_MID, lw=0.65, ls="--", zorder=1)
    ax.axvline(-cutoff, color=NEUTRAL_MID, lw=0.65, ls="--", zorder=1)
    for i, metric in enumerate(METRIC_ORDER):
        metric_y = len(METRIC_ORDER) - 1 - i
        for zone in ZONES:
            row = df[(df["y_col"] == metric) & (df["group"] == zone)].iloc[0]
            zone_offset = -0.16 if zone == "humid_mask" else 0.16
            sig = row["p_slope_change"] < 0.05
            color = POS_COLOR if row["slope_change"] >= 0 else NEG_COLOR
            if not sig:
                color = "#BDBDBD"
            size = 34 + 2.2 * np.clip(abs(row["signed_neglog10_p"]), 0, 10)
            ax.scatter(
                row["signed_neglog10_p"],
                metric_y + zone_offset,
                s=size,
                color=color,
                edgecolor="white",
                linewidth=0.6,
                marker="o" if zone == "humid_mask" else "s",
                zorder=4,
            )
    ax.set_yticks(y)
    ax.set_yticklabels([METRIC_LABELS[metric] for metric in METRIC_ORDER])
    ax.set_xlabel(r"Signed $-\log_{10}(p)$ for slope change")
    x_min = min(-10.5, np.floor((df["signed_neglog10_p"].min() - 0.5) / 2.5) * 2.5)
    x_max = max(10.5, np.ceil((df["signed_neglog10_p"].max() + 0.5) / 2.5) * 2.5)
    ax.set_xlim(x_min, x_max)
    ax.set_xticks(np.arange(np.ceil(x_min / 5) * 5, x_max + 0.01, 5))
    ax.tick_params(axis="y", length=0)
    ax.text(0.02, 0.975, "weaker after T", transform=ax.transAxes, ha="left", va="top", fontsize=5.2, color=NEG_COLOR)
    ax.text(0.98, 0.975, "stronger after T", transform=ax.transAxes, ha="right", va="top", fontsize=5.2, color=POS_COLOR)
    handles = [
        Patch(facecolor=NEG_COLOR, edgecolor="none", label="Negative change"),
        Patch(facecolor=POS_COLOR, edgecolor="none", label="Positive change"),
        Patch(facecolor="#BDBDBD", edgecolor="none", label="p>=0.05"),
    ]
    ax.legend(handles=handles, loc="lower left", handlelength=0.9)
    panel_title(ax, "c", "Slope-change direction")


def draw_count_panel(ax: plt.Axes, df: pd.DataFrame) -> None:
    style_axis(ax, "y")
    count_rows = []
    for zone in ZONES:
        for family in FAMILY_ORDER:
            group = df[(df["group"] == zone) & (df["metric_family"] == family)]
            count_rows.append(
                {
                    "group": zone,
                    "zone_label": ZONE_LABELS[zone],
                    "metric_family": family,
                    "supported": int(group["threshold_supported"].sum()),
                    "total": int(len(group)),
                }
            )
    counts = pd.DataFrame(count_rows)
    x = np.arange(len(ZONES))
    bottom = np.zeros(len(ZONES), dtype=float)
    for family in FAMILY_ORDER:
        vals = []
        totals = []
        for zone in ZONES:
            row = counts[(counts["group"] == zone) & (counts["metric_family"] == family)].iloc[0]
            vals.append(row["supported"])
            totals.append(row["total"])
        ax.bar(
            x,
            vals,
            bottom=bottom,
            width=0.54,
            color=FAMILY_COLORS[family],
            edgecolor="white",
            linewidth=0.55,
            alpha=0.88,
            label=family,
            zorder=3,
        )
        bottom += np.asarray(vals)
    totals_by_zone = df.groupby("group", observed=True)["threshold_supported"].agg(["sum", "count"])
    for xi, zone in zip(x, ZONES):
        supported = int(totals_by_zone.loc[zone, "sum"])
        total = int(totals_by_zone.loc[zone, "count"])
        ax.text(xi, supported + 0.18, f"{supported}/{total}", ha="center", va="bottom", fontsize=6.0, color=NEUTRAL_DARK)
    ax.set_xticks(x)
    ax.set_xticklabels([ZONE_LABELS[zone] for zone in ZONES])
    ax.set_ylabel("Supported threshold responses")
    ax.set_ylim(0, 9.6)
    ax.legend(loc="upper right", handlelength=0.9, borderaxespad=0.25)
    panel_title(ax, "d", "Supported responses by family")


def save_figure(fig: plt.Figure) -> None:
    fig.savefig(f"{OUT_BASE}.svg", dpi=600)
    fig.savefig(f"{OUT_BASE}.pdf", dpi=600)
    fig.savefig(f"{OUT_BASE}.png", dpi=600)
    fig.savefig(f"{OUT_BASE}.tiff", dpi=600)


def build_figure() -> tuple[plt.Figure, pd.DataFrame]:
    configure_style()
    df = load_results()
    summary = source_summary(df)
    export_source_data(df, summary)

    fig = plt.figure(figsize=(mm_to_in(183), mm_to_in(150)), dpi=600)
    gs = fig.add_gridspec(
        2,
        2,
        left=0.125,
        right=0.985,
        bottom=0.082,
        top=0.935,
        wspace=0.285,
        hspace=0.400,
        width_ratios=[0.90, 1.10],
    )
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 0])
    ax_d = fig.add_subplot(gs[1, 1])

    draw_support_matrix(ax_a, df)
    draw_threshold_panel(ax_b, df)
    draw_slope_panel(ax_c, df)
    draw_count_panel(ax_d, df)
    return fig, summary


def main() -> None:
    fig, summary = build_figure()
    save_figure(fig)
    plt.close(fig)

    humid = summary[summary["AI_Zone"] == "humid_mask"].iloc[0]
    semi = summary[summary["AI_Zone"] == "semi_arid_mask"].iloc[0]
    print(f"Saved {OUT_BASE}.svg/.pdf/.png/.tiff")
    print(f"supported humid={int(humid['n_supported'])}/{int(humid['n_responses'])}")
    print(f"supported semi-arid={int(semi['n_supported'])}/{int(semi['n_responses'])}")
    print(f"Saved {SOURCE_RESULTS}")
    print(f"Saved {SOURCE_SUMMARY}")


if __name__ == "__main__":
    main()
