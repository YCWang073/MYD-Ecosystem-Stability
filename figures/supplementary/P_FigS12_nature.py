"""
Figure S12: Stability-metric distributions across selected A/B/C ecological
screening schemes.

Panel map:
  a. State-ready sample and event support.
  b. Global weighted HH/HL/LH/LL composition.
  c. Event-level loss distribution.
  d. Event-level resistance distribution.
  e. Event-level resilience distribution.
  f. Event-level low-resistance/low-resilience fraction distribution.
"""

from __future__ import annotations

from pathlib import Path
import warnings

import matplotlib as mpl

mpl.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter


warnings.filterwarnings("ignore", category=UserWarning)


ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "res" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SELECTED_DIR = ROOT / "res" / "selected_scheme_runs"
SUMMARY_CSV = SELECTED_DIR / "selected_schemes_summary.csv"

SCHEME_FILES = {
    "A": "A_lag18_rec0p0_stable3_ecom0p1_mindur6_event_level_global_quadrant.csv",
    "B": "B_lag18_rec0p0_stable3_ecom0p05_mindur6_event_level_global_quadrant.csv",
    "C": "C_lag18_rec0p0_stable3_ecom0p1_mindur3_event_level_global_quadrant.csv",
}
SCHEME_NAMES = {
    "A": "A strict",
    "B": "B main",
    "C": "C min duration",
}
SCHEME_COLORS = {
    "A": "#6F8FB4",
    "B": "#B35C48",
    "C": "#2F806F",
}
STATE_ORDER = ["HH", "HL", "LH", "LL"]
STATE_COLORS = {
    "HH": "#2F7D5B",
    "HL": "#4F78A8",
    "LH": "#D59A3A",
    "LL": "#B64B4B",
}
STATE_LABELS = {
    "HH": "High Rt / High Rs",
    "HL": "High Rt / Low Rs",
    "LH": "Low Rt / High Rs",
    "LL": "Low Rt / Low Rs",
}

OUT_BASE = OUT_DIR / "FigureS12_selected_scheme_stability_metrics_Nature"
SOURCE_EVENTS = OUT_DIR / "FigureS12_selected_scheme_event_metrics.csv"
SOURCE_SUMMARY = OUT_DIR / "FigureS12_selected_scheme_metric_summary.csv"
SOURCE_STATE = OUT_DIR / "FigureS12_selected_scheme_state_composition.csv"

PANEL_BG = "#FAFAFA"
GRID = "#D8D8D8"
NEUTRAL = "#303030"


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


def panel_title(ax: plt.Axes, label: str, title: str, y: float = 1.040) -> None:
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
        0.047,
        y,
        title,
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=7.0,
        fontweight="bold",
        color="black",
    )


def style_axis(ax: plt.Axes) -> None:
    ax.set_facecolor(PANEL_BG)
    ax.grid(axis="y", color=GRID, linewidth=0.34, alpha=0.74)
    ax.tick_params(axis="both", length=2.4, width=0.42, color="#444444", pad=2)
    ax.set_axisbelow(True)


def pct_formatter(value: float, _pos=None) -> str:
    return f"{value * 100:.0f}%"


def compact_int(value: float) -> str:
    if not np.isfinite(value):
        return "NA"
    if abs(value) >= 1000:
        return f"{value / 1000:.1f}k"
    return f"{value:.0f}"


def load_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    frames = []
    for label, filename in SCHEME_FILES.items():
        df = pd.read_csv(SELECTED_DIR / filename).replace([np.inf, -np.inf], np.nan)
        df["Scheme_Label"] = label
        df["Scheme_Name"] = SCHEME_NAMES[label]
        frames.append(df)
    events = pd.concat(frames, ignore_index=True, sort=False)

    numeric_cols = [
        "Event_ID",
        "Pixel_Count",
        "AreaWeight_Sum",
        "Recovered_Ratio_w",
        "Unrecovered_Ratio_w",
        "Loss_abs_wmean",
        "T1_Months_wmean",
        "T2_for_state_wmean",
        "Rt_Resistance_wmean",
        "Rs_Resilience_for_state_wmean",
        "HH_Ratio_w",
        "HL_Ratio_w",
        "LH_Ratio_w",
        "LL_Ratio_w",
    ]
    for col in numeric_cols:
        if col in events:
            events[col] = pd.to_numeric(events[col], errors="coerce")

    summary = pd.read_csv(SUMMARY_CSV).replace([np.inf, -np.inf], np.nan)
    summary["Scheme_Label"] = summary["scheme"].str[0]
    summary["Scheme_Name"] = summary["Scheme_Label"].map(SCHEME_NAMES)
    for col in summary.columns:
        if col not in {"scheme", "detail_csv", "Scheme_Label", "Scheme_Name"}:
            summary[col] = pd.to_numeric(summary[col], errors="coerce")
    return events, summary


def state_composition(events: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for label, group in events.groupby("Scheme_Label", sort=False):
        weight = group["AreaWeight_Sum"].to_numpy(dtype=float)
        weight_sum = np.nansum(weight)
        for state in STATE_ORDER:
            values = group[f"{state}_Ratio_w"].to_numpy(dtype=float)
            global_fraction = float(np.nansum(values * weight) / weight_sum) if weight_sum > 0 else np.nan
            rows.append(
                {
                    "Scheme_Label": label,
                    "Scheme_Name": SCHEME_NAMES[label],
                    "State": state,
                    "State_Label": STATE_LABELS[state],
                    "Global_weighted_fraction": global_fraction,
                    "Event_median_fraction": float(np.nanmedian(values)),
                    "Event_q25_fraction": float(np.nanpercentile(values, 25)),
                    "Event_q75_fraction": float(np.nanpercentile(values, 75)),
                    "N_events": int(group["Event_ID"].nunique()),
                    "AreaWeight_Sum": float(weight_sum),
                }
            )
    return pd.DataFrame(rows)


METRIC_CONFIGS = [
    ("Loss_abs_wmean", "Loss", "Event-weighted |loss|", "linear", None),
    ("Rt_Resistance_wmean", r"$R_t$", "Event-weighted resistance", "log", None),
    ("Rs_Resilience_for_state_wmean", r"$R_s$", "Event-weighted resilience", "log", None),
    ("LL_Ratio_w", "LL fraction", "Low Rt / low Rs fraction", "linear", pct_formatter),
]


def metric_summary(events: pd.DataFrame, state_df: pd.DataFrame, selected_summary: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for label, group in events.groupby("Scheme_Label", sort=False):
        for metric, metric_label, _ylabel, _scale, _formatter in METRIC_CONFIGS:
            values = group[metric].to_numpy(dtype=float)
            values = values[np.isfinite(values)]
            if metric in {"Rt_Resistance_wmean", "Rs_Resilience_for_state_wmean"}:
                values = values[values > 0]
            rows.append(
                {
                    "Scheme_Label": label,
                    "Scheme_Name": SCHEME_NAMES[label],
                    "Metric": metric,
                    "Metric_Label": metric_label,
                    "N_events": int(values.size),
                    "Mean": float(np.nanmean(values)),
                    "Q05": float(np.nanpercentile(values, 5)),
                    "Q25": float(np.nanpercentile(values, 25)),
                    "Median": float(np.nanpercentile(values, 50)),
                    "Q75": float(np.nanpercentile(values, 75)),
                    "Q95": float(np.nanpercentile(values, 95)),
                }
            )
    selected_rows = selected_summary[
        [
            "Scheme_Label",
            "Scheme_Name",
            "n_for_state",
            "n_events_for_state",
            "for_state_ratio",
            "loss_median",
            "Rt_median",
            "Rs_for_state_median",
            "recovered_ratio",
            "unrecovered_ratio",
        ]
    ].copy()
    selected_rows["Metric"] = "selected_scheme_summary"
    return pd.concat([pd.DataFrame(rows), selected_rows, state_df], ignore_index=True, sort=False)


def draw_panel_a(ax: plt.Axes, summary: pd.DataFrame) -> None:
    rows = [
        ("State-ready pixels", "n_for_state", lambda v: compact_int(v)),
        ("State-ready events", "n_events_for_state", lambda v: f"{v:.0f}"),
    ]
    y_base = np.array([1.0, 0.0])
    offsets = {"A": -0.18, "B": 0.0, "C": 0.18}
    for i, (_name, col, fmt) in enumerate(rows):
        max_value = float(summary[col].max())
        for label in ["A", "B", "C"]:
            row = summary.loc[summary["Scheme_Label"].eq(label)].iloc[0]
            value = float(row[col])
            width = value / max_value * 100.0 if max_value > 0 else np.nan
            y = y_base[i] + offsets[label]
            ax.barh(
                y,
                width,
                height=0.13,
                color=SCHEME_COLORS[label],
                alpha=0.88,
                edgecolor="none",
                zorder=3,
            )
            ax.text(width + 1.8, y, fmt(value), ha="left", va="center", fontsize=5.3, color=NEUTRAL)
    ax.set_yticks(y_base, labels=[row[0] for row in rows])
    ax.set_xlim(0, 116)
    ax.set_xlabel("Relative to maximum selected scheme (%)")
    ax.set_ylim(-0.45, 1.45)
    ax.grid(axis="x", color=GRID, linewidth=0.34, alpha=0.75)
    ax.grid(axis="y", visible=False)
    ax.set_facecolor(PANEL_BG)
    ax.tick_params(axis="both", length=2.4, width=0.42, color="#444444", pad=2)
    handles = [Patch(facecolor=SCHEME_COLORS[label], label=label) for label in ["A", "B", "C"]]
    ax.legend(handles=handles, loc="lower right", ncol=3, handlelength=0.9, columnspacing=0.7, borderaxespad=0.4)


def draw_panel_b(ax: plt.Axes, state_df: pd.DataFrame) -> None:
    x = np.arange(3)
    bottoms = np.zeros(3, dtype=float)
    for state in STATE_ORDER:
        values = []
        for label in ["A", "B", "C"]:
            row = state_df[(state_df["Scheme_Label"].eq(label)) & (state_df["State"].eq(state))].iloc[0]
            values.append(float(row["Global_weighted_fraction"]))
        values = np.asarray(values)
        ax.bar(
            x,
            values,
            width=0.62,
            bottom=bottoms,
            color=STATE_COLORS[state],
            edgecolor="white",
            linewidth=0.45,
            label=state,
            zorder=3,
        )
        for xi, bottom, value in zip(x, bottoms, values):
            if value >= 0.08:
                ax.text(
                    xi,
                    bottom + value / 2,
                    f"{value * 100:.0f}",
                    ha="center",
                    va="center",
                    fontsize=5.4,
                    color="white" if state in {"HH", "HL", "LL"} else "#252525",
                )
        bottoms += values
    ax.set_xticks(x, labels=["A", "B", "C"])
    ax.set_ylim(0, 1)
    ax.yaxis.set_major_formatter(FuncFormatter(pct_formatter))
    ax.set_ylabel("Global weighted state fraction")
    style_axis(ax)
    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.50, -0.20),
        ncol=4,
        handlelength=0.8,
        columnspacing=0.7,
        borderaxespad=0.0,
    )


def draw_metric_distribution(
    ax: plt.Axes,
    events: pd.DataFrame,
    metric: str,
    ylabel: str,
    scale: str,
    formatter,
) -> None:
    rng = np.random.default_rng(202405)
    data = []
    positions = np.arange(1, 4)
    for label in ["A", "B", "C"]:
        values = events.loc[events["Scheme_Label"].eq(label), metric].to_numpy(dtype=float)
        values = values[np.isfinite(values)]
        if scale == "log":
            values = values[values > 0]
        data.append(values)

    parts = ax.violinplot(data, positions=positions, widths=0.66, showmeans=False, showmedians=False, showextrema=False)
    for body, label in zip(parts["bodies"], ["A", "B", "C"]):
        body.set_facecolor(SCHEME_COLORS[label])
        body.set_edgecolor("none")
        body.set_alpha(0.24)

    box = ax.boxplot(
        data,
        positions=positions,
        widths=0.30,
        patch_artist=True,
        showfliers=False,
        medianprops={"color": "#1E1E1E", "linewidth": 0.85},
        boxprops={"linewidth": 0.60, "color": "#333333"},
        whiskerprops={"linewidth": 0.55, "color": "#555555"},
        capprops={"linewidth": 0.55, "color": "#555555"},
    )
    for patch, label in zip(box["boxes"], ["A", "B", "C"]):
        patch.set_facecolor(SCHEME_COLORS[label])
        patch.set_alpha(0.38)

    for pos, values, label in zip(positions, data, ["A", "B", "C"]):
        if values.size == 0:
            continue
        if values.size > 140:
            sample = rng.choice(values, size=140, replace=False)
        else:
            sample = values
        jitter = rng.normal(0, 0.045, size=sample.size)
        ax.scatter(
            np.full(sample.size, pos) + jitter,
            sample,
            s=3.8,
            color=SCHEME_COLORS[label],
            alpha=0.18,
            linewidths=0,
            zorder=2,
        )

    ax.set_xticks(positions, labels=["A", "B", "C"])
    ax.set_ylabel(ylabel)
    if formatter is not None:
        ax.yaxis.set_major_formatter(FuncFormatter(formatter))
    if scale == "log":
        ax.set_yscale("log")
    style_axis(ax)


def export_sources(events: pd.DataFrame, state_df: pd.DataFrame, summary_df: pd.DataFrame) -> None:
    event_cols = [
        "Scheme_Label",
        "Scheme_Name",
        "Event_ID",
        "Pixel_Count",
        "AreaWeight_Sum",
        "Recovered_Ratio_w",
        "Unrecovered_Ratio_w",
        "Loss_abs_wmean",
        "T1_Months_wmean",
        "T2_for_state_wmean",
        "Rt_Resistance_wmean",
        "Rs_Resilience_for_state_wmean",
        "HH_Ratio_w",
        "HL_Ratio_w",
        "LH_Ratio_w",
        "LL_Ratio_w",
        "Dominant_Stability_Type_w",
    ]
    events[[col for col in event_cols if col in events.columns]].to_csv(SOURCE_EVENTS, index=False)
    state_df.to_csv(SOURCE_STATE, index=False)
    summary_df.to_csv(SOURCE_SUMMARY, index=False)


def build_figure() -> plt.Figure:
    configure_style()
    events, selected_summary = load_data()
    state_df = state_composition(events)
    summary_df = metric_summary(events, state_df, selected_summary)

    fig = plt.figure(figsize=(mm_to_in(183), mm_to_in(118)), dpi=600)
    gs = fig.add_gridspec(
        2,
        3,
        left=0.135,
        right=0.985,
        top=0.920,
        bottom=0.110,
        wspace=0.340,
        hspace=0.540,
    )
    axes = [fig.add_subplot(gs[i, j]) for i in range(2) for j in range(3)]

    panel_title(axes[0], "a", "Support retained by selected schemes")
    draw_panel_a(axes[0], selected_summary)

    panel_title(axes[1], "b", "Global stability-state composition")
    draw_panel_b(axes[1], state_df)

    metric_axes = axes[2:]
    for ax, (metric, metric_label, ylabel, scale, formatter) in zip(metric_axes, METRIC_CONFIGS):
        panel_label = chr(ord("c") + metric_axes.index(ax))
        panel_title(ax, panel_label, metric_label)
        draw_metric_distribution(ax, events, metric, ylabel, scale, formatter)

    export_sources(events, state_df, summary_df)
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
    print(f"Saved {SOURCE_SUMMARY}")
    print(f"Saved {SOURCE_STATE}")


if __name__ == "__main__":
    main()
