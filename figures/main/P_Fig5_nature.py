"""
Figure 5: Crossing the MYD dose threshold reorganizes stability-state
composition rather than producing a uniform deterioration.

Panel map:
  a. LL_Ratio_w distribution before and after the threshold
  b. LL_Ratio_w empirical cumulative distribution
  c. HH/HL/LH/LL state composition before and after the threshold
  d. Effect-size forest plot for state ratios and stability metrics
  e. Threshold sequence across multiple stability responses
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
STATE_PROPS_CSV = ROOT / "res" / "threshold_detection" / "B_before_after_state_props.csv"
STATE_COUNTS_CSV = ROOT / "res" / "threshold_detection" / "B_before_after_state_counts.csv"
CHI_SQUARE_CSV = ROOT / "res" / "threshold_detection" / "B_before_after_chi_square.csv"
MULTI_RESPONSE_CSV = ROOT / "res" / "threshold_detection" / "B_multi_response_threshold_results.csv"

OUT_BASE = OUT_DIR / "Figure5_threshold_state_reorganization_Nature"
SOURCE_EVENT = OUT_DIR / "Figure5_event_threshold_groups.csv"
SOURCE_ECDF = OUT_DIR / "Figure5_panelB_ecdf.csv"
SOURCE_STATE = OUT_DIR / "Figure5_panelC_state_composition.csv"
SOURCE_EFFECTS = OUT_DIR / "Figure5_panelD_effect_sizes.csv"
SOURCE_SEQUENCE = OUT_DIR / "Figure5_panelE_threshold_sequence.csv"

MIN_PIXEL_COUNT = 5
N_BOOT = 2000
RANDOM_STATE = 42

BEFORE_COLOR = "#7A8798"
AFTER_COLOR = "#B64B4B"
MAIN_DARK = "#7F2F2F"
NEUTRAL_DARK = "#272727"
NEUTRAL_MID = "#747474"
NEUTRAL_LIGHT = "#D8D8D8"

STATE_ORDER = ["HH", "HL", "LH", "LL"]
STATE_COLORS = {
    "HH": "#2F7D5B",
    "HL": "#4F78A8",
    "LH": "#D59A3A",
    "LL": "#B64B4B",
}

METRIC_LABELS = {
    "LL_Ratio_w": "LL ratio",
    "LH_Ratio_w": "LH ratio",
    "HL_Ratio_w": "HL ratio",
    "HH_Ratio_w": "HH ratio",
    "Unrecovered_Ratio_w": "Unrecovered ratio",
    "Loss_abs_wmean": "Loss magnitude",
    "Rt_Resistance_wmean": "Resistance, Rt",
    "Rs_Resilience_for_state_wmean": "Resilience, Rs",
    "T2_for_state_wmean": "Recovery time, T2",
}

EFFECT_METRICS = [
    "LL_Ratio_w",
    "LH_Ratio_w",
    "HL_Ratio_w",
    "HH_Ratio_w",
    "Unrecovered_Ratio_w",
    "Loss_abs_wmean",
    "Rt_Resistance_wmean",
    "Rs_Resilience_for_state_wmean",
    "T2_for_state_wmean",
]

SEQUENCE_METRICS = [
    "LL_Ratio_w",
    "Unrecovered_Ratio_w",
    "Loss_abs_wmean",
    "Rt_Resistance_wmean",
    "Rs_Resilience_for_state_wmean",
    "T2_for_state_wmean",
    "HH_Ratio_w",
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
            "axes.labelsize": 6.4,
            "xtick.labelsize": 5.7,
            "ytick.labelsize": 5.7,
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


def percent_formatter(value: float, _pos: int) -> str:
    return f"{value * 100:.0f}%"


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


def load_inputs() -> tuple[pd.DataFrame, float, pd.DataFrame, pd.DataFrame, pd.Series, pd.DataFrame]:
    event = pd.read_csv(EVENT_DOSE_CSV).replace([np.inf, -np.inf], np.nan)
    if "Dose_Total" not in event.columns:
        event["Dose_Total"] = np.log1p(pd.to_numeric(event["I_sum_abs"], errors="coerce"))

    numeric_cols = [
        "Pixel_Count",
        "Dose_Total",
        "AreaWeight_Sum",
        "LL_Ratio_w",
        "LH_Ratio_w",
        "HL_Ratio_w",
        "HH_Ratio_w",
        "Unrecovered_Ratio_w",
        "Loss_abs_wmean",
        "Rt_Resistance_wmean",
        "Rs_Resilience_for_state_wmean",
        "T2_for_state_wmean",
    ]
    for col in numeric_cols:
        if col in event:
            event[col] = pd.to_numeric(event[col], errors="coerce")
    event = event[
        (event["Pixel_Count"] >= MIN_PIXEL_COUNT)
        & event["Dose_Total"].notna()
        & event["LL_Ratio_w"].notna()
    ].copy()

    threshold = float(pd.read_csv(MAIN_RESULT_CSV).iloc[0]["threshold"])
    event["Threshold_Group"] = np.where(event["Dose_Total"] <= threshold, "Below", "Above")
    event["Threshold_Group"] = pd.Categorical(event["Threshold_Group"], categories=["Below", "Above"], ordered=True)

    state_props = pd.read_csv(STATE_PROPS_CSV, index_col=0).reindex(["Below", "Above"])[STATE_ORDER]
    state_counts = pd.read_csv(STATE_COUNTS_CSV, index_col=0).reindex(["Below", "Above"])[STATE_ORDER]
    chi = pd.read_csv(CHI_SQUARE_CSV).iloc[0]
    multi = pd.read_csv(MULTI_RESPONSE_CSV)
    return event, threshold, state_props, state_counts, chi, multi


def ecdf(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    values = np.sort(np.asarray(values, dtype=float))
    values = values[np.isfinite(values)]
    y = np.arange(1, len(values) + 1) / len(values)
    return values, y


def cliffs_delta(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    x = x[np.isfinite(x)]
    y = y[np.isfinite(y)]
    if len(x) == 0 or len(y) == 0:
        return np.nan
    diff = y[:, None] - x[None, :]
    return float((np.sum(diff > 0) - np.sum(diff < 0)) / diff.size)


def bootstrap_cliffs_delta(
    below: np.ndarray,
    above: np.ndarray,
    n_boot: int = N_BOOT,
    random_state: int = RANDOM_STATE,
) -> tuple[float, float, float]:
    below = np.asarray(below, dtype=float)
    above = np.asarray(above, dtype=float)
    below = below[np.isfinite(below)]
    above = above[np.isfinite(above)]
    if len(below) == 0 or len(above) == 0:
        return np.nan, np.nan, np.nan

    observed = cliffs_delta(below, above)
    rng = np.random.default_rng(random_state)
    boots = np.empty(n_boot, dtype=float)
    for i in range(n_boot):
        b = below[rng.integers(0, len(below), len(below))]
        a = above[rng.integers(0, len(above), len(above))]
        boots[i] = cliffs_delta(b, a)
    return observed, float(np.nanpercentile(boots, 2.5)), float(np.nanpercentile(boots, 97.5))


def effect_size_table(event: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for metric in EFFECT_METRICS:
        if metric not in event:
            continue
        below = event.loc[event["Threshold_Group"] == "Below", metric].to_numpy(dtype=float)
        above = event.loc[event["Threshold_Group"] == "Above", metric].to_numpy(dtype=float)
        delta, lo, hi = bootstrap_cliffs_delta(below, above, random_state=RANDOM_STATE + len(rows))
        rows.append(
            {
                "metric": metric,
                "label": METRIC_LABELS.get(metric, metric),
                "cliffs_delta": delta,
                "ci_low": lo,
                "ci_high": hi,
                "below_median": np.nanmedian(below),
                "above_median": np.nanmedian(above),
                "n_below": np.isfinite(below).sum(),
                "n_above": np.isfinite(above).sum(),
            }
        )
    return pd.DataFrame(rows)


def draw_panel_a(ax, event: pd.DataFrame) -> None:
    groups = ["Below", "Above"]
    values = [event.loc[event["Threshold_Group"] == group, "LL_Ratio_w"].dropna().to_numpy() for group in groups]
    positions = np.arange(len(groups))
    colors = [BEFORE_COLOR, AFTER_COLOR]

    parts = ax.violinplot(values, positions=positions, widths=0.72, showmeans=False, showmedians=False, showextrema=False)
    for body, color in zip(parts["bodies"], colors):
        body.set_facecolor(color)
        body.set_edgecolor("none")
        body.set_alpha(0.26)

    bp = ax.boxplot(
        values,
        positions=positions,
        widths=0.34,
        patch_artist=True,
        showfliers=False,
        medianprops=dict(color=NEUTRAL_DARK, linewidth=1.0),
        boxprops=dict(edgecolor=NEUTRAL_DARK, linewidth=0.65),
        whiskerprops=dict(color=NEUTRAL_DARK, linewidth=0.55),
        capprops=dict(color=NEUTRAL_DARK, linewidth=0.55),
    )
    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.55)

    rng = np.random.default_rng(7)
    for pos, data, color in zip(positions, values, colors):
        if len(data) > 0:
            sample = data if len(data) <= 140 else rng.choice(data, size=140, replace=False)
            jitter = rng.normal(0, 0.055, len(sample))
            ax.scatter(
                np.full(len(sample), pos) + jitter,
                sample,
                s=6,
                color=color,
                alpha=0.23,
                linewidths=0,
                rasterized=True,
                zorder=1,
            )

    ax.set_xticks(positions)
    ax.set_xticklabels([f"Below\nn={len(values[0])}", f"Above\nn={len(values[1])}"])
    ax.set_ylabel("LL ratio")
    ax.set_ylim(-0.035, 1.0)
    ax.yaxis.set_major_formatter(FuncFormatter(percent_formatter))
    ax.grid(axis="y", color="0.88", lw=0.35)
    panel_title(ax, "a", "Low-low state ratio")


def draw_panel_b(ax, event: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for group, color in [("Below", BEFORE_COLOR), ("Above", AFTER_COLOR)]:
        x, y = ecdf(event.loc[event["Threshold_Group"] == group, "LL_Ratio_w"].to_numpy(dtype=float))
        ax.step(x, y, where="post", color=color, lw=1.55, label=group)
        rows.append(pd.DataFrame({"Threshold_Group": group, "LL_Ratio_w": x, "ECDF": y}))

    ax.set_xlabel("LL ratio")
    ax.set_ylabel("Empirical cumulative probability")
    ax.set_xlim(-0.015, 1.0)
    ax.set_ylim(0, 1.02)
    ax.xaxis.set_major_formatter(FuncFormatter(percent_formatter))
    ax.yaxis.set_major_formatter(FuncFormatter(percent_formatter))
    ax.grid(color="0.88", lw=0.35)
    ax.legend(loc="lower right", handlelength=1.35)
    panel_title(ax, "b", "Distributional shift in LL ratio")
    return pd.concat(rows, ignore_index=True)


def draw_panel_c(ax, state_props: pd.DataFrame, state_counts: pd.DataFrame, chi: pd.Series) -> pd.DataFrame:
    y = np.arange(len(state_props.index))[::-1]
    left = np.zeros(len(state_props.index), dtype=float)
    for state in STATE_ORDER:
        vals = state_props[state].to_numpy(dtype=float)
        ax.barh(
            y,
            vals,
            left=left,
            height=0.54,
            color=STATE_COLORS[state],
            edgecolor="white",
            linewidth=0.45,
            label=state,
        )
        for yi, x0, value in zip(y, left, vals):
            if value >= 0.07:
                ax.text(x0 + value / 2, yi, f"{value * 100:.0f}%", ha="center", va="center", fontsize=5.2, color="white", fontweight="bold")
        left += vals

    n_counts = state_counts.sum(axis=1).reindex(["Below", "Above"])
    ax.set_yticks(y)
    ax.set_yticklabels([f"Below\nn={int(n_counts.loc['Below']):,}", f"Above\nn={int(n_counts.loc['Above']):,}"])
    ax.set_xlim(0, 1)
    ax.set_xlabel("Event-pixel state proportion")
    ax.xaxis.set_major_formatter(FuncFormatter(percent_formatter))
    ax.grid(axis="x", color="0.88", lw=0.35)
    ax.tick_params(axis="y", length=0)
    ax.legend(loc="upper center", bbox_to_anchor=(0.52, 1.20), ncol=4, handlelength=0.85, columnspacing=0.72, handletextpad=0.28)
    ax.text(
        0.99,
        0.50,
        "descriptive event-pixel\ncomposition",
        transform=ax.transAxes,
        ha="right",
        va="center",
        fontsize=5.4,
        color=NEUTRAL_DARK,
        bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="0.78", lw=0.35, alpha=0.92),
    )
    panel_title(ax, "c", "State composition reorganization", y=1.080)
    out = state_props.reset_index().rename(columns={"index": "Threshold_Group"})
    out = out.merge(state_counts.reset_index().rename(columns={"index": "Threshold_Group"}), on="Threshold_Group", suffixes=("_prop", "_count"))
    return out


def draw_panel_d(ax, effects: pd.DataFrame) -> None:
    plot_df = effects.set_index("metric").loc[EFFECT_METRICS].reset_index()
    y = np.arange(len(plot_df))[::-1]
    colors = np.where(plot_df["cliffs_delta"] >= 0, AFTER_COLOR, BEFORE_COLOR)

    for yi, row, color in zip(y, plot_df.itertuples(index=False), colors):
        ax.plot([row.ci_low, row.ci_high], [yi, yi], color=color, lw=1.25)
        ax.scatter(row.cliffs_delta, yi, s=24, color=color, edgecolor="white", linewidth=0.45, zorder=3)
    ax.axvline(0, color="0.45", lw=0.8, ls="--")
    ax.set_yticks(y)
    ax.set_yticklabels(plot_df["label"])
    ax.set_xlabel("Cliff's delta (above vs below threshold)")
    ax.set_xlim(-0.34, 0.38)
    ax.grid(axis="x", color="0.88", lw=0.35)
    ax.tick_params(axis="y", length=0)
    ax.text(0.01, 0.98, "higher below", transform=ax.transAxes, ha="left", va="top", fontsize=5.2, color=BEFORE_COLOR)
    ax.text(0.99, 0.98, "higher above", transform=ax.transAxes, ha="right", va="top", fontsize=5.2, color=AFTER_COLOR)
    panel_title(ax, "d", "Effect sizes across stability metrics")


def draw_panel_e(ax, multi: pd.DataFrame, main_threshold: float) -> pd.DataFrame:
    plot_df = multi[multi["y_col"].isin(SEQUENCE_METRICS)].copy()
    plot_df["label"] = plot_df["y_col"].map(METRIC_LABELS).fillna(plot_df["y_col"])
    plot_df = plot_df.sort_values("threshold", ascending=True).reset_index(drop=True)
    y = np.arange(len(plot_df))[::-1]

    delta_aic = pd.to_numeric(plot_df["delta_aic_linear_minus_piecewise"], errors="coerce")
    size = 24 + 6.0 * np.clip(delta_aic, 0, 16)
    colors = np.where(delta_aic >= 2, AFTER_COLOR, NEUTRAL_MID)
    ax.axvline(main_threshold, color=MAIN_DARK, lw=0.9, ls="--", zorder=1)
    ax.scatter(plot_df["threshold"], y, s=size, color=colors, edgecolor="white", linewidth=0.55, zorder=3)
    for yi, row in zip(y, plot_df.itertuples(index=False)):
        ax.text(row.threshold + 0.05, yi, f"{row.threshold:.2f}", ha="left", va="center", fontsize=5.2, color=NEUTRAL_DARK)

    ax.set_yticks(y)
    ax.set_yticklabels(plot_df["label"])
    ax.set_xlabel("Estimated total MYD dose breakpoint")
    ax.set_xlim(7.55, 9.92)
    ax.grid(axis="x", color="0.88", lw=0.35)
    ax.tick_params(axis="y", length=0)
    legend_handles = [
        Line2D([0], [0], marker="o", color="none", markerfacecolor=AFTER_COLOR, markeredgecolor="white", markersize=5.0, label="Delta AIC >= 2"),
        Line2D([0], [0], marker="o", color="none", markerfacecolor=NEUTRAL_MID, markeredgecolor="white", markersize=5.0, label="Delta AIC < 2"),
    ]
    ax.legend(handles=legend_handles, loc="upper right", handlelength=0.7, borderaxespad=0.2)
    panel_title(ax, "e", "Diagnostic breakpoint sequence")
    return plot_df


def export_source_tables(
    event: pd.DataFrame,
    ecdf_df: pd.DataFrame,
    state_df: pd.DataFrame,
    effects: pd.DataFrame,
    sequence: pd.DataFrame,
) -> None:
    event_cols = [
        "Event_ID",
        "Dose_Total",
        "Threshold_Group",
        "Pixel_Count",
        "AreaWeight_Sum",
        *[m for m in EFFECT_METRICS if m in event.columns],
    ]
    event[event_cols].to_csv(SOURCE_EVENT, index=False)
    ecdf_df.to_csv(SOURCE_ECDF, index=False)
    state_df.to_csv(SOURCE_STATE, index=False)
    effects.to_csv(SOURCE_EFFECTS, index=False)
    sequence.to_csv(SOURCE_SEQUENCE, index=False)


def build_figure() -> plt.Figure:
    configure_style()
    event, threshold, state_props, state_counts, chi, multi = load_inputs()
    effects = effect_size_table(event)

    fig = plt.figure(figsize=(mm_to_in(183), mm_to_in(164)), dpi=600)
    grid = fig.add_gridspec(
        nrows=3,
        ncols=2,
        width_ratios=[1.0, 1.08],
        height_ratios=[1.0, 0.90, 1.22],
        left=0.105,
        right=0.970,
        top=0.950,
        bottom=0.080,
        hspace=0.470,
        wspace=0.330,
    )

    ax_a = fig.add_subplot(grid[0, 0])
    ax_b = fig.add_subplot(grid[0, 1])
    ax_c = fig.add_subplot(grid[1, :])
    ax_d = fig.add_subplot(grid[2, 0])
    ax_e = fig.add_subplot(grid[2, 1])

    draw_panel_a(ax_a, event)
    ecdf_df = draw_panel_b(ax_b, event)
    state_df = draw_panel_c(ax_c, state_props, state_counts, chi)
    draw_panel_d(ax_d, effects)
    sequence_df = draw_panel_e(ax_e, multi, threshold)

    export_source_tables(event, ecdf_df, state_df, effects, sequence_df)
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
    print(f"Saved {SOURCE_EVENT}")
    print(f"Saved {SOURCE_ECDF}")
    print(f"Saved {SOURCE_STATE}")
    print(f"Saved {SOURCE_EFFECTS}")
    print(f"Saved {SOURCE_SEQUENCE}")


if __name__ == "__main__":
    main()
