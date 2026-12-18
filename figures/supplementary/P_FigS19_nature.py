"""
Figure S19: Distributional shifts in non-LL stability metrics before and after
the main MYD dose threshold.

Panel map:
  a-c. Stability-state fractions other than LL.
  d. Unrecovered fraction.
  e-h. Loss magnitude, resistance, resilience, and recovery-time metrics.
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
from scipy import stats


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
CHECK2_EFFECTS_CSV = ROOT / "res" / "threshold_detection_diagnostics" / "check2_threshold_distribution_effects.csv"

OUT_BASE = OUT_DIR / "FigureS19_other_stability_metric_distributions_Nature"
SOURCE_VALUES = OUT_DIR / "FigureS19_other_stability_metric_values.csv"
SOURCE_EFFECTS = OUT_DIR / "FigureS19_other_stability_metric_effects.csv"
SOURCE_SUMMARY = OUT_DIR / "FigureS19_other_stability_metric_summary.csv"

MIN_PIXEL_COUNT = 5
N_BOOT = 2000
RANDOM_STATE = 42

BELOW_COLOR = "#7A8798"
ABOVE_COLOR = "#B64B4B"
NEUTRAL_DARK = "#282828"
NEUTRAL_MID = "#707070"
PANEL_BG = "#FAFAFA"

METRICS = [
    {
        "metric": "LH_Ratio_w",
        "title": "Low Rt / high Rs",
        "ylabel": "LH ratio",
        "formatter": "percent",
        "ylim": (-0.04, 1.04),
    },
    {
        "metric": "HL_Ratio_w",
        "title": "High Rt / low Rs",
        "ylabel": "HL ratio",
        "formatter": "percent",
        "ylim": (-0.04, 1.04),
    },
    {
        "metric": "HH_Ratio_w",
        "title": "High Rt / high Rs",
        "ylabel": "HH ratio",
        "formatter": "percent",
        "ylim": (-0.04, 1.04),
    },
    {
        "metric": "Unrecovered_Ratio_w",
        "title": "Unrecovered fraction",
        "ylabel": "Unrecovered ratio",
        "formatter": "percent",
        "ylim": (-0.04, 1.04),
    },
    {
        "metric": "Loss_abs_wmean",
        "title": "Loss magnitude",
        "ylabel": "Weighted loss",
        "formatter": "plain",
        "ylim": None,
    },
    {
        "metric": "Rt_Resistance_wmean",
        "title": "Resistance",
        "ylabel": "Rt resistance",
        "formatter": "plain",
        "ylim": None,
    },
    {
        "metric": "Rs_Resilience_for_state_wmean",
        "title": "Resilience",
        "ylabel": "Rs resilience",
        "formatter": "plain3",
        "ylim": None,
    },
    {
        "metric": "T2_for_state_wmean",
        "title": "Recovery time",
        "ylabel": "T2 (months)",
        "formatter": "plain",
        "ylim": None,
    },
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
            "axes.labelsize": 6.1,
            "xtick.labelsize": 5.5,
            "ytick.labelsize": 5.4,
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
        0.075,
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


def plain3_formatter(value: float, _pos: int) -> str:
    return f"{value:.3f}"


def p_label(p_value: float) -> str:
    if not np.isfinite(p_value):
        return "p=NA"
    if p_value < 0.001:
        return "p<0.001"
    return f"p={p_value:.3f}"


def load_events() -> tuple[pd.DataFrame, float]:
    event = pd.read_csv(EVENT_DOSE_CSV).replace([np.inf, -np.inf], np.nan)
    if "Dose_Total" not in event.columns:
        event["Dose_Total"] = np.log1p(pd.to_numeric(event["I_sum_abs"], errors="coerce"))

    required = ["Event_ID", "Pixel_Count", "Dose_Total", "AreaWeight_Sum", "LL_Ratio_w", *[cfg["metric"] for cfg in METRICS]]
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
    ].copy()
    threshold = float(pd.read_csv(MAIN_RESULT_CSV).iloc[0]["threshold"])
    event["Threshold_Group"] = np.where(event["Dose_Total"] <= threshold, "Below", "Above")
    event["Threshold_Group"] = pd.Categorical(event["Threshold_Group"], categories=["Below", "Above"], ordered=True)
    return event, threshold


def cliffs_delta(below: np.ndarray, above: np.ndarray) -> float:
    below = below[np.isfinite(below)]
    above = above[np.isfinite(above)]
    if len(below) == 0 or len(above) == 0:
        return np.nan
    diff = above[:, None] - below[None, :]
    return float((np.sum(diff > 0) - np.sum(diff < 0)) / diff.size)


def bootstrap_median_diff(below: np.ndarray, above: np.ndarray, seed: int) -> tuple[float, float, float]:
    below = below[np.isfinite(below)]
    above = above[np.isfinite(above)]
    if len(below) == 0 or len(above) == 0:
        return np.nan, np.nan, np.nan
    rng = np.random.default_rng(seed)
    boots = np.empty(N_BOOT, dtype=float)
    for i in range(N_BOOT):
        b = below[rng.integers(0, len(below), len(below))]
        a = above[rng.integers(0, len(above), len(above))]
        boots[i] = np.nanmedian(a) - np.nanmedian(b)
    observed = float(np.nanmedian(above) - np.nanmedian(below))
    return observed, float(np.nanpercentile(boots, 2.5)), float(np.nanpercentile(boots, 97.5))


def build_long_values(event: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for cfg in METRICS:
        metric = cfg["metric"]
        sub = event[["Event_ID", "Dose_Total", "Threshold_Group", "Pixel_Count", "AreaWeight_Sum", metric]].copy()
        sub = sub.rename(columns={metric: "value"})
        sub["metric"] = metric
        sub["metric_label"] = cfg["title"]
        sub["formatter"] = cfg["formatter"]
        rows.append(sub)
    return pd.concat(rows, ignore_index=True)


def effect_table(long_values: pd.DataFrame) -> pd.DataFrame:
    rows = []
    check2 = pd.read_csv(CHECK2_EFFECTS_CSV) if CHECK2_EFFECTS_CSV.exists() else pd.DataFrame()
    for i, cfg in enumerate(METRICS):
        metric = cfg["metric"]
        data = long_values[long_values["metric"] == metric]
        below = data.loc[data["Threshold_Group"] == "Below", "value"].to_numpy(dtype=float)
        above = data.loc[data["Threshold_Group"] == "Above", "value"].to_numpy(dtype=float)
        below = below[np.isfinite(below)]
        above = above[np.isfinite(above)]
        if len(below) and len(above):
            mw_p = float(stats.mannwhitneyu(above, below, alternative="two-sided").pvalue)
            ks = stats.ks_2samp(above, below, alternative="two-sided", method="auto")
            delta = cliffs_delta(below, above)
            med_diff, med_lo, med_hi = bootstrap_median_diff(below, above, RANDOM_STATE + i)
        else:
            mw_p = ks.statistic = ks.pvalue = delta = med_diff = med_lo = med_hi = np.nan

        check_row = check2[check2["metric"] == metric]
        rows.append(
            {
                "metric": metric,
                "metric_label": cfg["title"],
                "n_below": int(len(below)),
                "n_above": int(len(above)),
                "below_mean": float(np.nanmean(below)) if len(below) else np.nan,
                "above_mean": float(np.nanmean(above)) if len(above) else np.nan,
                "below_median": float(np.nanmedian(below)) if len(below) else np.nan,
                "above_median": float(np.nanmedian(above)) if len(above) else np.nan,
                "median_diff_above_minus_below": med_diff,
                "median_diff_q025": med_lo,
                "median_diff_q975": med_hi,
                "mannwhitney_p": mw_p,
                "ks_stat": float(ks.statistic) if len(below) and len(above) else np.nan,
                "ks_p": float(ks.pvalue) if len(below) and len(above) else np.nan,
                "cliffs_delta_above_vs_below": delta,
                "check2_median_diff": float(check_row["median_diff_above_minus_below"].iloc[0]) if len(check_row) else np.nan,
                "check2_cliffs_delta": float(check_row["cliffs_delta_above_vs_below"].iloc[0]) if len(check_row) else np.nan,
            }
        )
    return pd.DataFrame(rows)


def source_summary(event: pd.DataFrame, effects: pd.DataFrame, threshold: float) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "n_events": int(len(event)),
                "n_below": int((event["Threshold_Group"] == "Below").sum()),
                "n_above": int((event["Threshold_Group"] == "Above").sum()),
                "threshold": threshold,
                "n_metrics": int(len(effects)),
                "n_mannwhitney_p_lt_0p05": int((effects["mannwhitney_p"] < 0.05).sum()),
                "largest_positive_cliffs_metric": effects.loc[effects["cliffs_delta_above_vs_below"].idxmax(), "metric"],
                "largest_positive_cliffs_delta": float(effects["cliffs_delta_above_vs_below"].max()),
                "largest_negative_cliffs_metric": effects.loc[effects["cliffs_delta_above_vs_below"].idxmin(), "metric"],
                "largest_negative_cliffs_delta": float(effects["cliffs_delta_above_vs_below"].min()),
            }
        ]
    )


def save_sources(long_values: pd.DataFrame, effects: pd.DataFrame, summary: pd.DataFrame) -> None:
    long_values.to_csv(SOURCE_VALUES, index=False)
    effects.to_csv(SOURCE_EFFECTS, index=False)
    summary.to_csv(SOURCE_SUMMARY, index=False)


def style_axis(ax: plt.Axes, cfg: dict) -> None:
    ax.set_facecolor(PANEL_BG)
    ax.grid(axis="y", color="white", linewidth=0.8)
    ax.grid(axis="x", color="white", linewidth=0.45, alpha=0.8)
    ax.tick_params(length=2.5, width=0.45, color="#444444")
    if cfg["formatter"] == "percent":
        ax.yaxis.set_major_formatter(FuncFormatter(percent_formatter))
    elif cfg["formatter"] == "plain3":
        ax.yaxis.set_major_formatter(FuncFormatter(plain3_formatter))


def axis_limits(values: np.ndarray, cfg: dict) -> tuple[float, float]:
    if cfg["ylim"] is not None:
        return cfg["ylim"]
    finite = values[np.isfinite(values)]
    vmin = float(np.nanmin(finite))
    vmax = float(np.nanmax(finite))
    span = vmax - vmin
    if span <= 0:
        span = max(abs(vmax), 1.0)
    lower = max(0.0, vmin - 0.05 * span)
    upper = vmax + 0.08 * span
    return float(lower), float(upper)


def draw_distribution_panel(ax: plt.Axes, long_values: pd.DataFrame, effects: pd.DataFrame, cfg: dict, panel_label: str) -> None:
    metric = cfg["metric"]
    data = long_values[long_values["metric"] == metric].copy()
    below = data.loc[data["Threshold_Group"] == "Below", "value"].dropna().to_numpy(dtype=float)
    above = data.loc[data["Threshold_Group"] == "Above", "value"].dropna().to_numpy(dtype=float)
    values = [below, above]
    colors = [BELOW_COLOR, ABOVE_COLOR]
    positions = [0, 1]

    parts = ax.violinplot(values, positions=positions, widths=0.74, showmeans=False, showmedians=False, showextrema=False)
    for body, color in zip(parts["bodies"], colors):
        body.set_facecolor(color)
        body.set_edgecolor("none")
        body.set_alpha(0.25)

    bp = ax.boxplot(
        values,
        positions=positions,
        widths=0.34,
        patch_artist=True,
        showfliers=False,
        medianprops=dict(color=NEUTRAL_DARK, linewidth=1.0),
        boxprops=dict(edgecolor=NEUTRAL_DARK, linewidth=0.62),
        whiskerprops=dict(color=NEUTRAL_DARK, linewidth=0.52),
        capprops=dict(color=NEUTRAL_DARK, linewidth=0.52),
    )
    for patch, color in zip(bp["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.54)

    rng = np.random.default_rng(RANDOM_STATE + sum(ord(c) for c in metric))
    for pos, group_values, color in zip(positions, values, colors):
        if len(group_values) == 0:
            continue
        sample_size = min(len(group_values), 70)
        sample = rng.choice(group_values, size=sample_size, replace=False)
        jitter = rng.normal(0, 0.055, sample_size)
        ax.scatter(
            np.full(sample_size, pos) + jitter,
            sample,
            s=5.2,
            color=color,
            alpha=0.22,
            linewidth=0,
            rasterized=True,
            zorder=1,
        )

    eff = effects[effects["metric"] == metric].iloc[0]
    med_diff = eff["median_diff_above_minus_below"]
    if cfg["formatter"] == "percent":
        diff_text = f"Delta median={med_diff * 100:+.1f} pp"
    elif cfg["formatter"] == "plain3":
        diff_text = f"Delta median={med_diff:+.3f}"
    else:
        diff_text = f"Delta median={med_diff:+.2g}"

    ymin, ymax = axis_limits(np.r_[below, above], cfg)
    ax.set_ylim(ymin, ymax)
    ax.text(
        0.03,
        0.965,
        f"{p_label(eff['mannwhitney_p'])}\n{diff_text}",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=5.2,
        color=NEUTRAL_DARK,
        linespacing=1.12,
    )
    ax.set_xticks(positions)
    ax.set_xticklabels(["Below", "Above"])
    ax.set_xlim(-0.55, 1.55)
    ax.set_ylabel(cfg["ylabel"])
    panel_title(ax, panel_label, cfg["title"])


def save_figure(fig: plt.Figure) -> None:
    fig.savefig(f"{OUT_BASE}.svg", bbox_inches="tight")
    fig.savefig(f"{OUT_BASE}.pdf", bbox_inches="tight")
    fig.savefig(f"{OUT_BASE}.png", dpi=600, bbox_inches="tight")
    fig.savefig(f"{OUT_BASE}.tiff", dpi=600, bbox_inches="tight")


def main() -> None:
    configure_style()
    event, threshold = load_events()
    long_values = build_long_values(event)
    effects = effect_table(long_values)
    summary = source_summary(event, effects, threshold)
    save_sources(long_values, effects, summary)

    fig = plt.figure(figsize=(mm_to_in(183), mm_to_in(136)))
    gs = fig.add_gridspec(
        2,
        4,
        left=0.070,
        right=0.992,
        bottom=0.110,
        top=0.925,
        wspace=0.34,
        hspace=0.46,
    )
    panel_labels = list("abcdefgh")
    for idx, cfg in enumerate(METRICS):
        ax = fig.add_subplot(gs[idx // 4, idx % 4])
        style_axis(ax, cfg)
        draw_distribution_panel(ax, long_values, effects, cfg, panel_labels[idx])

    handles = [
        Patch(facecolor=BELOW_COLOR, edgecolor="none", alpha=0.65, label=f"Below threshold (n={summary.loc[0, 'n_below']})"),
        Patch(facecolor=ABOVE_COLOR, edgecolor="none", alpha=0.65, label=f"Above threshold (n={summary.loc[0, 'n_above']})"),
    ]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.50, 0.022), ncol=2, frameon=False, handlelength=1.0)
    save_figure(fig)
    plt.close(fig)

    print(f"Saved {OUT_BASE}.svg/.pdf/.png/.tiff")
    print(f"n={len(event)}; threshold={threshold:.6f}")
    print(f"metrics p<0.05: {int(summary.loc[0, 'n_mannwhitney_p_lt_0p05'])}")


if __name__ == "__main__":
    main()
