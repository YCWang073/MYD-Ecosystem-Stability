"""
Figure S29: Complete dose-bin diagnostics for humid versus semi-arid zones.

Panel map:
  a. Full HH/HL/LH/LL state composition across dose bins and AI zones.
  b. Semi-arid minus humid differences for state fractions and unrecovered ratio.
  c. Rank-effect differences for continuous stability metrics.
  d. Fraction of event-zones with unrecovered pixels.
"""

from __future__ import annotations

from pathlib import Path
import warnings

import matplotlib as mpl

mpl.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter
from scipy.stats import fisher_exact, mannwhitneyu


warnings.filterwarnings("ignore", category=UserWarning)


ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "res" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

EVENT_ZONE_CSV = ROOT / "res" / "threshold_detection_diagnostics" / "B_event_zone_level_with_dose.csv"

OUT_BASE = OUT_DIR / "FigureS29_full_dosebin_zone_diagnostics_Nature"
SOURCE_VALUES = OUT_DIR / "FigureS29_dosebin_metric_values.csv"
SOURCE_SUMMARY = OUT_DIR / "FigureS29_dosebin_metric_summary.csv"
SOURCE_COMPARISONS = OUT_DIR / "FigureS29_dosebin_zone_comparisons.csv"
SOURCE_OCCURRENCE = OUT_DIR / "FigureS29_unrecovered_occurrence.csv"

DOSE_BINS = ["Low", "Medium", "High"]
ZONES = ["humid_mask", "semi_arid_mask"]
ZONE_LABELS = {"humid_mask": "Humid", "semi_arid_mask": "Semi-arid"}
ZONE_COLORS = {"humid_mask": "#3F7E98", "semi_arid_mask": "#B7763A"}
ZONE_DARK = {"humid_mask": "#174F66", "semi_arid_mask": "#7C4A21"}

STATE_ORDER = ["LL", "LH", "HL", "HH"]
STATE_METRICS = {
    "LL": "LL_Ratio_w",
    "LH": "LH_Ratio_w",
    "HL": "HL_Ratio_w",
    "HH": "HH_Ratio_w",
}
STATE_COLORS = {
    "HH": "#2F7D5B",
    "HL": "#4F78A8",
    "LH": "#D59A3A",
    "LL": "#B64B4B",
}
STATE_LABELS = {
    "LL": "Low Rt / low Rs",
    "LH": "Low Rt / high Rs",
    "HL": "High Rt / low Rs",
    "HH": "High Rt / high Rs",
}

HEATMAP_METRICS = [
    "LL_Ratio_w",
    "LH_Ratio_w",
    "HL_Ratio_w",
    "HH_Ratio_w",
    "Unrecovered_Ratio_w",
]
CONTINUOUS_METRICS = [
    "Loss_abs_wmean",
    "T2_for_state_wmean",
    "Rt_Resistance_wmean",
    "Rs_Resilience_for_state_wmean",
]
ALL_METRICS = HEATMAP_METRICS + CONTINUOUS_METRICS

METRIC_LABELS = {
    "LL_Ratio_w": "LL state",
    "LH_Ratio_w": "LH state",
    "HL_Ratio_w": "HL state",
    "HH_Ratio_w": "HH state",
    "Unrecovered_Ratio_w": "Unrecovered ratio",
    "Loss_abs_wmean": "Loss",
    "T2_for_state_wmean": "T2",
    "Rt_Resistance_wmean": "Rt resistance",
    "Rs_Resilience_for_state_wmean": "Rs resilience",
}

NEUTRAL_DARK = "#282828"
NEUTRAL_MID = "#707070"
PANEL_BG = "#FAFAFA"
LOW_DOSE_SHADE = "#F3E8C5"


def mm_to_in(value: float) -> float:
    return value / 25.4


def configure_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "font.size": 6.5,
            "axes.titlesize": 7.0,
            "axes.labelsize": 6.2,
            "xtick.labelsize": 5.55,
            "ytick.labelsize": 5.55,
            "legend.fontsize": 5.45,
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


def panel_title(ax: plt.Axes, label: str, title: str, y: float = 1.032) -> None:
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
        0.055,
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


def p_stars(p_value: float) -> str:
    if not np.isfinite(p_value):
        return ""
    if p_value < 0.001:
        return "***"
    if p_value < 0.01:
        return "**"
    if p_value < 0.05:
        return "*"
    return ""


def p_label(p_value: float) -> str:
    if not np.isfinite(p_value):
        return "P=NA"
    if p_value < 0.001:
        return "P<0.001"
    return f"P={p_value:.3f}"


def require_columns(df: pd.DataFrame, cols: list[str], table_name: str) -> None:
    missing = [col for col in cols if col not in df.columns]
    if missing:
        raise ValueError(f"{table_name} missing required columns: {missing}")


def load_event_data() -> pd.DataFrame:
    df = pd.read_csv(EVENT_ZONE_CSV).replace([np.inf, -np.inf], np.nan)
    required = ["Event_ID", "AI_Zone", "Dose_Total", "Pixel_Count", "AreaWeight_Sum", *ALL_METRICS]
    require_columns(df, required, "event-zone table")
    for col in required:
        if col != "AI_Zone":
            df[col] = pd.to_numeric(df[col], errors="coerce")
    for metric in HEATMAP_METRICS:
        df[metric] = df[metric].clip(0.0, 1.0)
    df = df[df["AI_Zone"].isin(ZONES) & df["Dose_Total"].notna()].copy()
    df["Dose_Bin"] = pd.qcut(
        df["Dose_Total"],
        q=[0.0, 0.33, 0.66, 1.0],
        labels=DOSE_BINS,
        duplicates="drop",
    )
    df["Dose_Bin"] = pd.Categorical(df["Dose_Bin"], categories=DOSE_BINS, ordered=True)
    df["Has_Unrecovered"] = (df["Unrecovered_Ratio_w"] > 0).astype(float)
    return df


def build_long_values(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for metric in ALL_METRICS:
        sub = df[["Event_ID", "AI_Zone", "Dose_Total", "Dose_Bin", "Pixel_Count", "AreaWeight_Sum", metric]].copy()
        sub = sub.rename(columns={metric: "value"})
        sub["metric"] = metric
        sub["metric_label"] = METRIC_LABELS[metric]
        sub["zone_label"] = sub["AI_Zone"].map(ZONE_LABELS)
        rows.append(sub)
    return pd.concat(rows, ignore_index=True)


def cliffs_delta_from_u(semi_values: np.ndarray, humid_values: np.ndarray) -> tuple[float, float]:
    semi = semi_values[np.isfinite(semi_values)]
    humid = humid_values[np.isfinite(humid_values)]
    if len(semi) < 3 or len(humid) < 3:
        return np.nan, np.nan
    test = mannwhitneyu(semi, humid, alternative="two-sided")
    delta = 2.0 * float(test.statistic) / (len(semi) * len(humid)) - 1.0
    return delta, float(test.pvalue)


def summarize_metrics(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for metric in ALL_METRICS:
        for dose_bin in DOSE_BINS:
            for zone in ZONES:
                sub = df[(df["Dose_Bin"] == dose_bin) & (df["AI_Zone"] == zone)]
                values = sub[metric].dropna().to_numpy(dtype=float)
                rows.append(
                    {
                        "metric": metric,
                        "metric_label": METRIC_LABELS[metric],
                        "Dose_Bin": dose_bin,
                        "AI_Zone": zone,
                        "zone_label": ZONE_LABELS[zone],
                        "n": int(len(values)),
                        "mean": float(np.nanmean(values)) if len(values) else np.nan,
                        "median": float(np.nanmedian(values)) if len(values) else np.nan,
                        "q25": float(np.nanpercentile(values, 25)) if len(values) else np.nan,
                        "q75": float(np.nanpercentile(values, 75)) if len(values) else np.nan,
                    }
                )
    return pd.DataFrame(rows)


def compare_zones(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for metric in ALL_METRICS:
        for dose_bin in DOSE_BINS:
            humid = df[(df["Dose_Bin"] == dose_bin) & (df["AI_Zone"] == "humid_mask")][metric].dropna().to_numpy(float)
            semi = df[(df["Dose_Bin"] == dose_bin) & (df["AI_Zone"] == "semi_arid_mask")][metric].dropna().to_numpy(float)
            delta, p_value = cliffs_delta_from_u(semi, humid)
            rows.append(
                {
                    "metric": metric,
                    "metric_label": METRIC_LABELS[metric],
                    "Dose_Bin": dose_bin,
                    "n_humid": int(len(humid)),
                    "n_semi_arid": int(len(semi)),
                    "humid_mean": float(np.nanmean(humid)) if len(humid) else np.nan,
                    "semi_arid_mean": float(np.nanmean(semi)) if len(semi) else np.nan,
                    "semi_minus_humid_mean": float(np.nanmean(semi) - np.nanmean(humid)) if len(humid) and len(semi) else np.nan,
                    "humid_median": float(np.nanmedian(humid)) if len(humid) else np.nan,
                    "semi_arid_median": float(np.nanmedian(semi)) if len(semi) else np.nan,
                    "semi_minus_humid_median": float(np.nanmedian(semi) - np.nanmedian(humid)) if len(humid) and len(semi) else np.nan,
                    "cliffs_delta": delta,
                    "mannwhitney_p": p_value,
                    "p_stars": p_stars(p_value),
                }
            )
    return pd.DataFrame(rows)


def wilson_ci(successes: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n <= 0:
        return np.nan, np.nan
    p = successes / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = z * np.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n) / denom
    return max(0.0, center - half), min(1.0, center + half)


def summarize_occurrence(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for dose_bin in DOSE_BINS:
        comparison_counts = {}
        for zone in ZONES:
            sub = df[(df["Dose_Bin"] == dose_bin) & (df["AI_Zone"] == zone)]
            n = int(sub["Has_Unrecovered"].notna().sum())
            successes = int(sub["Has_Unrecovered"].sum())
            lo, hi = wilson_ci(successes, n)
            comparison_counts[zone] = (successes, n - successes)
            rows.append(
                {
                    "Dose_Bin": dose_bin,
                    "AI_Zone": zone,
                    "zone_label": ZONE_LABELS[zone],
                    "n": n,
                    "events_with_unrecovered_pixels": successes,
                    "fraction": successes / n if n else np.nan,
                    "ci_low": lo,
                    "ci_high": hi,
                }
            )

        table = [
            [comparison_counts["semi_arid_mask"][0], comparison_counts["semi_arid_mask"][1]],
            [comparison_counts["humid_mask"][0], comparison_counts["humid_mask"][1]],
        ]
        _, p_value = fisher_exact(table, alternative="two-sided")
        for row in rows[-2:]:
            row["fisher_p"] = float(p_value)
            row["p_label"] = p_label(p_value)
            row["p_stars"] = p_stars(p_value)
    return pd.DataFrame(rows)


def export_source_data(
    values: pd.DataFrame,
    summary: pd.DataFrame,
    comparisons: pd.DataFrame,
    occurrence: pd.DataFrame,
) -> None:
    values.to_csv(SOURCE_VALUES, index=False)
    summary.to_csv(SOURCE_SUMMARY, index=False)
    comparisons.to_csv(SOURCE_COMPARISONS, index=False)
    occurrence.to_csv(SOURCE_OCCURRENCE, index=False)


def draw_state_composition(ax: plt.Axes, summary: pd.DataFrame) -> None:
    ax.set_facecolor(PANEL_BG)
    x_centers = np.arange(len(DOSE_BINS), dtype=float)
    offsets = {"humid_mask": -0.18, "semi_arid_mask": 0.18}
    width = 0.30

    for dose_index, dose_bin in enumerate(DOSE_BINS):
        for zone in ZONES:
            x = x_centers[dose_index] + offsets[zone]
            bottom = 0.0
            for state in STATE_ORDER:
                metric = STATE_METRICS[state]
                row = summary[
                    (summary["Dose_Bin"] == dose_bin)
                    & (summary["AI_Zone"] == zone)
                    & (summary["metric"] == metric)
                ].iloc[0]
                value = float(row["mean"])
                ax.bar(
                    x,
                    value,
                    width=width,
                    bottom=bottom,
                    color=STATE_COLORS[state],
                    edgecolor="white",
                    linewidth=0.50,
                    zorder=3,
                )
                bottom += value
            ax.text(
                x,
                -0.060,
                "H" if zone == "humid_mask" else "S",
                ha="center",
                va="top",
                fontsize=5.4,
                color=ZONE_DARK[zone],
            )

    for sep in [0.5, 1.5]:
        ax.axvline(sep, color="white", lw=1.0, zorder=1)
    ax.set_xlim(-0.55, len(DOSE_BINS) - 0.45)
    ax.set_ylim(-0.075, 1.02)
    ax.set_xticks(x_centers)
    ax.set_xticklabels(DOSE_BINS)
    ax.set_xlabel("MYD dose bin")
    ax.set_ylabel("Mean event-zone fraction")
    ax.yaxis.set_major_formatter(FuncFormatter(percent_formatter))
    ax.grid(axis="y", color="white", lw=0.75, zorder=0)
    ax.tick_params(length=2.5, width=0.45, color="#444444")

    state_handles = [Patch(facecolor=STATE_COLORS[s], edgecolor="none", label=s) for s in STATE_ORDER]
    zone_handles = [
        Line2D([0], [0], color=ZONE_DARK["humid_mask"], marker="o", lw=0, markersize=3.8, label="H humid"),
        Line2D([0], [0], color=ZONE_DARK["semi_arid_mask"], marker="s", lw=0, markersize=3.8, label="S semi-arid"),
    ]
    ax.legend(
        handles=state_handles + zone_handles,
        loc="upper center",
        bbox_to_anchor=(0.50, -0.170),
        ncol=6,
        handlelength=0.9,
        columnspacing=0.65,
        handletextpad=0.30,
        borderaxespad=0.0,
    )
    panel_title(ax, "a", "Full stability-state composition")


def draw_difference_heatmap(
    ax: plt.Axes,
    fig: plt.Figure,
    comparisons: pd.DataFrame,
    metrics: list[str],
    value_col: str,
    scale: float,
    title: str,
    panel_label: str,
    cbar_label: str,
    cmap,
    norm,
    text_formatter,
) -> None:
    matrix = np.full((len(metrics), len(DOSE_BINS)), np.nan)
    text_matrix: list[list[str]] = [["" for _ in DOSE_BINS] for _ in metrics]
    for i, metric in enumerate(metrics):
        for j, dose_bin in enumerate(DOSE_BINS):
            row = comparisons[(comparisons["metric"] == metric) & (comparisons["Dose_Bin"] == dose_bin)].iloc[0]
            value = float(row[value_col]) * scale
            matrix[i, j] = value
            text_matrix[i][j] = text_formatter(metric, value, row["p_stars"])

    im = ax.imshow(matrix, aspect="auto", cmap=cmap, norm=norm)
    ax.set_facecolor(PANEL_BG)
    ax.set_xticks(np.arange(len(DOSE_BINS)))
    ax.set_xticklabels(DOSE_BINS)
    ax.set_yticks(np.arange(len(metrics)))
    ax.set_yticklabels([METRIC_LABELS[m] for m in metrics])
    ax.tick_params(length=0)
    ax.set_xlabel("MYD dose bin")
    for i in range(len(metrics)):
        for j in range(len(DOSE_BINS)):
            color = "white" if abs(matrix[i, j]) > (0.62 * max(abs(norm.vmin), abs(norm.vmax))) else NEUTRAL_DARK
            ax.text(j, i, text_matrix[i][j], ha="center", va="center", fontsize=5.25, color=color)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_xticks(np.arange(-0.5, len(DOSE_BINS), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(metrics), 1), minor=True)
    ax.grid(which="minor", color="white", lw=1.0)
    ax.tick_params(which="minor", bottom=False, left=False)

    cbar = fig.colorbar(im, ax=ax, fraction=0.044, pad=0.018)
    cbar.outline.set_linewidth(0.35)
    cbar.ax.tick_params(labelsize=5.0, length=2.0, width=0.35)
    cbar.set_label(cbar_label, fontsize=5.5, labelpad=2.0)
    panel_title(ax, panel_label, title)


def state_text_formatter(_metric: str, value: float, stars: str) -> str:
    return f"{value:+.1f}{stars}"


def continuous_text_formatter(metric: str, value: float, stars: str) -> str:
    return f"{value:+.2f}{stars}"


def draw_occurrence_panel(ax: plt.Axes, occurrence: pd.DataFrame) -> None:
    ax.set_facecolor(PANEL_BG)
    ax.axvspan(-0.50, 0.50, color=LOW_DOSE_SHADE, alpha=0.30, lw=0, zorder=0)
    x_centers = np.arange(len(DOSE_BINS), dtype=float)
    offsets = {"humid_mask": -0.16, "semi_arid_mask": 0.16}
    for zone in ZONES:
        xs, ys, lo, hi = [], [], [], []
        for i, dose_bin in enumerate(DOSE_BINS):
            row = occurrence[(occurrence["Dose_Bin"] == dose_bin) & (occurrence["AI_Zone"] == zone)].iloc[0]
            x = x_centers[i] + offsets[zone]
            xs.append(x)
            ys.append(float(row["fraction"]))
            lo.append(float(row["ci_low"]))
            hi.append(float(row["ci_high"]))
        ys_arr = np.asarray(ys)
        lo_arr = np.asarray(lo)
        hi_arr = np.asarray(hi)
        ax.plot(xs, ys_arr, color=ZONE_DARK[zone], lw=1.0, alpha=0.90, zorder=3)
        ax.errorbar(
            xs,
            ys_arr,
            yerr=[ys_arr - lo_arr, hi_arr - ys_arr],
            fmt="o" if zone == "humid_mask" else "s",
            ms=4.0,
            mfc=ZONE_COLORS[zone],
            mec="white",
            mew=0.55,
            ecolor=ZONE_DARK[zone],
            elinewidth=0.60,
            capsize=1.8,
            zorder=4,
        )
    for i, dose_bin in enumerate(DOSE_BINS):
        row = occurrence[occurrence["Dose_Bin"] == dose_bin].iloc[0]
        y = min(0.62, max(occurrence[occurrence["Dose_Bin"] == dose_bin]["fraction"]) + 0.085)
        ax.text(i, y, row["p_label"], ha="center", va="bottom", fontsize=5.2, color=NEUTRAL_DARK)
    ax.set_xlim(-0.55, 2.55)
    ax.set_ylim(0.0, 0.66)
    ax.set_xticks(x_centers)
    ax.set_xticklabels(DOSE_BINS)
    ax.set_xlabel("MYD dose bin")
    ax.set_ylabel("Event-zones with unrecovered pixels")
    ax.yaxis.set_major_formatter(FuncFormatter(percent_formatter))
    ax.grid(axis="y", color="white", lw=0.75, zorder=0)
    ax.tick_params(length=2.5, width=0.45, color="#444444")
    handles = [
        Line2D([0], [0], color=ZONE_DARK["humid_mask"], marker="o", markerfacecolor=ZONE_COLORS["humid_mask"], markeredgecolor="white", lw=1.0, markersize=4.0, label="Humid"),
        Line2D([0], [0], color=ZONE_DARK["semi_arid_mask"], marker="s", markerfacecolor=ZONE_COLORS["semi_arid_mask"], markeredgecolor="white", lw=1.0, markersize=4.0, label="Semi-arid"),
        Patch(facecolor=LOW_DOSE_SHADE, edgecolor="none", alpha=0.45, label="Low-dose bin"),
    ]
    ax.legend(handles=handles, loc="upper left", handlelength=1.2, borderaxespad=0.15)
    panel_title(ax, "d", "Unrecovered-pixel occurrence")


def save_figure(fig: plt.Figure) -> None:
    fig.savefig(f"{OUT_BASE}.svg", dpi=600)
    fig.savefig(f"{OUT_BASE}.pdf", dpi=600)
    fig.savefig(f"{OUT_BASE}.png", dpi=600)
    fig.savefig(f"{OUT_BASE}.tiff", dpi=600)


def build_figure() -> tuple[plt.Figure, pd.DataFrame, pd.DataFrame]:
    configure_style()
    event = load_event_data()
    values = build_long_values(event)
    summary = summarize_metrics(event)
    comparisons = compare_zones(event)
    occurrence = summarize_occurrence(event)
    export_source_data(values, summary, comparisons, occurrence)

    fig = plt.figure(figsize=(mm_to_in(183), mm_to_in(150)), dpi=600)
    grid = fig.add_gridspec(
        2,
        2,
        left=0.090,
        right=0.955,
        bottom=0.086,
        top=0.935,
        wspace=0.305,
        hspace=0.430,
        width_ratios=[1.08, 1.00],
    )
    ax_a = fig.add_subplot(grid[0, 0])
    ax_b = fig.add_subplot(grid[0, 1])
    ax_c = fig.add_subplot(grid[1, 0])
    ax_d = fig.add_subplot(grid[1, 1])

    draw_state_composition(ax_a, summary)

    state_cmap = LinearSegmentedColormap.from_list("state_delta", ["#3F7E98", "#F7F7F7", "#B7763A"])
    state_matrix = comparisons[comparisons["metric"].isin(HEATMAP_METRICS)]["semi_minus_humid_mean"].to_numpy(float) * 100.0
    state_vmax = max(10.0, float(np.nanmax(np.abs(state_matrix))) * 1.05)
    draw_difference_heatmap(
        ax_b,
        fig,
        comparisons,
        HEATMAP_METRICS,
        "semi_minus_humid_mean",
        100.0,
        "State and unrecovered-ratio differences",
        "b",
        "Semi-arid - humid (percentage points)",
        state_cmap,
        TwoSlopeNorm(vmin=-state_vmax, vcenter=0.0, vmax=state_vmax),
        state_text_formatter,
    )

    effect_cmap = LinearSegmentedColormap.from_list("rank_effect", ["#3F7E98", "#F7F7F7", "#B7763A"])
    effect_values = comparisons[comparisons["metric"].isin(CONTINUOUS_METRICS)]["cliffs_delta"].to_numpy(float)
    effect_vmax = max(0.22, float(np.nanmax(np.abs(effect_values))) * 1.05)
    draw_difference_heatmap(
        ax_c,
        fig,
        comparisons,
        CONTINUOUS_METRICS,
        "cliffs_delta",
        1.0,
        "Continuous-metric rank effects",
        "c",
        "Cliff's delta (semi-arid > humid)",
        effect_cmap,
        TwoSlopeNorm(vmin=-effect_vmax, vcenter=0.0, vmax=effect_vmax),
        continuous_text_formatter,
    )

    draw_occurrence_panel(ax_d, occurrence)
    return fig, comparisons, occurrence


def main() -> None:
    fig, comparisons, occurrence = build_figure()
    save_figure(fig)
    plt.close(fig)

    low_ll = comparisons[(comparisons["Dose_Bin"] == "Low") & (comparisons["metric"] == "LL_Ratio_w")].iloc[0]
    low_hh = comparisons[(comparisons["Dose_Bin"] == "Low") & (comparisons["metric"] == "HH_Ratio_w")].iloc[0]
    low_rt = comparisons[(comparisons["Dose_Bin"] == "Low") & (comparisons["metric"] == "Rt_Resistance_wmean")].iloc[0]
    low_occ = occurrence[(occurrence["Dose_Bin"] == "Low") & (occurrence["AI_Zone"] == "semi_arid_mask")].iloc[0]
    print(f"Saved {OUT_BASE}.svg/.pdf/.png/.tiff")
    print(f"low-dose LL delta={low_ll['semi_minus_humid_mean'] * 100:.1f} pp, P={low_ll['mannwhitney_p']:.4g}")
    print(f"low-dose HH delta={low_hh['semi_minus_humid_mean'] * 100:.1f} pp, P={low_hh['mannwhitney_p']:.4g}")
    print(f"low-dose Rt delta={low_rt['semi_minus_humid_mean']:.1f}, P={low_rt['mannwhitney_p']:.4g}")
    print(f"low-dose semi-arid unrecovered occurrence={low_occ['fraction']:.3f}")
    print(f"Saved {SOURCE_VALUES}")
    print(f"Saved {SOURCE_SUMMARY}")
    print(f"Saved {SOURCE_COMPARISONS}")
    print(f"Saved {SOURCE_OCCURRENCE}")


if __name__ == "__main__":
    main()
