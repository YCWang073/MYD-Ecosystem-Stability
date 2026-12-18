"""
Figure S15: Raw I_sum_abs distribution and log1p transformation effect.

Panel map:
  a. Raw I_sum_abs distribution in original units, shown on a log x-axis.
  b. Dose_Total = log1p(I_sum_abs) distribution on the model scale.
  c. Percentile-position comparison before and after log1p compression.
  d. Monotonic raw-to-log1p mapping with threshold and bootstrap CI.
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
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter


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
BOOT_SUMMARY_CSV = ROOT / "res" / "threshold_detection" / "B_main_threshold_bootstrap_summary.csv"

OUT_BASE = OUT_DIR / "FigureS15_isum_log1p_transformation_Nature"
SOURCE_VALUES = OUT_DIR / "FigureS15_isum_log1p_event_values.csv"
SOURCE_HIST = OUT_DIR / "FigureS15_isum_log1p_histograms.csv"
SOURCE_QUANTILES = OUT_DIR / "FigureS15_isum_log1p_quantiles.csv"
SOURCE_THRESHOLD = OUT_DIR / "FigureS15_isum_log1p_threshold_summary.csv"

MIN_PIXEL_COUNT = 5

RAW_COLOR = "#B35C48"
LOG_COLOR = "#2F806F"
RAW_LIGHT = "#E7B6A8"
LOG_LIGHT = "#B8D9CC"
THRESHOLD_COLOR = "#2D2D2D"
CI_COLOR = "#9A9A9A"
NEUTRAL_DARK = "#282828"
NEUTRAL_MID = "#6D6D6D"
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


def compact_number(value: float, _position: int | None = None) -> str:
    if not np.isfinite(value):
        return ""
    abs_value = abs(value)
    if abs_value >= 1.0e6:
        return f"{value / 1.0e6:g}M"
    if abs_value >= 1.0e3:
        return f"{value / 1.0e3:g}k"
    if abs_value >= 100:
        return f"{value:.0f}"
    if abs_value >= 10:
        return f"{value:.0f}"
    if abs_value >= 1:
        return f"{value:g}"
    return f"{value:.2g}"


def load_inputs() -> tuple[pd.DataFrame, pd.Series, pd.Series]:
    event = pd.read_csv(EVENT_DOSE_CSV).replace([np.inf, -np.inf], np.nan)
    required = ["Event_ID", "Pixel_Count", "AreaWeight_Sum", "LL_Ratio_w", "I_sum_abs"]
    missing = [col for col in required if col not in event.columns]
    if missing:
        raise ValueError(f"Event-dose table missing required columns: {missing}")

    for col in required:
        event[col] = pd.to_numeric(event[col], errors="coerce")
    event = event[
        (event["Pixel_Count"] >= MIN_PIXEL_COUNT)
        & event["LL_Ratio_w"].notna()
        & event["AreaWeight_Sum"].notna()
        & event["I_sum_abs"].notna()
        & (event["I_sum_abs"] > 0)
    ].copy()
    event["Dose_Total"] = np.log1p(event["I_sum_abs"])

    main_result = pd.read_csv(MAIN_RESULT_CSV).iloc[0]
    boot_summary = pd.read_csv(BOOT_SUMMARY_CSV).iloc[0]
    return event, main_result, boot_summary


def threshold_summary(event: pd.DataFrame, main_result: pd.Series, boot_summary: pd.Series) -> pd.DataFrame:
    threshold_log = float(main_result["threshold"])
    q025_log = float(boot_summary["threshold_q025"])
    q975_log = float(boot_summary["threshold_q975"])
    threshold_raw = float(np.expm1(threshold_log))
    q025_raw = float(np.expm1(q025_log))
    q975_raw = float(np.expm1(q975_log))

    above = event["Dose_Total"] > threshold_log
    return pd.DataFrame(
        [
            {
                "sample_filter": f"Pixel_Count >= {MIN_PIXEL_COUNT}; LL_Ratio_w, AreaWeight_Sum, I_sum_abs finite",
                "n_events": int(len(event)),
                "threshold_log1p": threshold_log,
                "threshold_raw_I_sum_abs": threshold_raw,
                "threshold_q025_log1p": q025_log,
                "threshold_q975_log1p": q975_log,
                "threshold_q025_raw_I_sum_abs": q025_raw,
                "threshold_q975_raw_I_sum_abs": q975_raw,
                "n_above_threshold": int(above.sum()),
                "share_above_threshold": float(above.mean()),
                "median_raw_I_sum_abs": float(event["I_sum_abs"].median()),
                "q95_raw_I_sum_abs": float(event["I_sum_abs"].quantile(0.95)),
                "q99_raw_I_sum_abs": float(event["I_sum_abs"].quantile(0.99)),
                "max_raw_I_sum_abs": float(event["I_sum_abs"].max()),
                "median_log1p": float(event["Dose_Total"].median()),
                "q95_log1p": float(event["Dose_Total"].quantile(0.95)),
                "q99_log1p": float(event["Dose_Total"].quantile(0.99)),
                "max_log1p": float(event["Dose_Total"].max()),
            }
        ]
    )


def make_log_bins(values: np.ndarray, n_bins: int = 24) -> np.ndarray:
    positive = values[np.isfinite(values) & (values > 0)]
    return np.geomspace(float(positive.min()), float(positive.max()), n_bins + 1)


def make_linear_bins(values: np.ndarray, n_bins: int = 24) -> np.ndarray:
    vmin = float(np.nanmin(values))
    vmax = float(np.nanmax(values))
    pad = (vmax - vmin) * 0.02
    return np.linspace(vmin - pad, vmax + pad, n_bins + 1)


def hist_source(panel: str, values: np.ndarray, bins: np.ndarray) -> pd.DataFrame:
    counts, edges = np.histogram(values, bins=bins)
    return pd.DataFrame(
        {
            "panel": panel,
            "bin_left": edges[:-1],
            "bin_right": edges[1:],
            "bin_center": 0.5 * (edges[:-1] + edges[1:]),
            "count": counts.astype(int),
        }
    )


def quantile_source(event: pd.DataFrame) -> pd.DataFrame:
    probabilities = np.r_[
        np.linspace(0.0, 0.90, 91),
        np.linspace(0.91, 0.99, 9),
        np.array([0.995, 1.0]),
    ]
    raw_q = event["I_sum_abs"].quantile(probabilities).to_numpy(dtype=float)
    log_q = event["Dose_Total"].quantile(probabilities).to_numpy(dtype=float)

    raw_range = raw_q[-1] - raw_q[0]
    log_range = log_q[-1] - log_q[0]
    raw_pos = (raw_q - raw_q[0]) / raw_range if raw_range > 0 else np.zeros_like(raw_q)
    log_pos = (log_q - log_q[0]) / log_range if log_range > 0 else np.zeros_like(log_q)

    return pd.DataFrame(
        {
            "probability": probabilities,
            "percentile": probabilities * 100.0,
            "I_sum_abs": raw_q,
            "Dose_Total_log1p": log_q,
            "I_sum_abs_minmax_position": raw_pos,
            "log1p_minmax_position": log_pos,
        }
    )


def write_source_tables(
    event: pd.DataFrame,
    hist_df: pd.DataFrame,
    quant_df: pd.DataFrame,
    threshold_df: pd.DataFrame,
) -> None:
    threshold_log = float(threshold_df.loc[0, "threshold_log1p"])
    values = event[["Event_ID", "Pixel_Count", "AreaWeight_Sum", "LL_Ratio_w", "I_sum_abs", "Dose_Total"]].copy()
    values["Above_Threshold"] = values["Dose_Total"] > threshold_log
    values.to_csv(SOURCE_VALUES, index=False)
    hist_df.to_csv(SOURCE_HIST, index=False)
    quant_df.to_csv(SOURCE_QUANTILES, index=False)
    threshold_df.to_csv(SOURCE_THRESHOLD, index=False)


def style_axis(ax: plt.Axes) -> None:
    ax.set_facecolor(PANEL_BG)
    ax.grid(axis="y", color="white", linewidth=0.8)
    ax.grid(axis="x", color="white", linewidth=0.45, alpha=0.75)
    ax.tick_params(length=2.5, width=0.45, color="#444444")


def draw_threshold_lines(
    ax: plt.Axes,
    threshold: float,
    ci_low: float,
    ci_high: float,
    orientation: str = "vertical",
    label: bool = False,
) -> None:
    if orientation == "vertical":
        ax.axvspan(ci_low, ci_high, color=CI_COLOR, alpha=0.18, lw=0, zorder=1)
        ax.axvline(threshold, color=THRESHOLD_COLOR, lw=0.9, ls="--", zorder=5)
        if label:
            ymax = ax.get_ylim()[1]
            ax.text(
                threshold,
                ymax * 0.96,
                "T",
                ha="center",
                va="top",
                fontsize=5.6,
                color=THRESHOLD_COLOR,
                fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="none", alpha=0.8),
                zorder=6,
            )
    elif orientation == "horizontal":
        ax.axhspan(ci_low, ci_high, color=CI_COLOR, alpha=0.18, lw=0, zorder=1)
        ax.axhline(threshold, color=THRESHOLD_COLOR, lw=0.9, ls="--", zorder=5)
    else:
        raise ValueError(f"Unknown orientation: {orientation}")


def draw_panel_a(ax: plt.Axes, event: pd.DataFrame, threshold_df: pd.DataFrame) -> pd.DataFrame:
    values = event["I_sum_abs"].to_numpy(dtype=float)
    bins = make_log_bins(values, n_bins=25)
    counts, edges, patches = ax.hist(values, bins=bins, color=RAW_LIGHT, edgecolor="white", linewidth=0.45, zorder=3)
    for patch, left in zip(patches, edges[:-1]):
        if left >= threshold_df.loc[0, "threshold_raw_I_sum_abs"]:
            patch.set_facecolor(RAW_COLOR)
            patch.set_alpha(0.88)
        else:
            patch.set_alpha(0.78)

    ax.set_xscale("log")
    ax.xaxis.set_major_locator(LogLocator(base=10, numticks=6))
    ax.xaxis.set_minor_locator(LogLocator(base=10, subs=np.arange(2, 10) * 0.1, numticks=12))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.xaxis.set_major_formatter(FuncFormatter(compact_number))
    ax.set_xlabel(r"Raw total deficit, $\Sigma |SPEI_{12}|$")
    ax.set_ylabel("Event count")
    ax.set_ylim(0, max(counts) * 1.17)
    draw_threshold_lines(
        ax,
        float(threshold_df.loc[0, "threshold_raw_I_sum_abs"]),
        float(threshold_df.loc[0, "threshold_q025_raw_I_sum_abs"]),
        float(threshold_df.loc[0, "threshold_q975_raw_I_sum_abs"]),
        label=True,
    )
    ax.legend(
        handles=[
            Patch(facecolor=RAW_LIGHT, edgecolor="none", label="Below T"),
            Patch(facecolor=RAW_COLOR, edgecolor="none", label="Above T"),
            Line2D([0], [0], color=THRESHOLD_COLOR, lw=0.9, ls="--", label="Threshold"),
        ],
        loc="upper right",
        handlelength=1.4,
        handletextpad=0.45,
        borderaxespad=0.35,
    )
    ax.text(
        0.025,
        0.94,
        f"n={len(event)}",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=5.7,
        color=NEUTRAL_DARK,
    )
    panel_title(ax, "a", "Raw distribution")
    return hist_source("a_raw_I_sum_abs", values, bins)


def draw_panel_b(ax: plt.Axes, event: pd.DataFrame, threshold_df: pd.DataFrame) -> pd.DataFrame:
    values = event["Dose_Total"].to_numpy(dtype=float)
    bins = make_linear_bins(values, n_bins=25)
    counts, edges, patches = ax.hist(values, bins=bins, color=LOG_LIGHT, edgecolor="white", linewidth=0.45, zorder=3)
    for patch, right in zip(patches, edges[1:]):
        if right > threshold_df.loc[0, "threshold_log1p"]:
            patch.set_facecolor(LOG_COLOR)
            patch.set_alpha(0.88)
        else:
            patch.set_alpha(0.78)

    ax.set_xlabel(r"Dose_Total, $\log(1+\Sigma |SPEI_{12}|)$")
    ax.set_ylabel("Event count")
    ax.set_ylim(0, max(counts) * 1.17)
    draw_threshold_lines(
        ax,
        float(threshold_df.loc[0, "threshold_log1p"]),
        float(threshold_df.loc[0, "threshold_q025_log1p"]),
        float(threshold_df.loc[0, "threshold_q975_log1p"]),
        label=True,
    )
    ax.legend(
        handles=[
            Patch(facecolor=LOG_LIGHT, edgecolor="none", label="Below T"),
            Patch(facecolor=LOG_COLOR, edgecolor="none", label="Above T"),
            Line2D([0], [0], color=THRESHOLD_COLOR, lw=0.9, ls="--", label="Threshold"),
        ],
        loc="upper right",
        handlelength=1.4,
        handletextpad=0.45,
        borderaxespad=0.35,
    )
    threshold = threshold_df.iloc[0]
    ax.text(
        0.025,
        0.94,
        f"T={threshold['threshold_log1p']:.2f}\n95% CI {threshold['threshold_q025_log1p']:.2f}-{threshold['threshold_q975_log1p']:.2f}",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=5.5,
        color=NEUTRAL_DARK,
        linespacing=1.15,
    )
    panel_title(ax, "b", "Model-scale distribution")
    return hist_source("b_log1p_Dose_Total", values, bins)


def draw_panel_c(ax: plt.Axes, quant_df: pd.DataFrame) -> None:
    ax.plot(
        quant_df["percentile"],
        quant_df["I_sum_abs_minmax_position"],
        color=RAW_COLOR,
        lw=1.25,
        label="Raw scale",
        zorder=3,
    )
    ax.plot(
        quant_df["percentile"],
        quant_df["log1p_minmax_position"],
        color=LOG_COLOR,
        lw=1.35,
        label="log1p scale",
        zorder=4,
    )
    markers = quant_df[quant_df["probability"].isin([0.5, 0.75, 0.9, 0.95, 0.99])]
    ax.scatter(
        markers["percentile"],
        markers["I_sum_abs_minmax_position"],
        s=12,
        color=RAW_COLOR,
        edgecolor="white",
        linewidth=0.45,
        zorder=5,
    )
    ax.scatter(
        markers["percentile"],
        markers["log1p_minmax_position"],
        s=12,
        color=LOG_COLOR,
        edgecolor="white",
        linewidth=0.45,
        zorder=6,
    )
    ax.set_xlim(0, 100)
    ax.set_ylim(-0.02, 1.04)
    ax.set_xlabel("Event percentile")
    ax.set_ylabel("Position within observed range")
    ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _pos: f"{value:.1f}"))
    ax.legend(loc="upper left", handlelength=1.7, borderaxespad=0.25)
    panel_title(ax, "c", "Percentile compression")


def draw_panel_d(ax: plt.Axes, event: pd.DataFrame, threshold_df: pd.DataFrame) -> None:
    x_min = float(event["I_sum_abs"].min())
    x_max = float(event["I_sum_abs"].max())
    x_grid = np.geomspace(x_min, x_max, 500)
    y_grid = np.log1p(x_grid)
    threshold = threshold_df.iloc[0]
    threshold_raw = float(threshold["threshold_raw_I_sum_abs"])
    threshold_log = float(threshold["threshold_log1p"])
    q025_raw = float(threshold["threshold_q025_raw_I_sum_abs"])
    q975_raw = float(threshold["threshold_q975_raw_I_sum_abs"])
    q025_log = float(threshold["threshold_q025_log1p"])
    q975_log = float(threshold["threshold_q975_log1p"])

    ax.fill_betweenx(
        [np.log1p(x_min), np.log1p(x_max)],
        q025_raw,
        q975_raw,
        color=CI_COLOR,
        alpha=0.16,
        lw=0,
        zorder=1,
    )
    ax.fill_between(x_grid, q025_log, q975_log, color=CI_COLOR, alpha=0.10, lw=0, zorder=1)
    ax.plot(x_grid, y_grid, color=NEUTRAL_DARK, lw=1.35, zorder=4)
    ax.scatter(
        event["I_sum_abs"],
        event["Dose_Total"],
        s=7,
        color=LOG_COLOR,
        alpha=0.18,
        linewidth=0,
        zorder=3,
    )
    ax.axvline(threshold_raw, color=THRESHOLD_COLOR, lw=0.9, ls="--", zorder=5)
    ax.axhline(threshold_log, color=THRESHOLD_COLOR, lw=0.9, ls="--", zorder=5)
    ax.scatter([threshold_raw], [threshold_log], s=24, color=THRESHOLD_COLOR, edgecolor="white", linewidth=0.55, zorder=6)
    ax.set_xscale("log")
    ax.xaxis.set_major_locator(LogLocator(base=10, numticks=6))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.xaxis.set_major_formatter(FuncFormatter(compact_number))
    ax.set_xlabel(r"Raw total deficit, $\Sigma |SPEI_{12}|$")
    ax.set_ylabel(r"$\log(1+\Sigma |SPEI_{12}|)$")
    ax.text(
        0.04,
        0.94,
        f"raw T={threshold_raw / 1.0e3:.2f}k\nlog1p T={threshold_log:.2f}",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=5.5,
        color=NEUTRAL_DARK,
        linespacing=1.15,
    )
    panel_title(ax, "d", "Threshold mapping")


def save_figure(fig: plt.Figure) -> None:
    fig.savefig(f"{OUT_BASE}.svg", bbox_inches="tight")
    fig.savefig(f"{OUT_BASE}.pdf", bbox_inches="tight")
    fig.savefig(f"{OUT_BASE}.png", dpi=600, bbox_inches="tight")
    fig.savefig(f"{OUT_BASE}.tiff", dpi=600, bbox_inches="tight")


def main() -> None:
    configure_style()
    event, main_result, boot_summary = load_inputs()
    threshold_df = threshold_summary(event, main_result, boot_summary)
    quant_df = quantile_source(event)

    fig = plt.figure(figsize=(mm_to_in(183), mm_to_in(118)))
    gs = fig.add_gridspec(
        2,
        2,
        left=0.055,
        right=0.99,
        bottom=0.085,
        top=0.94,
        wspace=0.24,
        hspace=0.34,
    )
    axes = [
        fig.add_subplot(gs[0, 0]),
        fig.add_subplot(gs[0, 1]),
        fig.add_subplot(gs[1, 0]),
        fig.add_subplot(gs[1, 1]),
    ]
    for ax in axes:
        style_axis(ax)

    hist_raw = draw_panel_a(axes[0], event, threshold_df)
    hist_log = draw_panel_b(axes[1], event, threshold_df)
    draw_panel_c(axes[2], quant_df)
    draw_panel_d(axes[3], event, threshold_df)

    hist_df = pd.concat([hist_raw, hist_log], ignore_index=True)
    write_source_tables(event, hist_df, quant_df, threshold_df)
    save_figure(fig)
    plt.close(fig)

    print(f"Saved {OUT_BASE}.svg/.pdf/.png/.tiff")
    print(f"n={len(event)}")
    print(
        "threshold log1p="
        f"{threshold_df.loc[0, 'threshold_log1p']:.6f}; "
        "raw="
        f"{threshold_df.loc[0, 'threshold_raw_I_sum_abs']:.3f}"
    )


if __name__ == "__main__":
    main()
