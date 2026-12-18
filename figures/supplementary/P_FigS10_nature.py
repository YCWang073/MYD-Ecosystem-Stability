"""
Figure S10: Distribution of MYD event attributes.

Panel map:
  a. Duration_Months distribution.
  b. Max_Area_km2 distribution.
  c. I_mean_abs distribution.
  d. I_sum_abs distribution.
  e. Volume_Voxels distribution.
  f. log1p(I_sum_abs) distribution used as Dose_Total.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import warnings

import matplotlib as mpl

mpl.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter, LogLocator, NullFormatter


warnings.filterwarnings("ignore", category=UserWarning)


ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "res" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

EVENT_ATTR_CSV = ROOT / "res" / "MYD_Event_Attr.csv"

OUT_BASE = OUT_DIR / "FigureS10_myd_event_attribute_distributions_Nature"
SOURCE_VALUES = OUT_DIR / "FigureS10_myd_event_attribute_values.csv"
SOURCE_SUMMARY = OUT_DIR / "FigureS10_myd_event_attribute_summary.csv"
SOURCE_HIST = OUT_DIR / "FigureS10_myd_event_attribute_histograms.csv"

PANEL_BG = "#FAFAFA"
NEUTRAL_DARK = "#282828"
NEUTRAL_MID = "#777777"
MEDIAN_COLOR = "#242424"
Q95_COLOR = "#8A8A8A"


@dataclass(frozen=True)
class PanelConfig:
    label: str
    title: str
    column: str
    plot_column: str
    xlabel: str
    color: str
    scale: str = "linear"
    bins: int = 22


PANEL_CONFIGS = [
    PanelConfig(
        label="a",
        title="Duration",
        column="Duration_Months",
        plot_column="Duration_Months",
        xlabel="Duration (months)",
        color="#6F8FB4",
        scale="log",
        bins=22,
    ),
    PanelConfig(
        label="b",
        title="Maximum affected area",
        column="Max_Area_km2",
        plot_column="Max_Area_million_km2",
        xlabel=r"Maximum area ($10^6$ km$^2$)",
        color="#2F806F",
        scale="log",
        bins=24,
    ),
    PanelConfig(
        label="c",
        title="Mean drought deficit",
        column="I_mean_abs",
        plot_column="I_mean_abs",
        xlabel=r"Mean $|SPEI_{12}|$ during event",
        color="#A87C4F",
        scale="linear",
        bins=23,
    ),
    PanelConfig(
        label="d",
        title="Total drought deficit",
        column="I_sum_abs",
        plot_column="I_sum_abs",
        xlabel=r"Total deficit, $\Sigma |SPEI_{12}|$",
        color="#B35C48",
        scale="log",
        bins=25,
    ),
    PanelConfig(
        label="e",
        title="Event volume",
        column="Volume_Voxels",
        plot_column="Volume_Voxels",
        xlabel="Volume (pixel-months)",
        color="#7A6E9A",
        scale="log",
        bins=24,
    ),
    PanelConfig(
        label="f",
        title="Selected total-dose scale",
        column="Dose_Total",
        plot_column="Dose_Total",
        xlabel=r"Dose_Total, $\log(1+\Sigma |SPEI_{12}|)$",
        color="#343434",
        scale="linear",
        bins=24,
    ),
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


def panel_title(ax: plt.Axes, label: str, title: str, y: float = 1.045) -> None:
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


def load_events() -> pd.DataFrame:
    df = pd.read_csv(EVENT_ATTR_CSV)
    required = ["Event_ID", "Duration_Months", "Max_Area_km2", "I_mean_abs", "I_sum_abs", "Volume_Voxels"]
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns in MYD event attribute table: {missing}")

    for col in required:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    if "Start_Time" in df:
        df["Start_Time"] = pd.to_datetime(df["Start_Time"], errors="coerce")
    if "End_Time" in df:
        df["End_Time"] = pd.to_datetime(df["End_Time"], errors="coerce")
    if "Peak_Time" in df:
        df["Peak_Time"] = pd.to_datetime(df["Peak_Time"], errors="coerce")

    df = df.dropna(subset=required).copy()
    df = df[(df["Duration_Months"] > 0) & (df["Max_Area_km2"] > 0) & (df["I_sum_abs"] > 0) & (df["Volume_Voxels"] > 0)]
    df["Max_Area_million_km2"] = df["Max_Area_km2"] / 1.0e6
    df["Dose_Total"] = np.log1p(df["I_sum_abs"])
    return df


def finite_values(df: pd.DataFrame, column: str) -> np.ndarray:
    values = df[column].to_numpy(dtype=float)
    return values[np.isfinite(values)]


def log_bins(values: np.ndarray, n_bins: int) -> np.ndarray:
    positive = values[np.isfinite(values) & (values > 0)]
    if positive.size == 0:
        raise ValueError("Cannot create log bins for non-positive values.")
    vmin = float(np.nanmin(positive))
    vmax = float(np.nanmax(positive))
    if np.isclose(vmin, vmax):
        return np.array([vmin * 0.9, vmax * 1.1])
    return np.geomspace(vmin, vmax, n_bins + 1)


def linear_bins(values: np.ndarray, n_bins: int) -> np.ndarray:
    vmin = float(np.nanmin(values))
    vmax = float(np.nanmax(values))
    if np.isclose(vmin, vmax):
        return np.array([vmin - 0.5, vmax + 0.5])
    pad = (vmax - vmin) * 0.02
    return np.linspace(vmin - pad, vmax + pad, n_bins + 1)


def make_bins(values: np.ndarray, cfg: PanelConfig) -> np.ndarray:
    if cfg.scale == "log":
        return log_bins(values, cfg.bins)
    return linear_bins(values, cfg.bins)


def format_number(value: float, cfg: PanelConfig) -> str:
    if not np.isfinite(value):
        return "NA"
    if cfg.column == "Duration_Months":
        return f"{value:.0f} mo"
    if cfg.column == "Max_Area_km2":
        return f"{value:.2g}"
    if cfg.column == "I_mean_abs":
        return f"{value:.2f}"
    if cfg.column == "Dose_Total":
        return f"{value:.2f}"
    if value >= 1.0e6:
        return f"{value / 1.0e6:.1f}M"
    if value >= 1.0e3:
        return f"{value / 1.0e3:.1f}k"
    return f"{value:.0f}"


def compact_log_tick(value: float, _position: int | None = None) -> str:
    if value <= 0 or not np.isfinite(value):
        return ""
    if value >= 1.0e6:
        return f"{value / 1.0e6:g}M"
    if value >= 1.0e3:
        return f"{value / 1.0e3:g}k"
    if value >= 1:
        return f"{value:g}"
    return f"{value:.3g}"


def style_distribution_axis(ax: plt.Axes, cfg: PanelConfig) -> None:
    ax.set_facecolor(PANEL_BG)
    ax.grid(axis="y", color="#D8D8D8", linewidth=0.34, alpha=0.72)
    ax.tick_params(axis="both", length=2.4, width=0.42, color="#444444", pad=2)
    ax.set_axisbelow(True)
    ax.set_ylabel("Events")
    ax.set_xlabel(cfg.xlabel, labelpad=2.0)
    if cfg.scale == "log":
        ax.set_xscale("log")
        ax.xaxis.set_major_locator(LogLocator(base=10, numticks=5))
        ax.xaxis.set_major_formatter(FuncFormatter(compact_log_tick))
        ax.xaxis.set_minor_locator(LogLocator(base=10, subs=np.arange(2, 10) * 0.1, numticks=20))
        ax.xaxis.set_minor_formatter(NullFormatter())


def draw_quantile_markers(ax: plt.Axes, values: np.ndarray, cfg: PanelConfig) -> None:
    median = float(np.nanpercentile(values, 50))
    q95 = float(np.nanpercentile(values, 95))
    ymax = ax.get_ylim()[1]
    ax.axvline(median, color=MEDIAN_COLOR, linewidth=0.85, zorder=4)
    ax.axvline(q95, color=Q95_COLOR, linewidth=0.85, linestyle=(0, (3, 2)), zorder=4)
    ax.text(
        0.985,
        0.930,
        f"median {format_number(median, cfg)}\n95th {format_number(q95, cfg)}",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=5.3,
        color=NEUTRAL_DARK,
        bbox=dict(boxstyle="round,pad=0.20", fc="white", ec="none", alpha=0.84),
    )
    ax.set_ylim(0, ymax)


def draw_distribution(ax: plt.Axes, df: pd.DataFrame, cfg: PanelConfig) -> tuple[np.ndarray, np.ndarray]:
    values = finite_values(df, cfg.plot_column)
    bins = make_bins(values, cfg)
    counts, edges = np.histogram(values, bins=bins)
    ax.hist(
        values,
        bins=bins,
        color=cfg.color,
        edgecolor="white",
        linewidth=0.52,
        alpha=0.88,
        zorder=3,
    )
    style_distribution_axis(ax, cfg)
    draw_quantile_markers(ax, values, cfg)
    return counts, edges


def summarize_events(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for cfg in PANEL_CONFIGS:
        values = finite_values(df, cfg.plot_column)
        raw_values = finite_values(df, cfg.column)
        rows.append(
            {
                "Panel": cfg.label,
                "Variable": cfg.column,
                "Plotted_variable": cfg.plot_column,
                "N_events": int(values.size),
                "Min": float(np.nanmin(raw_values)),
                "Q01": float(np.nanpercentile(raw_values, 1)),
                "Q05": float(np.nanpercentile(raw_values, 5)),
                "Q25": float(np.nanpercentile(raw_values, 25)),
                "Median": float(np.nanpercentile(raw_values, 50)),
                "Q75": float(np.nanpercentile(raw_values, 75)),
                "Q90": float(np.nanpercentile(raw_values, 90)),
                "Q95": float(np.nanpercentile(raw_values, 95)),
                "Q99": float(np.nanpercentile(raw_values, 99)),
                "Max": float(np.nanmax(raw_values)),
                "Mean": float(np.nanmean(raw_values)),
                "Q99_to_median_ratio": float(np.nanpercentile(raw_values, 99) / np.nanpercentile(raw_values, 50)),
                "Plotted_min": float(np.nanmin(values)),
                "Plotted_median": float(np.nanpercentile(values, 50)),
                "Plotted_q95": float(np.nanpercentile(values, 95)),
                "Plotted_max": float(np.nanmax(values)),
            }
        )
    return pd.DataFrame(rows)


def export_source_data(
    df: pd.DataFrame,
    summary: pd.DataFrame,
    histogram_rows: list[dict[str, float | int | str]],
) -> None:
    cols = [
        "Event_ID",
        "Start_Time",
        "End_Time",
        "Peak_Time",
        "Duration_Months",
        "Max_Area_km2",
        "Max_Area_million_km2",
        "I_mean_abs",
        "I_max_abs",
        "I_sum_abs",
        "Volume_Voxels",
        "Dose_Total",
        "Global_Centroid_Lat",
        "Global_Centroid_Lon",
    ]
    export_cols = [col for col in cols if col in df.columns]
    df[export_cols].to_csv(SOURCE_VALUES, index=False)
    summary.to_csv(SOURCE_SUMMARY, index=False)
    pd.DataFrame(histogram_rows).to_csv(SOURCE_HIST, index=False)


def build_figure() -> plt.Figure:
    configure_style()
    df = load_events()
    summary = summarize_events(df)

    fig = plt.figure(figsize=(mm_to_in(183), mm_to_in(118)), dpi=600)
    gs = fig.add_gridspec(
        2,
        3,
        left=0.070,
        right=0.985,
        top=0.920,
        bottom=0.105,
        wspace=0.300,
        hspace=0.520,
    )

    histogram_rows: list[dict[str, float | int | str]] = []
    axes = [fig.add_subplot(gs[i, j]) for i in range(2) for j in range(3)]
    for ax, cfg in zip(axes, PANEL_CONFIGS):
        counts, edges = draw_distribution(ax, df, cfg)
        panel_title(ax, cfg.label, cfg.title)
        for index, count in enumerate(counts):
            histogram_rows.append(
                {
                    "Panel": cfg.label,
                    "Variable": cfg.column,
                    "Plotted_variable": cfg.plot_column,
                    "Bin_lower": float(edges[index]),
                    "Bin_upper": float(edges[index + 1]),
                    "Event_count": int(count),
                }
            )

    legend_handles = [
        Line2D([0], [0], color=MEDIAN_COLOR, linewidth=0.90, label="Median"),
        Line2D([0], [0], color=Q95_COLOR, linewidth=0.90, linestyle=(0, (3, 2)), label="95th percentile"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="lower center",
        bbox_to_anchor=(0.52, 0.010),
        ncol=2,
        handlelength=2.2,
        columnspacing=1.5,
        frameon=False,
    )
    export_source_data(df, summary, histogram_rows)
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
    print(f"Saved {SOURCE_VALUES}")
    print(f"Saved {SOURCE_SUMMARY}")
    print(f"Saved {SOURCE_HIST}")


if __name__ == "__main__":
    main()
