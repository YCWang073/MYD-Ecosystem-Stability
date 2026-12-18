"""
Figure S8: Sensitivity of monthly MYD definition and agreement with the
Chen-style annual MYD reference.

Panel map:
  a. Monthly MYD event counts across duration-gap definitions.
  b. Yearly IoU and F1 between selected monthly MYD and annual MYD.
  c. Area time series comparison between selected monthly MYD and annual MYD.
"""

from __future__ import annotations

import csv
import re
from pathlib import Path
import warnings

import matplotlib as mpl

mpl.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle
from matplotlib.ticker import FuncFormatter


warnings.filterwarnings("ignore", category=UserWarning)


ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "res" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

COUNT_CSV = ROOT / "res" / "gap&MYD.csv"
COMPARE_DIR = ROOT / "res" / "MYDs" / "MYD_compare"
COMPARE_SUMMARY_CSV = COMPARE_DIR / "candidate_summary_all.csv"
SELECTED_SCHEME = "dur13_gap2"
SELECTED_YEARLY_CSV = COMPARE_DIR / f"{SELECTED_SCHEME}_per_year_metrics.csv"

OUT_BASE = OUT_DIR / "FigureS8_monthly_myd_definition_sensitivity_Nature"
SOURCE_COUNTS = OUT_DIR / "FigureS8_duration_gap_event_count.csv"
SOURCE_CANDIDATES = OUT_DIR / "FigureS8_candidate_definition_agreement.csv"
SOURCE_YEARLY = OUT_DIR / "FigureS8_selected_scheme_yearly_metrics.csv"
SOURCE_SUMMARY = OUT_DIR / "FigureS8_selected_scheme_summary.csv"

COUNT_CMAP = LinearSegmentedColormap.from_list(
    "myd_event_count",
    ["#F5F7F1", "#DCE9D4", "#A9C9A1", "#5F9A8D", "#235B68"],
)
AGREEMENT_COLORS = {
    "IoU": "#4F78A8",
    "F1": "#B35C48",
}
AREA_COLORS = {
    "Annual": "#323232",
    "Monthly": "#1F6F64",
    "Difference": "#D7B981",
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
            "xtick.labelsize": 5.7,
            "ytick.labelsize": 5.7,
            "legend.fontsize": 5.6,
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
        0.040,
        y,
        title,
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=7.0,
        fontweight="bold",
        color="black",
    )


def parse_scheme(scheme: str) -> tuple[int, int]:
    match = re.fullmatch(r"dur(\d+)_gap(\d+)", str(scheme))
    if not match:
        raise ValueError(f"Cannot parse scheme name: {scheme}")
    return int(match.group(1)), int(match.group(2))


def load_count_table() -> pd.DataFrame:
    rows: list[dict[str, int | str | bool]] = []
    with COUNT_CSV.open("r", encoding="utf-8-sig", newline="") as handle:
        lines = [line for line in csv.reader(handle) if line]

    i = 0
    while i < len(lines):
        token = str(lines[i][0]).strip()
        if token.startswith("dur") and token.endswith(":"):
            duration_match = re.search(r"\d+", token)
            if duration_match is None:
                raise ValueError(f"Cannot parse duration from {token}")
            duration = int(duration_match.group())
            gap_header = [int(v) for v in lines[i + 1][1:]]
            count_values = [int(v) for v in lines[i + 2][1:]]
            for gap, count in zip(gap_header, count_values):
                scheme = f"dur{duration}_gap{gap}"
                rows.append(
                    {
                        "candidate": scheme,
                        "duration_months": duration,
                        "gap_months": gap,
                        "monthly_event_count": count,
                        "selected_definition": scheme == SELECTED_SCHEME,
                    }
                )
            i += 3
        else:
            i += 1

    if not rows:
        raise ValueError(f"No duration-gap rows were parsed from {COUNT_CSV}")
    return pd.DataFrame(rows)


def load_candidate_summary() -> tuple[pd.DataFrame, pd.Series]:
    summary = pd.read_csv(COMPARE_SUMMARY_CSV)
    summary = summary.dropna(subset=["candidate"]).copy()
    parsed = summary["candidate"].apply(parse_scheme)
    summary["duration_months"] = [item[0] for item in parsed]
    summary["gap_months"] = [item[1] for item in parsed]
    summary["selected_definition"] = summary["candidate"].eq(SELECTED_SCHEME)
    for col in summary.columns:
        if col != "candidate":
            summary[col] = pd.to_numeric(summary[col], errors="coerce")

    selected = summary.loc[summary["candidate"].eq(SELECTED_SCHEME)]
    if selected.empty:
        raise ValueError(f"{SELECTED_SCHEME} is missing from {COMPARE_SUMMARY_CSV}")
    return summary, selected.iloc[0]


def load_yearly_metrics() -> pd.DataFrame:
    yearly = pd.read_csv(SELECTED_YEARLY_CSV).copy()
    for col in yearly.columns:
        yearly[col] = pd.to_numeric(yearly[col], errors="coerce")
    yearly["ref_area_million_km2"] = yearly["ref_area_km2"] / 1.0e6
    yearly["cand_area_million_km2"] = yearly["cand_area_km2"] / 1.0e6
    yearly["selected_definition"] = SELECTED_SCHEME
    return yearly


def export_source_data(
    count_df: pd.DataFrame,
    candidate_summary: pd.DataFrame,
    yearly: pd.DataFrame,
    selected_summary: pd.Series,
) -> None:
    count_df.to_csv(SOURCE_COUNTS, index=False)
    candidate_summary.to_csv(SOURCE_CANDIDATES, index=False)
    yearly.to_csv(SOURCE_YEARLY, index=False)
    selected_summary.to_frame().T.to_csv(SOURCE_SUMMARY, index=False)


def style_axis(ax: plt.Axes) -> None:
    ax.grid(axis="y", color="#DADADA", linewidth=0.32, alpha=0.72)
    ax.tick_params(axis="both", length=2.4, width=0.42, color="#444444", pad=2)
    ax.set_axisbelow(True)


def style_year_axis(ax: plt.Axes) -> None:
    ax.set_xlim(1980.5, 2022.5)
    ax.set_xticks([1981, 1990, 2000, 2010, 2020])
    ax.set_xlabel("Year")


def annotate_heatmap(ax: plt.Axes, values: np.ndarray, fmt: str = "{:.0f}") -> None:
    finite = values[np.isfinite(values)]
    midpoint = float(np.nanmin(finite) + 0.58 * (np.nanmax(finite) - np.nanmin(finite)))
    for row in range(values.shape[0]):
        for col in range(values.shape[1]):
            value = values[row, col]
            color = "white" if value > midpoint else "#1F1F1F"
            ax.text(
                col,
                row,
                fmt.format(value),
                ha="center",
                va="center",
                fontsize=6.0,
                color=color,
                fontweight="bold" if value > midpoint else "normal",
            )


def plot_count_heatmap(ax: plt.Axes, count_df: pd.DataFrame) -> None:
    durations = sorted(count_df["duration_months"].unique())
    gaps = sorted(count_df["gap_months"].unique())
    grid = (
        count_df.pivot(index="duration_months", columns="gap_months", values="monthly_event_count")
        .loc[durations, gaps]
        .to_numpy(dtype=float)
    )

    image = ax.imshow(grid, cmap=COUNT_CMAP, aspect="auto", interpolation="nearest")
    annotate_heatmap(ax, grid, "{:.0f}")

    selected_duration, selected_gap = parse_scheme(SELECTED_SCHEME)
    row = durations.index(selected_duration)
    col = gaps.index(selected_gap)
    ax.add_patch(Rectangle((col - 0.5, row - 0.5), 1, 1, fill=False, edgecolor="#111111", linewidth=1.20))

    ax.set_xticks(np.arange(len(gaps)), labels=[str(gap) for gap in gaps])
    ax.set_yticks(np.arange(len(durations)), labels=[str(duration) for duration in durations])
    ax.set_xlabel("Allowed gap between dry spells (months)")
    ax.set_ylabel("Minimum event duration (months)")
    ax.set_xticks(np.arange(-0.5, len(gaps), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(durations), 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=0.65)
    ax.tick_params(which="minor", bottom=False, left=False)
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(0.45)
        spine.set_color("#555555")

    cbar = ax.figure.colorbar(image, ax=ax, fraction=0.030, pad=0.018)
    cbar.set_label("Monthly MYD events", labelpad=3)
    cbar.ax.tick_params(length=2.2, width=0.35, pad=1.5)


def plot_yearly_agreement(ax: plt.Axes, yearly: pd.DataFrame) -> None:
    x = yearly["year"].to_numpy(dtype=float)
    iou = yearly["IoU"].to_numpy(dtype=float)
    f1 = yearly["F1"].to_numpy(dtype=float)

    ax.plot(
        x,
        iou,
        color=AGREEMENT_COLORS["IoU"],
        linewidth=1.15,
        marker="o",
        markersize=2.1,
        markeredgewidth=0.0,
        label=f"IoU, mean={np.nanmean(iou):.2f}",
    )
    ax.plot(
        x,
        f1,
        color=AGREEMENT_COLORS["F1"],
        linewidth=1.15,
        marker="o",
        markersize=2.1,
        markeredgewidth=0.0,
        label=f"F1, mean={np.nanmean(f1):.2f}",
    )
    ax.set_ylim(0.60, 1.02)
    ax.set_ylabel("Annual overlap score")
    style_year_axis(ax)
    style_axis(ax)
    ax.legend(loc="lower right", handlelength=1.8, borderaxespad=0.5)


def plot_area_time_series(ax: plt.Axes, yearly: pd.DataFrame, selected_summary: pd.Series) -> None:
    x = yearly["year"].to_numpy(dtype=float)
    ref_area = yearly["ref_area_million_km2"].to_numpy(dtype=float)
    cand_area = yearly["cand_area_million_km2"].to_numpy(dtype=float)

    ax.fill_between(
        x,
        ref_area,
        cand_area,
        color=AREA_COLORS["Difference"],
        alpha=0.30,
        linewidth=0.0,
        label="Difference",
    )
    ax.plot(x, ref_area, color=AREA_COLORS["Annual"], linewidth=1.10, label="Annual MYD")
    ax.plot(x, cand_area, color=AREA_COLORS["Monthly"], linewidth=1.15, label="Monthly MYD")

    r_value = float(selected_summary["area_ts_pearson_r"])
    bias_value = float(selected_summary["area_time_relative_bias"]) * 100.0
    title = f"r={r_value:.2f}; bias={bias_value:+.1f}%"
    ax.legend(loc="upper left", title=title, title_fontsize=5.8, handlelength=1.7, borderaxespad=0.45)
    ax.set_ylabel(r"Affected area ($10^6$ km$^2$)")
    ax.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:.0f}"))
    style_year_axis(ax)
    style_axis(ax)


def build_figure() -> plt.Figure:
    configure_style()
    count_df = load_count_table()
    candidate_summary, selected_summary = load_candidate_summary()
    yearly = load_yearly_metrics()
    export_source_data(count_df, candidate_summary, yearly, selected_summary)

    fig = plt.figure(figsize=(mm_to_in(183), mm_to_in(116)))
    grid = fig.add_gridspec(
        nrows=2,
        ncols=2,
        height_ratios=[0.88, 1.12],
        left=0.070,
        right=0.965,
        bottom=0.085,
        top=0.940,
        hspace=0.46,
        wspace=0.300,
    )

    ax_a = fig.add_subplot(grid[0, :])
    ax_b = fig.add_subplot(grid[1, 0])
    ax_c = fig.add_subplot(grid[1, 1])

    panel_title(ax_a, "a", "Event-count sensitivity across duration-gap definitions", y=1.070)
    plot_count_heatmap(ax_a, count_df)

    panel_title(ax_b, "b", "Yearly overlap with annual MYD")
    plot_yearly_agreement(ax_b, yearly)

    panel_title(ax_c, "c", "Area time series comparison")
    plot_area_time_series(ax_c, yearly, selected_summary)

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
    print(f"Saved {SOURCE_COUNTS}")
    print(f"Saved {SOURCE_CANDIDATES}")
    print(f"Saved {SOURCE_YEARLY}")
    print(f"Saved {SOURCE_SUMMARY}")


if __name__ == "__main__":
    main()
