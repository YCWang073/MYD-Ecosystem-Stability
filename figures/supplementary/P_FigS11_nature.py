"""
Figure S11: Overview of 720 ecological-stability parameter-screening schemes.

Panel map:
  a. State-ready sample and event support across all schemes.
  b. Median retained state-ready fraction across ecological threshold and
     minimum MYD duration.
  c. Median unrecovered fraction across recovery threshold and stability months.
  d. Percentile position of selected A/B/C schemes within the full screening set.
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
from matplotlib.patches import Rectangle
from matplotlib.ticker import FuncFormatter


warnings.filterwarnings("ignore", category=UserWarning)


ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "res" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

SCREEN_CSV = ROOT / "res" / "scheme_runs_from_step35" / "scheme_screening_summary01.csv"
SELECTED_CSV = ROOT / "res" / "selected_scheme_runs" / "selected_schemes_summary.csv"

OUT_BASE = OUT_DIR / "FigureS11_ecostability_parameter_screening_Nature"
SOURCE_ALL = OUT_DIR / "FigureS11_parameter_screening_all_schemes.csv"
SOURCE_HEATMAPS = OUT_DIR / "FigureS11_parameter_screening_heatmap_summary.csv"
SOURCE_SELECTED = OUT_DIR / "FigureS11_selected_scheme_percentiles.csv"

SELECTED_SCHEMES = {
    "A": "lag18_rec0p0_stable3_ecom0p1_mindur6",
    "B": "lag18_rec0p0_stable3_ecom0p05_mindur6",
    "C": "lag18_rec0p0_stable3_ecom0p1_mindur3",
}
SELECTED_COLORS = {
    "A": "#6F8FB4",
    "B": "#B35C48",
    "C": "#2F806F",
}
ECO_COLORS = {
    -0.05: "#4F78A8",
    -0.10: "#2F806F",
    -0.15: "#B35C48",
}
PANEL_BG = "#FAFAFA"
NEUTRAL = "#333333"
GRID = "#D8D8D8"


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


def base_scheme_name(name: str) -> str:
    name = str(name)
    if name.startswith(("A_", "B_", "C_")):
        return name.split("_", 1)[1]
    return name


def load_data() -> tuple[pd.DataFrame, pd.DataFrame]:
    screen = pd.read_csv(SCREEN_CSV).replace([np.inf, -np.inf], np.nan)
    selected = pd.read_csv(SELECTED_CSV).replace([np.inf, -np.inf], np.nan)
    numeric_cols = [
        "n_total",
        "n_events_total",
        "qc_ok_ratio",
        "n_for_state",
        "n_events_for_state",
        "for_state_ratio",
        "loss_median",
        "T1_median",
        "T2_for_state_median",
        "Rt_median",
        "Rs_for_state_median",
        "recovered_ratio",
        "unrecovered_ratio",
        "loss_after_event_ratio",
        "lag_months",
        "recovery_threshold",
        "stable_months",
        "min_valid_ratio",
        "eco_threshold_main",
        "min_duration_main",
    ]
    for df in [screen, selected]:
        for col in numeric_cols:
            if col in df:
                df[col] = pd.to_numeric(df[col], errors="coerce")
    selected["scheme_base"] = selected["scheme"].map(base_scheme_name)
    selected["scheme_label"] = selected["scheme"].str[0]

    screen = screen.dropna(subset=["scheme", "n_for_state", "n_events_for_state", "for_state_ratio"]).copy()
    screen["for_state_percent"] = screen["for_state_ratio"] * 100.0
    screen["recovered_percent"] = screen["recovered_ratio"] * 100.0
    screen["unrecovered_percent"] = screen["unrecovered_ratio"] * 100.0
    selected["for_state_percent"] = selected["for_state_ratio"] * 100.0
    selected["recovered_percent"] = selected["recovered_ratio"] * 100.0
    selected["unrecovered_percent"] = selected["unrecovered_ratio"] * 100.0
    return screen, selected


def selected_row(screen: pd.DataFrame, label: str) -> pd.Series:
    scheme = SELECTED_SCHEMES[label]
    row = screen.loc[screen["scheme"].eq(scheme)]
    if row.empty:
        raise ValueError(f"Selected scheme not found in screening table: {scheme}")
    return row.iloc[0]


def style_axis(ax: plt.Axes) -> None:
    ax.set_facecolor(PANEL_BG)
    ax.grid(color=GRID, linewidth=0.34, alpha=0.74)
    ax.tick_params(axis="both", length=2.4, width=0.42, color="#444444", pad=2)
    ax.set_axisbelow(True)


def compact_int(value: float, _pos=None) -> str:
    if not np.isfinite(value):
        return ""
    if abs(value) >= 1000:
        return f"{value / 1000:.0f}k"
    return f"{value:.0f}"


def draw_panel_a(ax: plt.Axes, screen: pd.DataFrame) -> None:
    for eco, group in screen.groupby("eco_threshold_main", sort=True):
        ax.scatter(
            group["n_for_state"],
            group["n_events_for_state"],
            s=14,
            color=ECO_COLORS.get(round(float(eco), 2), "#777777"),
            alpha=0.40,
            linewidths=0,
            label=f"{eco:.2f}",
            zorder=2,
        )

    offsets = {"A": (1.06, -18), "B": (1.02, 14), "C": (1.05, 18)}
    for label in ["A", "B", "C"]:
        row = selected_row(screen, label)
        ax.scatter(
            row["n_for_state"],
            row["n_events_for_state"],
            s=56,
            marker="o",
            facecolor=SELECTED_COLORS[label],
            edgecolor="white",
            linewidth=1.0,
            zorder=5,
        )
        scale, dy = offsets[label]
        ax.text(
            row["n_for_state"] * scale,
            row["n_events_for_state"] + dy,
            label,
            ha="left",
            va="center",
            fontsize=6.2,
            fontweight="bold",
            color=SELECTED_COLORS[label],
            bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.78),
            zorder=6,
        )

    ax.set_xscale("log")
    ax.set_xlim(1200, 80000)
    ax.set_ylim(120, 735)
    ax.xaxis.set_major_formatter(FuncFormatter(compact_int))
    ax.set_xlabel("State-ready pixel samples")
    ax.set_ylabel("State-ready MYD events")
    style_axis(ax)
    legend = ax.legend(
        title="Eco threshold",
        loc="lower right",
        title_fontsize=5.6,
        handletextpad=0.2,
        borderaxespad=0.4,
        labelspacing=0.25,
    )
    for handle in legend.legend_handles:
        handle.set_alpha(0.85)
        handle.set_sizes([28])
    ax.text(
        0.02,
        0.96,
        f"n={len(screen)} schemes",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=5.6,
        color=NEUTRAL,
    )


def annotated_heatmap(
    ax: plt.Axes,
    data: pd.DataFrame,
    row_col: str,
    col_col: str,
    value_col: str,
    row_values: list[float | int],
    col_values: list[float | int],
    cmap: str,
    label: str,
    fmt: str,
    selected_cells: dict[str, tuple[float | int, float | int]],
) -> mpl.image.AxesImage:
    pivot = (
        data.pivot(index=row_col, columns=col_col, values=value_col)
        .reindex(index=row_values, columns=col_values)
        .to_numpy(dtype=float)
    )
    image = ax.imshow(pivot, cmap=cmap, aspect="auto", interpolation="nearest")
    finite = pivot[np.isfinite(pivot)]
    threshold = np.nanmin(finite) + 0.58 * (np.nanmax(finite) - np.nanmin(finite))
    for i in range(pivot.shape[0]):
        for j in range(pivot.shape[1]):
            value = pivot[i, j]
            if not np.isfinite(value):
                continue
            color = "white" if value > threshold else "#202020"
            ax.text(j, i, fmt.format(value), ha="center", va="center", fontsize=5.6, color=color)

    for label_text, (row_value, col_value) in selected_cells.items():
        if row_value in row_values and col_value in col_values:
            i = row_values.index(row_value)
            j = col_values.index(col_value)
            ax.add_patch(
                Rectangle(
                    (j - 0.48, i - 0.48),
                    0.96,
                    0.96,
                    fill=False,
                    edgecolor=SELECTED_COLORS[label_text[0]],
                    linewidth=1.05,
                    zorder=5,
                )
            )
            ax.text(
                j + 0.36,
                i - 0.34,
                label_text,
                ha="right",
                va="top",
                fontsize=5.3,
                fontweight="bold",
                color=SELECTED_COLORS[label_text[0]],
                bbox=dict(boxstyle="round,pad=0.07", fc="white", ec="none", alpha=0.76),
                zorder=6,
            )

    ax.set_xticks(np.arange(len(col_values)), labels=[str(v) for v in col_values])
    ax.set_yticks(np.arange(len(row_values)), labels=[str(v) for v in row_values])
    ax.set_xlabel(label)
    ax.set_xticks(np.arange(-0.5, len(col_values), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(row_values), 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=0.64)
    ax.tick_params(which="minor", bottom=False, left=False)
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_color("#555555")
        spine.set_linewidth(0.42)
    return image


def draw_panel_b(fig: plt.Figure, ax: plt.Axes, screen: pd.DataFrame) -> pd.DataFrame:
    heat = (
        screen.groupby(["eco_threshold_main", "min_duration_main"], observed=True)
        .agg(
            for_state_percent=("for_state_percent", "median"),
            n_schemes=("scheme", "size"),
            n_events_for_state=("n_events_for_state", "median"),
        )
        .reset_index()
    )
    rows = [-0.05, -0.10, -0.15]
    cols = [3, 6, 9, 12]
    image = annotated_heatmap(
        ax,
        heat,
        "eco_threshold_main",
        "min_duration_main",
        "for_state_percent",
        rows,
        cols,
        "YlGnBu",
        "Minimum event duration (months)",
        "{:.1f}",
        {"B": (-0.05, 6), "A": (-0.10, 6), "C": (-0.10, 3)},
    )
    ax.set_ylabel("Ecological anomaly threshold")
    cbar = fig.colorbar(image, ax=ax, fraction=0.050, pad=0.020)
    cbar.set_label("State-ready fraction (%)", labelpad=2)
    cbar.ax.tick_params(labelsize=5.1, length=1.8, width=0.35, pad=1.5)
    cbar.outline.set_linewidth(0.35)
    return heat.assign(Panel="b")


def draw_panel_c(fig: plt.Figure, ax: plt.Axes, screen: pd.DataFrame) -> pd.DataFrame:
    heat = (
        screen.groupby(["recovery_threshold", "stable_months"], observed=True)
        .agg(
            unrecovered_percent=("unrecovered_percent", "median"),
            recovered_percent=("recovered_percent", "median"),
            n_schemes=("scheme", "size"),
        )
        .reset_index()
    )
    rows = [-0.5, -0.25, 0.0]
    cols = [3, 6, 9, 12]
    image = annotated_heatmap(
        ax,
        heat,
        "recovery_threshold",
        "stable_months",
        "unrecovered_percent",
        rows,
        cols,
        "YlOrRd",
        "Stable recovery months",
        "{:.1f}",
        {"A/B/C": (0.0, 3)},
    )
    ax.set_ylabel("Recovery threshold")
    cbar = fig.colorbar(image, ax=ax, fraction=0.050, pad=0.020)
    cbar.set_label("Unrecovered fraction (%)", labelpad=2)
    cbar.ax.tick_params(labelsize=5.1, length=1.8, width=0.35, pad=1.5)
    cbar.outline.set_linewidth(0.35)
    return heat.assign(Panel="c")


PROFILE_METRICS = [
    ("n_for_state", "Pixel\nsamples"),
    ("n_events_for_state", "MYD\nevents"),
    ("for_state_ratio", "State-ready\nfraction"),
    ("loss_median", "Median\nloss"),
    ("Rt_median", "Median\nRt"),
    ("Rs_for_state_median", "Median\nRs"),
    ("recovered_ratio", "Recovered\nfraction"),
]


def percentile_position(series: pd.Series, value: float) -> float:
    values = pd.to_numeric(series, errors="coerce").dropna().to_numpy(dtype=float)
    if values.size == 0 or not np.isfinite(value):
        return np.nan
    return float(np.mean(values <= value) * 100.0)


def selected_profile(screen: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for label in ["A", "B", "C"]:
        row = selected_row(screen, label)
        for metric, metric_label in PROFILE_METRICS:
            value = float(row[metric])
            rows.append(
                {
                    "Scheme_label": label,
                    "Scheme": row["scheme"],
                    "Metric": metric,
                    "Metric_label": metric_label,
                    "Value": value,
                    "Percentile_within_720": percentile_position(screen[metric], value),
                    "Screening_median": float(np.nanmedian(screen[metric])),
                    "Screening_q05": float(np.nanpercentile(screen[metric], 5)),
                    "Screening_q95": float(np.nanpercentile(screen[metric], 95)),
                }
            )
    return pd.DataFrame(rows)


def draw_panel_d(ax: plt.Axes, profile: pd.DataFrame) -> None:
    labels = [label for _, label in PROFILE_METRICS]
    y = np.arange(len(labels))
    ax.axvspan(5, 95, color="#ECECEC", zorder=0)
    ax.axvline(50, color="#9A9A9A", linewidth=0.55, linestyle=(0, (3, 2)), zorder=1)
    ax.hlines(y, 0, 100, color="#E0E0E0", linewidth=0.45, zorder=1)
    for scheme_label, group in profile.groupby("Scheme_label", sort=False):
        positions = []
        for metric, _metric_label in PROFILE_METRICS:
            value = group.loc[group["Metric"].eq(metric), "Percentile_within_720"].iloc[0]
            positions.append(value)
        ax.scatter(
            positions,
            y,
            s=31,
            color=SELECTED_COLORS[scheme_label],
            edgecolor="white",
            linewidth=0.55,
            zorder=4,
            label=scheme_label,
        )
    ax.set_xlim(0, 100)
    ax.set_yticks(y, labels=labels)
    ax.invert_yaxis()
    ax.set_xlabel("Percentile within 720 schemes")
    ax.set_ylabel("")
    style_axis(ax)
    ax.grid(axis="x", color=GRID, linewidth=0.34, alpha=0.78)
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower right", ncol=3, handletextpad=0.2, columnspacing=0.7, borderaxespad=0.4)


def export_sources(screen: pd.DataFrame, heatmaps: pd.DataFrame, profile: pd.DataFrame) -> None:
    cols = [
        "scheme",
        "n_total",
        "n_events_total",
        "qc_ok_ratio",
        "n_for_state",
        "n_events_for_state",
        "for_state_ratio",
        "loss_median",
        "T1_median",
        "T2_for_state_median",
        "Rt_median",
        "Rs_for_state_median",
        "recovered_ratio",
        "unrecovered_ratio",
        "loss_after_event_ratio",
        "lag_months",
        "recovery_threshold",
        "stable_months",
        "min_valid_ratio",
        "eco_threshold_main",
        "min_duration_main",
    ]
    screen[[c for c in cols if c in screen.columns]].to_csv(SOURCE_ALL, index=False)
    heatmaps.to_csv(SOURCE_HEATMAPS, index=False)
    profile.to_csv(SOURCE_SELECTED, index=False)


def build_figure() -> plt.Figure:
    configure_style()
    screen, _selected = load_data()
    profile = selected_profile(screen)

    fig = plt.figure(figsize=(mm_to_in(183), mm_to_in(118)), dpi=600)
    gs = fig.add_gridspec(
        2,
        2,
        left=0.070,
        right=0.950,
        top=0.920,
        bottom=0.095,
        wspace=0.260,
        hspace=0.470,
    )
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 0])
    ax_d = fig.add_subplot(gs[1, 1])

    panel_title(ax_a, "a", "Sample support across screening space")
    draw_panel_a(ax_a, screen)

    panel_title(ax_b, "b", "State-ready fraction by event filter")
    heat_b = draw_panel_b(fig, ax_b, screen)

    panel_title(ax_c, "c", "Unrecovered fraction by recovery rule")
    heat_c = draw_panel_c(fig, ax_c, screen)

    panel_title(ax_d, "d", "Selected schemes within full screening space")
    draw_panel_d(ax_d, profile)

    export_sources(screen, pd.concat([heat_b, heat_c], ignore_index=True, sort=False), profile)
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
    print(f"Saved {SOURCE_ALL}")
    print(f"Saved {SOURCE_HEATMAPS}")
    print(f"Saved {SOURCE_SELECTED}")


if __name__ == "__main__":
    main()
