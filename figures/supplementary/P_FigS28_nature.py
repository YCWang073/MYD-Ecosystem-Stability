"""
Figure S28: Zone-specific continuous stability-metric responses.

Panel map:
  a. Threshold-support matrix for continuous stability metrics.
  b. Loss magnitude dose response in humid and semi-arid zones.
  c. Rs resilience dose response in humid and semi-arid zones.
  d. Recovery-time T2 dose response in humid and semi-arid zones.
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
from matplotlib.ticker import FuncFormatter


warnings.filterwarnings("ignore", category=UserWarning)


ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "res" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

EVENT_ZONE_CSV = ROOT / "res" / "threshold_detection_diagnostics" / "B_event_zone_level_with_dose.csv"
RESULTS_CSV = ROOT / "res" / "threshold_detection_diagnostics" / "check4_event_zone_AI_multi_response_results.csv"

OUT_BASE = OUT_DIR / "FigureS28_zone_specific_continuous_stability_Nature"
SOURCE_VALUES = OUT_DIR / "FigureS28_continuous_metric_panel_values.csv"
SOURCE_BINS = OUT_DIR / "FigureS28_continuous_metric_binned_means.csv"
SOURCE_FITS = OUT_DIR / "FigureS28_continuous_metric_fits.csv"
SOURCE_RESULTS = OUT_DIR / "FigureS28_continuous_metric_threshold_summary.csv"

ZONES = ["humid_mask", "semi_arid_mask"]
ZONE_LABELS = {"humid_mask": "Humid", "semi_arid_mask": "Semi-arid"}
ZONE_COLORS = {"humid_mask": "#3F7E98", "semi_arid_mask": "#B7763A"}
ZONE_DARK = {"humid_mask": "#174F66", "semi_arid_mask": "#7C4A21"}

MATRIX_METRICS = [
    "Loss_abs_wmean",
    "Rt_Resistance_wmean",
    "Rs_Resilience_for_state_wmean",
    "T2_for_state_wmean",
]

PLOT_METRICS = [
    "Loss_abs_wmean",
    "Rs_Resilience_for_state_wmean",
    "T2_for_state_wmean",
]

METRIC_LABELS = {
    "Loss_abs_wmean": "Loss",
    "Rt_Resistance_wmean": "Rt resistance",
    "Rs_Resilience_for_state_wmean": "Rs resilience",
    "T2_for_state_wmean": "Recovery time T2",
}

METRIC_TITLES = {
    "Loss_abs_wmean": "Loss magnitude",
    "Rs_Resilience_for_state_wmean": "Rs resilience",
    "T2_for_state_wmean": "Recovery time T2",
}

METRIC_YLABELS = {
    "Loss_abs_wmean": "Weighted loss",
    "Rs_Resilience_for_state_wmean": "Rs resilience",
    "T2_for_state_wmean": "T2 (months)",
}

SUPPORT_COLORS = {"Strong": "#2F806F", "Moderate": "#9AA968", "Weak": "#D8D8D8"}
NEUTRAL_DARK = "#282828"
NEUTRAL_MID = "#707070"
PANEL_BG = "#FAFAFA"

N_BINS = 12
FIT_POINTS = 360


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


def require_columns(df: pd.DataFrame, cols: list[str], table_name: str) -> None:
    missing = [col for col in cols if col not in df.columns]
    if missing:
        raise ValueError(f"{table_name} missing required columns: {missing}")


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
        0.062,
        y,
        title,
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=7.0,
        fontweight="bold",
        color="black",
    )


def rs_formatter(value: float, _pos: int) -> str:
    return f"{value:.2f}" if value >= 0.1 else f"{value:.02f}"


def weighted_lstsq(x_design: np.ndarray, y: np.ndarray, weights: np.ndarray) -> np.ndarray:
    weights = np.where(np.isfinite(weights) & (weights > 0), weights, 1.0)
    w_sqrt = np.sqrt(weights)
    beta, *_ = np.linalg.lstsq(x_design * w_sqrt[:, None], y * w_sqrt, rcond=None)
    return beta


def weighted_mean(values: pd.Series, weights: pd.Series) -> float:
    v = values.to_numpy(dtype=float)
    w = weights.to_numpy(dtype=float)
    valid = np.isfinite(v) & np.isfinite(w) & (w > 0)
    if valid.sum() == 0:
        return np.nan
    return float(np.average(v[valid], weights=w[valid]))


def support_rule(row: pd.Series) -> bool:
    return (
        float(row["delta_aic_linear_minus_piecewise"]) >= 2.0
        and float(row["delta_bic_linear_minus_piecewise"]) > 0.0
        and float(row["p_slope_change"]) < 0.05
    )


def support_class(row: pd.Series) -> str:
    if bool(row["threshold_supported"]):
        return "Strong" if float(row["delta_aic_linear_minus_piecewise"]) >= 10.0 else "Moderate"
    return "Weak"


def load_inputs() -> tuple[pd.DataFrame, pd.DataFrame]:
    event = pd.read_csv(EVENT_ZONE_CSV).replace([np.inf, -np.inf], np.nan)
    required_event = ["Event_ID", "AI_Zone", "Dose_Total", "Pixel_Count", "AreaWeight_Sum", *MATRIX_METRICS]
    require_columns(event, required_event, "event-zone table")
    for col in ["Event_ID", "Dose_Total", "Pixel_Count", "AreaWeight_Sum", *MATRIX_METRICS]:
        event[col] = pd.to_numeric(event[col], errors="coerce")
    event = event[event["AI_Zone"].isin(ZONES)].copy()

    results = pd.read_csv(RESULTS_CSV).replace([np.inf, -np.inf], np.nan)
    required_results = [
        "group",
        "y_col",
        "n",
        "threshold",
        "delta_aic_linear_minus_piecewise",
        "delta_bic_linear_minus_piecewise",
        "slope_before",
        "slope_after",
        "slope_change",
        "p_slope_change",
    ]
    require_columns(results, required_results, "threshold-results table")
    for col in required_results:
        if col not in {"group", "y_col"}:
            results[col] = pd.to_numeric(results[col], errors="coerce")
    results = results[results["group"].isin(ZONES) & results["y_col"].isin(MATRIX_METRICS)].copy()
    results["threshold_supported"] = results.apply(support_rule, axis=1)
    results["support_class"] = results.apply(support_class, axis=1)
    results["zone_label"] = results["group"].map(ZONE_LABELS)
    results["metric_label"] = results["y_col"].map(METRIC_LABELS)
    return event, results


def fit_curve(sub: pd.DataFrame, metric: str, threshold: float | None) -> pd.DataFrame:
    clean = sub[["Dose_Total", metric, "AreaWeight_Sum"]].dropna().copy()
    x = clean["Dose_Total"].to_numpy(dtype=float)
    y = clean[metric].to_numpy(dtype=float)
    w = clean["AreaWeight_Sum"].to_numpy(dtype=float)
    if len(clean) < 4:
        return pd.DataFrame()

    x_grid = np.linspace(float(np.nanmin(x)), float(np.nanmax(x)), FIT_POINTS)
    if threshold is None:
        x_design = np.column_stack([np.ones_like(x), x])
        beta = weighted_lstsq(x_design, y, w)
        pred = np.column_stack([np.ones_like(x_grid), x_grid]) @ beta
        fit_type = "linear"
    else:
        x_design = np.column_stack([np.ones_like(x), x, np.maximum(0.0, x - threshold)])
        beta = weighted_lstsq(x_design, y, w)
        pred = np.column_stack([np.ones_like(x_grid), x_grid, np.maximum(0.0, x_grid - threshold)]) @ beta
        fit_type = "piecewise"

    pred = np.clip(pred, 0.0, None)
    return pd.DataFrame({"Dose_Total": x_grid, "fit_value": pred, "fit_type": fit_type})


def binned_weighted_means(sub: pd.DataFrame, metric: str) -> pd.DataFrame:
    clean = sub[["Dose_Total", metric, "AreaWeight_Sum", "Pixel_Count"]].dropna().copy()
    clean = clean.sort_values("Dose_Total")
    if len(clean) < 4:
        return pd.DataFrame()

    try:
        clean["bin"] = pd.qcut(clean["Dose_Total"], q=N_BINS, duplicates="drop")
        grouped = clean.groupby("bin", observed=True)
        rows = []
        for bin_id, (_, group) in enumerate(grouped, start=1):
            rows.append(
                {
                    "bin_id": bin_id,
                    "Dose_Total": weighted_mean(group["Dose_Total"], group["AreaWeight_Sum"]),
                    "value": weighted_mean(group[metric], group["AreaWeight_Sum"]),
                    "n": int(len(group)),
                    "weight_sum": float(group["AreaWeight_Sum"].sum()),
                    "pixel_count_sum": float(group["Pixel_Count"].sum()),
                    "dose_min": float(group["Dose_Total"].min()),
                    "dose_max": float(group["Dose_Total"].max()),
                }
            )
        return pd.DataFrame(rows)
    except ValueError:
        return pd.DataFrame(
            {
                "bin_id": [1],
                "Dose_Total": [weighted_mean(clean["Dose_Total"], clean["AreaWeight_Sum"])],
                "value": [weighted_mean(clean[metric], clean["AreaWeight_Sum"])],
                "n": [int(len(clean))],
                "weight_sum": [float(clean["AreaWeight_Sum"].sum())],
                "pixel_count_sum": [float(clean["Pixel_Count"].sum())],
                "dose_min": [float(clean["Dose_Total"].min())],
                "dose_max": [float(clean["Dose_Total"].max())],
            }
        )


def build_panel_data(event: pd.DataFrame, results: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    value_rows = []
    bin_rows = []
    fit_rows = []
    for metric in PLOT_METRICS:
        for zone in ZONES:
            row = results[(results["group"] == zone) & (results["y_col"] == metric)].iloc[0]
            sub = event[event["AI_Zone"] == zone].copy()
            sub = sub[["Event_ID", "AI_Zone", "Dose_Total", "Pixel_Count", "AreaWeight_Sum", metric]].dropna()
            sub = sub.rename(columns={metric: "value"})
            sub["metric"] = metric
            sub["metric_label"] = METRIC_LABELS[metric]
            sub["zone_label"] = ZONE_LABELS[zone]
            value_rows.append(sub)

            bins = binned_weighted_means(event[event["AI_Zone"] == zone], metric)
            bins["AI_Zone"] = zone
            bins["zone_label"] = ZONE_LABELS[zone]
            bins["metric"] = metric
            bins["metric_label"] = METRIC_LABELS[metric]
            bin_rows.append(bins)

            threshold = float(row["threshold"]) if bool(row["threshold_supported"]) else None
            fit = fit_curve(event[event["AI_Zone"] == zone], metric, threshold)
            fit["AI_Zone"] = zone
            fit["zone_label"] = ZONE_LABELS[zone]
            fit["metric"] = metric
            fit["metric_label"] = METRIC_LABELS[metric]
            fit["threshold_supported"] = bool(row["threshold_supported"])
            fit["threshold"] = float(row["threshold"]) if np.isfinite(row["threshold"]) else np.nan
            fit_rows.append(fit)

    return (
        pd.concat(value_rows, ignore_index=True),
        pd.concat(bin_rows, ignore_index=True),
        pd.concat(fit_rows, ignore_index=True),
    )


def export_source_data(
    values: pd.DataFrame,
    bins: pd.DataFrame,
    fits: pd.DataFrame,
    results: pd.DataFrame,
) -> None:
    values.to_csv(SOURCE_VALUES, index=False)
    bins.to_csv(SOURCE_BINS, index=False)
    fits.to_csv(SOURCE_FITS, index=False)
    results.to_csv(SOURCE_RESULTS, index=False)


def style_axis(ax: plt.Axes) -> None:
    ax.set_facecolor(PANEL_BG)
    ax.grid(axis="both", color="white", lw=0.75, zorder=0)
    ax.tick_params(length=2.5, width=0.45, color="#444444")


def draw_support_matrix(ax: plt.Axes, results: pd.DataFrame) -> None:
    ax.set_facecolor(PANEL_BG)
    for i, metric in enumerate(MATRIX_METRICS):
        y = len(MATRIX_METRICS) - 1 - i
        for j, zone in enumerate(ZONES):
            row = results[(results["group"] == zone) & (results["y_col"] == metric)].iloc[0]
            color = SUPPORT_COLORS[row["support_class"]]
            ax.add_patch(
                Rectangle(
                    (j - 0.42, y - 0.40),
                    0.84,
                    0.80,
                    facecolor=color,
                    edgecolor="white",
                    linewidth=0.65,
                    zorder=2,
                )
            )
            if row["threshold_supported"]:
                text = f"T={row['threshold']:.2f}\ndAIC={row['delta_aic_linear_minus_piecewise']:.0f}"
                txt_color = "white" if row["support_class"] == "Strong" else NEUTRAL_DARK
            else:
                text = f"no threshold\ndBIC={row['delta_bic_linear_minus_piecewise']:.1f}"
                txt_color = NEUTRAL_DARK
            ax.text(j, y, text, ha="center", va="center", fontsize=5.2, linespacing=1.05, color=txt_color, zorder=3)

    ax.set_xlim(-0.55, 1.55)
    ax.set_ylim(-0.50, len(MATRIX_METRICS) - 0.45)
    ax.set_xticks(range(len(ZONES)))
    ax.set_xticklabels([ZONE_LABELS[z] for z in ZONES])
    ax.set_yticks(np.arange(len(MATRIX_METRICS))[::-1])
    ax.set_yticklabels([METRIC_LABELS[m] for m in MATRIX_METRICS])
    ax.tick_params(axis="both", length=0)
    handles = [
        Patch(facecolor=SUPPORT_COLORS["Strong"], edgecolor="none", label="Strong"),
        Patch(facecolor=SUPPORT_COLORS["Moderate"], edgecolor="none", label="Moderate"),
        Patch(facecolor=SUPPORT_COLORS["Weak"], edgecolor="none", label="Weak/no threshold"),
    ]
    ax.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.50, -0.105),
        ncol=3,
        handlelength=0.85,
        handletextpad=0.30,
        columnspacing=0.78,
        borderaxespad=0.0,
    )
    panel_title(ax, "a", "Continuous-threshold support")


def set_metric_axis(ax: plt.Axes, metric: str, values: pd.DataFrame, fits: pd.DataFrame) -> None:
    y = values[values["metric"] == metric]["value"].to_numpy(dtype=float)
    fit_y = fits[fits["metric"] == metric]["fit_value"].to_numpy(dtype=float)
    combined = np.concatenate([y[np.isfinite(y)], fit_y[np.isfinite(fit_y)]])
    if len(combined) == 0:
        return
    lower = 0.0
    upper = float(np.nanquantile(combined, 0.985))
    if metric == "T2_for_state_wmean":
        upper = max(upper, 35.0)
    upper = upper * 1.10 if upper > 0 else 1.0
    ax.set_ylim(lower, upper)
    if metric == "Rs_Resilience_for_state_wmean":
        ax.yaxis.set_major_formatter(FuncFormatter(rs_formatter))


def draw_metric_panel(
    ax: plt.Axes,
    metric: str,
    values: pd.DataFrame,
    bins: pd.DataFrame,
    fits: pd.DataFrame,
    results: pd.DataFrame,
    label: str,
) -> None:
    style_axis(ax)
    for zone in ZONES:
        zone_values = values[(values["metric"] == metric) & (values["AI_Zone"] == zone)]
        zone_bins = bins[(bins["metric"] == metric) & (bins["AI_Zone"] == zone)]
        zone_fits = fits[(fits["metric"] == metric) & (fits["AI_Zone"] == zone)]
        row = results[(results["group"] == zone) & (results["y_col"] == metric)].iloc[0]

        weights = zone_values["AreaWeight_Sum"].to_numpy(dtype=float)
        if np.nanmax(weights) > 0:
            sizes = 6 + 28 * np.sqrt(weights / np.nanmax(weights))
        else:
            sizes = np.full(len(zone_values), 10.0)
        ax.scatter(
            zone_values["Dose_Total"],
            zone_values["value"],
            s=sizes,
            color=ZONE_COLORS[zone],
            alpha=0.115,
            edgecolor="none",
            zorder=2,
        )

        linestyle = "-" if bool(row["threshold_supported"]) else "--"
        linewidth = 1.35 if bool(row["threshold_supported"]) else 1.05
        alpha = 0.98 if bool(row["threshold_supported"]) else 0.58
        ax.plot(
            zone_fits["Dose_Total"],
            zone_fits["fit_value"],
            color=ZONE_DARK[zone],
            lw=linewidth,
            ls=linestyle,
            alpha=alpha,
            zorder=4,
        )
        ax.scatter(
            zone_bins["Dose_Total"],
            zone_bins["value"],
            s=22 if zone == "humid_mask" else 24,
            color=ZONE_COLORS[zone],
            marker="o" if zone == "humid_mask" else "s",
            edgecolor="white",
            linewidth=0.55,
            zorder=5,
        )

        if bool(row["threshold_supported"]):
            ax.axvline(
                float(row["threshold"]),
                color=ZONE_DARK[zone],
                lw=0.75,
                ls=":",
                alpha=0.90,
                zorder=3,
            )

    set_metric_axis(ax, metric, values, fits)
    ax.set_xlim(2.55, 14.25)
    ax.set_xlabel("Dose_Total (log1p I_sum_abs)")
    ax.set_ylabel(METRIC_YLABELS[metric])
    panel_title(ax, label, METRIC_TITLES[metric])

    summary_lines = []
    for zone in ZONES:
        row = results[(results["group"] == zone) & (results["y_col"] == metric)].iloc[0]
        if bool(row["threshold_supported"]):
            summary_lines.append(f"{ZONE_LABELS[zone]} T={row['threshold']:.2f}")
        else:
            summary_lines.append(f"{ZONE_LABELS[zone]} no T")
    ax.text(
        0.018,
        0.965,
        "\n".join(summary_lines),
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=5.25,
        color=NEUTRAL_DARK,
        linespacing=1.10,
        bbox=dict(facecolor=PANEL_BG, edgecolor="none", boxstyle="square,pad=0.12", alpha=0.88),
        zorder=6,
    )


def save_figure(fig: plt.Figure) -> None:
    fig.savefig(f"{OUT_BASE}.svg", dpi=600)
    fig.savefig(f"{OUT_BASE}.pdf", dpi=600)
    fig.savefig(f"{OUT_BASE}.png", dpi=600)
    fig.savefig(f"{OUT_BASE}.tiff", dpi=600)


def build_figure() -> tuple[plt.Figure, pd.DataFrame]:
    configure_style()
    event, results = load_inputs()
    values, bins, fits = build_panel_data(event, results)
    export_source_data(values, bins, fits, results)

    fig = plt.figure(figsize=(mm_to_in(183), mm_to_in(142)), dpi=600)
    gs = fig.add_gridspec(
        2,
        2,
        left=0.105,
        right=0.985,
        bottom=0.082,
        top=0.935,
        wspace=0.285,
        hspace=0.365,
        width_ratios=[0.86, 1.14],
    )
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 0])
    ax_d = fig.add_subplot(gs[1, 1])

    draw_support_matrix(ax_a, results)
    draw_metric_panel(ax_b, "Loss_abs_wmean", values, bins, fits, results, "b")
    draw_metric_panel(ax_c, "Rs_Resilience_for_state_wmean", values, bins, fits, results, "c")
    draw_metric_panel(ax_d, "T2_for_state_wmean", values, bins, fits, results, "d")

    handles = [
        Line2D([0], [0], marker="o", color=ZONE_DARK["humid_mask"], markerfacecolor=ZONE_COLORS["humid_mask"], markeredgecolor="white", lw=1.25, markersize=4.3, label="Humid"),
        Line2D([0], [0], marker="s", color=ZONE_DARK["semi_arid_mask"], markerfacecolor=ZONE_COLORS["semi_arid_mask"], markeredgecolor="white", lw=1.25, markersize=4.3, label="Semi-arid"),
        Line2D([0], [0], color=NEUTRAL_MID, lw=1.05, ls="--", label="Linear/no threshold"),
        Line2D([0], [0], color=NEUTRAL_MID, lw=0.75, ls=":", label="Supported threshold"),
    ]
    ax_b.legend(handles=handles, loc="upper right", handlelength=1.15, borderaxespad=0.25)
    return fig, results


def main() -> None:
    fig, results = build_figure()
    save_figure(fig)
    plt.close(fig)

    supported = results[results["threshold_supported"]].copy()
    humid_n = int(supported[supported["group"] == "humid_mask"].shape[0])
    semi_n = int(supported[supported["group"] == "semi_arid_mask"].shape[0])
    print(f"Saved {OUT_BASE}.svg/.pdf/.png/.tiff")
    print(f"continuous supported humid={humid_n}/4")
    print(f"continuous supported semi-arid={semi_n}/4")
    print(f"Saved {SOURCE_VALUES}")
    print(f"Saved {SOURCE_BINS}")
    print(f"Saved {SOURCE_FITS}")
    print(f"Saved {SOURCE_RESULTS}")


if __name__ == "__main__":
    main()
