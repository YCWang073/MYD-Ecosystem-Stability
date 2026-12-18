"""
Figure 7: Long-term moisture background modulates the dose-stability
relationship of effective MYD events.

Panel map:
  a. Humid-zone Dose_Total versus LL_Ratio_w
  b. Semi-arid-zone Dose_Total versus LL_Ratio_w
  c. Humid-zone Dose_Total versus LH_Ratio_w
  d. Semi-arid-zone Dose_Total versus HH_Ratio_w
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


warnings.filterwarnings("ignore", category=UserWarning)


ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "res" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

EVENT_ZONE_CSV = ROOT / "res" / "threshold_detection_diagnostics" / "B_event_zone_level_with_dose.csv"
PANEL_RESULTS_CSV = ROOT / "res" / "threshold_detection_diagnostics" / "check4_zone_comparison_2x2_results.csv"

OUT_BASE = OUT_DIR / "Figure7_moisture_background_dose_response_Nature"
SOURCE_EVENTS = OUT_DIR / "Figure7_event_zone_panel_data.csv"
SOURCE_BINS = OUT_DIR / "Figure7_panel_binned_means.csv"
SOURCE_FITS = OUT_DIR / "Figure7_panel_fits.csv"
SOURCE_RESULTS = OUT_DIR / "Figure7_panel_model_results.csv"

EPS = 1.0e-4
N_BINS = 12
N_BOOT = 600
RANDOM_STATE = 715

HUMID_COLOR = "#3F7E98"
HUMID_DARK = "#174F66"
SEMI_COLOR = "#B7763A"
SEMI_DARK = "#7C4A21"
NEUTRAL_DARK = "#272727"
NEUTRAL_MID = "#767676"
NEUTRAL_LIGHT = "#D9D9D9"
PANEL_BG = "#FAFAFA"

PANEL_CONFIG = [
    {
        "panel": "A_humid_LL",
        "label": "a",
        "title": "Humid-zone LL response",
        "zone": "humid_mask",
        "metric": "LL_Ratio_w",
        "metric_label": "LL ratio",
        "model": "piecewise",
        "color": HUMID_COLOR,
        "dark": HUMID_DARK,
    },
    {
        "panel": "B_semiarid_LL",
        "label": "b",
        "title": "Semi-arid LL response",
        "zone": "semi_arid_mask",
        "metric": "LL_Ratio_w",
        "metric_label": "LL ratio",
        "model": "linear",
        "color": SEMI_COLOR,
        "dark": SEMI_DARK,
    },
    {
        "panel": "C_humid_LH",
        "label": "c",
        "title": "Humid-zone LH response",
        "zone": "humid_mask",
        "metric": "LH_Ratio_w",
        "metric_label": "LH ratio",
        "model": "piecewise",
        "color": HUMID_COLOR,
        "dark": HUMID_DARK,
    },
    {
        "panel": "D_semiarid_HH",
        "label": "d",
        "title": "Semi-arid HH response",
        "zone": "semi_arid_mask",
        "metric": "HH_Ratio_w",
        "metric_label": "HH ratio",
        "model": "piecewise",
        "color": SEMI_COLOR,
        "dark": SEMI_DARK,
    },
]

ZONE_LABELS = {
    "humid_mask": "Humid",
    "semi_arid_mask": "Semi-arid",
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


def safe_logit(values: np.ndarray, eps: float = EPS) -> np.ndarray:
    clipped = np.clip(np.asarray(values, dtype=float), eps, 1.0 - eps)
    return np.log(clipped / (1.0 - clipped))


def expit(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    return 1.0 / (1.0 + np.exp(-values))


def weighted_lstsq(x_design: np.ndarray, y: np.ndarray, weights: np.ndarray) -> np.ndarray:
    weights = np.asarray(weights, dtype=float)
    weights = np.where(np.isfinite(weights) & (weights > 0), weights, 1.0)
    w_sqrt = np.sqrt(weights)
    beta, *_ = np.linalg.lstsq(x_design * w_sqrt[:, None], y * w_sqrt, rcond=None)
    return beta


def linear_fit(
    x: np.ndarray,
    y_raw: np.ndarray,
    weights: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    y = safe_logit(y_raw)
    x_design = np.column_stack([np.ones_like(x), x])
    beta = weighted_lstsq(x_design, y, weights)
    x_grid = np.linspace(float(np.nanmin(x)), float(np.nanmax(x)), 360)
    y_grid = expit(np.column_stack([np.ones_like(x_grid), x_grid]) @ beta)
    return beta, x_grid, y_grid


def piecewise_fit_fixed_threshold(
    x: np.ndarray,
    y_raw: np.ndarray,
    weights: np.ndarray,
    threshold: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    y = safe_logit(y_raw)
    x_design = np.column_stack([np.ones_like(x), x, np.maximum(0.0, x - threshold)])
    beta = weighted_lstsq(x_design, y, weights)
    x_grid = np.linspace(float(np.nanmin(x)), float(np.nanmax(x)), 360)
    grid_design = np.column_stack([np.ones_like(x_grid), x_grid, np.maximum(0.0, x_grid - threshold)])
    y_grid = expit(grid_design @ beta)
    return beta, x_grid, y_grid


def weighted_mean(values: pd.Series, weights: pd.Series) -> float:
    v = values.to_numpy(dtype=float)
    w = weights.to_numpy(dtype=float)
    valid = np.isfinite(v) & np.isfinite(w) & (w > 0)
    if valid.sum() == 0:
        return np.nan
    return float(np.average(v[valid], weights=w[valid]))


def bootstrap_weighted_mean(values: np.ndarray, weights: np.ndarray, rng: np.random.Generator) -> tuple[float, float]:
    values = np.asarray(values, dtype=float)
    weights = np.asarray(weights, dtype=float)
    valid = np.isfinite(values) & np.isfinite(weights) & (weights > 0)
    values = values[valid]
    weights = weights[valid]
    if len(values) < 3:
        mean = float(np.average(values, weights=weights)) if len(values) else np.nan
        return mean, mean

    boot = np.empty(N_BOOT, dtype=float)
    for i in range(N_BOOT):
        idx = rng.integers(0, len(values), len(values))
        boot[i] = np.average(values[idx], weights=weights[idx])
    return float(np.nanpercentile(boot, 2.5)), float(np.nanpercentile(boot, 97.5))


def binned_weighted_means(
    df: pd.DataFrame,
    metric: str,
    rng: np.random.Generator,
    n_bins: int = N_BINS,
) -> pd.DataFrame:
    work = df[["Dose_Total", metric, "AreaWeight_Sum"]].replace([np.inf, -np.inf], np.nan).dropna().copy()
    work = work.sort_values("Dose_Total")
    work["Bin"] = pd.qcut(work["Dose_Total"], q=n_bins, duplicates="drop")

    rows = []
    for bin_id, (_, group) in enumerate(work.groupby("Bin", observed=True), start=1):
        x = weighted_mean(group["Dose_Total"], group["AreaWeight_Sum"])
        y = weighted_mean(group[metric], group["AreaWeight_Sum"])
        y_lo, y_hi = bootstrap_weighted_mean(
            group[metric].to_numpy(dtype=float),
            group["AreaWeight_Sum"].to_numpy(dtype=float),
            rng,
        )
        rows.append(
            {
                "bin_id": bin_id,
                "Dose_Total": x,
                "response": y,
                "response_ci_low": y_lo,
                "response_ci_high": y_hi,
                "n_event_zone": int(len(group)),
                "weight_sum": float(group["AreaWeight_Sum"].sum()),
                "dose_min": float(group["Dose_Total"].min()),
                "dose_max": float(group["Dose_Total"].max()),
            }
        )
    return pd.DataFrame(rows)


def load_inputs() -> tuple[pd.DataFrame, pd.DataFrame]:
    event = pd.read_csv(EVENT_ZONE_CSV).replace([np.inf, -np.inf], np.nan)
    results = pd.read_csv(PANEL_RESULTS_CSV)

    required = ["Event_ID", "AI_Zone", "Dose_Total", "AreaWeight_Sum", "Pixel_Count"]
    metrics = sorted({cfg["metric"] for cfg in PANEL_CONFIG})
    missing = [col for col in required + metrics if col not in event.columns]
    if missing:
        raise ValueError(f"Event-zone table is missing required columns: {missing}")

    for col in ["Event_ID", "Dose_Total", "AreaWeight_Sum", "Pixel_Count", *metrics]:
        event[col] = pd.to_numeric(event[col], errors="coerce")
    for metric in metrics:
        event[metric] = event[metric].clip(0, 1)
    event = event[
        event["AI_Zone"].isin([cfg["zone"] for cfg in PANEL_CONFIG])
        & event["Dose_Total"].notna()
        & event["AreaWeight_Sum"].notna()
    ].copy()

    return event, results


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
        0.048,
        y,
        title,
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=7.0,
        fontweight="bold",
        color="black",
    )


def panel_result(results: pd.DataFrame, panel: str) -> pd.Series:
    match = results.loc[results["panel"] == panel]
    if match.empty:
        raise ValueError(f"Missing model result for {panel}")
    return match.iloc[0]


def scatter_sizes(weights: pd.Series) -> np.ndarray:
    values = np.sqrt(np.clip(weights.to_numpy(dtype=float), 0, None))
    if not np.isfinite(values).any() or np.nanmax(values) <= 0:
        return np.full(len(weights), 10.0)
    scaled = 5.5 + 18.0 * values / np.nanpercentile(values, 95)
    return np.clip(scaled, 5.5, 24.0)


def draw_panel(
    ax,
    data: pd.DataFrame,
    result: pd.Series,
    cfg: dict,
    rng: np.random.Generator,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    zone_data = data.loc[data["AI_Zone"] == cfg["zone"]].copy()
    metric = cfg["metric"]
    plot_data = zone_data[["Event_ID", "AI_Zone", "Dose_Total", "AreaWeight_Sum", "Pixel_Count", metric]].dropna().copy()

    x = plot_data["Dose_Total"].to_numpy(dtype=float)
    y = plot_data[metric].to_numpy(dtype=float)
    weights = plot_data["AreaWeight_Sum"].to_numpy(dtype=float)
    color = cfg["color"]
    dark = cfg["dark"]
    threshold = float(result["threshold"])

    ax.set_facecolor(PANEL_BG)
    ax.scatter(
        x,
        y,
        s=scatter_sizes(plot_data["AreaWeight_Sum"]),
        color=color,
        alpha=0.18,
        linewidths=0,
        rasterized=True,
        zorder=1,
    )

    if cfg["model"] == "piecewise":
        beta, x_grid, y_fit = piecewise_fit_fixed_threshold(x, y, weights, threshold)
        ax.axvline(threshold, color=dark, lw=0.9, ls="--", zorder=2)
        fit_label = "Piecewise logit fit"
    else:
        beta, x_grid, y_fit = linear_fit(x, y, weights)
        fit_label = "Linear logit fit"

    ax.plot(x_grid, y_fit, color=dark, lw=1.55, zorder=4, label=fit_label)

    bins = binned_weighted_means(plot_data, metric, rng)
    ax.errorbar(
        bins["Dose_Total"],
        bins["response"],
        yerr=[
            np.maximum(0, bins["response"] - bins["response_ci_low"]),
            np.maximum(0, bins["response_ci_high"] - bins["response"]),
        ],
        fmt="o",
        ms=3.1,
        mfc="white",
        mec=dark,
        mew=0.7,
        ecolor=dark,
        elinewidth=0.55,
        capsize=1.7,
        alpha=0.96,
        zorder=5,
        label="Binned mean",
    )

    ax.set_xlim(2.45, 14.25)
    ax.set_ylim(-0.035, 1.035)
    ax.yaxis.set_major_formatter(FuncFormatter(percent_formatter))
    ax.grid(color="0.88", lw=0.35)
    ax.set_xlabel("Total MYD dose, D")
    ax.set_ylabel(cfg["metric_label"])
    panel_title(ax, cfg["label"], cfg["title"])

    if cfg["model"] == "piecewise":
        stat_text = (
            f"n={int(result['n'])}\n"
            f"Breakpoint={threshold:.2f}\n"
            f"Delta AIC={result['delta_aic_linear_minus_piecewise']:.1f}\n"
            f"Delta BIC={result['delta_bic_linear_minus_piecewise']:.1f}"
        )
    else:
        stat_text = (
            f"n={int(result['n'])}\n"
            "linear logit model\n"
            f"Delta AIC={result['delta_aic_linear_minus_piecewise']:.1f}\n"
            f"Delta BIC={result['delta_bic_linear_minus_piecewise']:.1f}"
        )
    ax.text(
        0.045,
        0.955,
        stat_text,
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=5.5,
        color=NEUTRAL_DARK,
    )

    bins = bins.copy()
    bins["panel"] = cfg["panel"]
    bins["AI_Zone"] = cfg["zone"]
    bins["metric"] = metric

    fit = pd.DataFrame(
        {
            "panel": cfg["panel"],
            "AI_Zone": cfg["zone"],
            "metric": metric,
            "model": cfg["model"],
            "Dose_Total": x_grid,
            "fit_response": y_fit,
            "threshold": threshold if cfg["model"] == "piecewise" else np.nan,
            "fit_scale": "logit",
            "display_scale": "inverse_logit_back_transformed_proportion",
        }
    )
    for i, value in enumerate(beta):
        fit[f"beta_{i}"] = value

    return bins, fit


def add_shared_legend(fig: plt.Figure) -> None:
    handles = [
        Patch(facecolor=HUMID_COLOR, edgecolor="none", alpha=0.35, label="Humid samples"),
        Patch(facecolor=SEMI_COLOR, edgecolor="none", alpha=0.35, label="Semi-arid samples"),
        Line2D([0], [0], color=NEUTRAL_DARK, lw=1.45, label="Logit fit, back-transformed"),
        Line2D([0], [0], color=NEUTRAL_DARK, lw=0.9, ls="--", label="Supported breakpoint"),
        Line2D([0], [0], marker="o", color=NEUTRAL_DARK, markerfacecolor="white", markersize=4.0, lw=0, label="Binned mean +/- bootstrap 95% interval"),
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.515, 0.985),
        ncol=5,
        handlelength=1.25,
        columnspacing=0.95,
        handletextpad=0.35,
        fontsize=5.6,
        frameon=False,
    )


def export_source_data(
    panel_data: pd.DataFrame,
    bins: pd.DataFrame,
    fits: pd.DataFrame,
    results: pd.DataFrame,
) -> None:
    panel_data.to_csv(SOURCE_EVENTS, index=False)
    bins.to_csv(SOURCE_BINS, index=False)
    fits.to_csv(SOURCE_FITS, index=False)
    results.to_csv(SOURCE_RESULTS, index=False)


def build_figure() -> plt.Figure:
    configure_style()
    event, results = load_inputs()
    rng = np.random.default_rng(RANDOM_STATE)

    fig = plt.figure(figsize=(mm_to_in(183), mm_to_in(148)), dpi=600)
    grid = fig.add_gridspec(
        nrows=2,
        ncols=2,
        left=0.075,
        right=0.985,
        top=0.895,
        bottom=0.090,
        hspace=0.325,
        wspace=0.235,
    )
    axes = [
        fig.add_subplot(grid[0, 0]),
        fig.add_subplot(grid[0, 1]),
        fig.add_subplot(grid[1, 0]),
        fig.add_subplot(grid[1, 1]),
    ]

    all_bins = []
    all_fits = []
    source_panels = []
    source_results = []
    for ax, cfg in zip(axes, PANEL_CONFIG):
        result = panel_result(results, cfg["panel"])
        bins, fit = draw_panel(ax, event, result, cfg, rng)
        all_bins.append(bins)
        all_fits.append(fit)
        panel_subset = event.loc[event["AI_Zone"] == cfg["zone"], ["Event_ID", "AI_Zone", "Dose_Total", "AreaWeight_Sum", "Pixel_Count", cfg["metric"]]].copy()
        panel_subset["panel"] = cfg["panel"]
        panel_subset["metric"] = cfg["metric"]
        panel_subset = panel_subset.rename(columns={cfg["metric"]: "response"})
        source_panels.append(panel_subset)
        result_out = result.to_frame().T.copy()
        result_out["panel_title"] = cfg["title"]
        result_out["display_model"] = cfg["model"]
        source_results.append(result_out)

    add_shared_legend(fig)
    export_source_data(
        pd.concat(source_panels, ignore_index=True),
        pd.concat(all_bins, ignore_index=True),
        pd.concat(all_fits, ignore_index=True),
        pd.concat(source_results, ignore_index=True),
    )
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
    print(f"Saved {SOURCE_BINS}")
    print(f"Saved {SOURCE_FITS}")
    print(f"Saved {SOURCE_RESULTS}")


if __name__ == "__main__":
    main()
