"""
Figure S22: Repeated Dose_Total threshold detection across A/B/C schemes.

Panel map:
  a-c. Scheme-specific Dose_Total versus LL_Ratio_w with weighted piecewise fit.
  d. Estimated Dose_Total threshold across schemes.
  e. Information-criterion support for piecewise model.
  f. Before/after-threshold slope change.
"""

from __future__ import annotations

from pathlib import Path
import warnings

import matplotlib as mpl

mpl.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter


warnings.filterwarnings("ignore", category=UserWarning)


ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "res" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

ABC_RESULT_CSV = ROOT / "res" / "threshold_detection" / "ABC_scheme_threshold_comparison.csv"

SCHEME_FILES = {
    "A_strict": ROOT
    / "res"
    / "selected_scheme_runs"
    / "A_lag18_rec0p0_stable3_ecom0p1_mindur6_event_level_global_quadrant_with_dose.csv",
    "B_main": ROOT
    / "res"
    / "selected_scheme_runs"
    / "B_lag18_rec0p0_stable3_ecom0p05_mindur6_event_level_global_quadrant_with_dose.csv",
    "C_mindur3": ROOT
    / "res"
    / "selected_scheme_runs"
    / "C_lag18_rec0p0_stable3_ecom0p1_mindur3_event_level_global_quadrant_with_dose.csv",
}

OUT_BASE = OUT_DIR / "FigureS22_ABC_scheme_DoseTotal_threshold_Nature"
SOURCE_EVENTS = OUT_DIR / "FigureS22_ABC_scheme_event_values.csv"
SOURCE_BINS = OUT_DIR / "FigureS22_ABC_scheme_binned_means.csv"
SOURCE_FITS = OUT_DIR / "FigureS22_ABC_scheme_fit_curves.csv"
SOURCE_RESULTS = OUT_DIR / "FigureS22_ABC_scheme_threshold_results.csv"
SOURCE_SUMMARY = OUT_DIR / "FigureS22_ABC_scheme_summary.csv"

MIN_PIXEL_COUNT = 5
N_BINS = 12
N_BOOT = 400
RANDOM_STATE = 2507
EPS = 1.0e-4

SCHEME_ORDER = ["A_strict", "B_main", "C_mindur3"]
SCHEME_LABELS = {
    "A_strict": "A strict",
    "B_main": "B main",
    "C_mindur3": "C min duration",
}
SCHEME_TITLES = {
    "A_strict": "A strict scheme",
    "B_main": "B main scheme",
    "C_mindur3": "C minimum-duration scheme",
}
SCHEME_COLORS = {
    "A_strict": "#7A6E9A",
    "B_main": "#B64B4B",
    "C_mindur3": "#2F806F",
}
SCHEME_DARK = {
    "A_strict": "#4E456A",
    "B_main": "#7F2F2F",
    "C_mindur3": "#1D5B4C",
}

NEUTRAL_DARK = "#282828"
NEUTRAL_MID = "#707070"
NEUTRAL_LIGHT = "#D8D8D8"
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
            "axes.labelsize": 6.2,
            "xtick.labelsize": 5.45,
            "ytick.labelsize": 5.45,
            "legend.fontsize": 5.35,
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


def p_formatter(value: float) -> str:
    if not np.isfinite(value):
        return "NA"
    if value < 0.001:
        return "p<0.001"
    return f"p={value:.3f}"


def safe_logit(values: np.ndarray, eps: float = EPS) -> np.ndarray:
    clipped = np.clip(np.asarray(values, dtype=float), eps, 1.0 - eps)
    return np.log(clipped / (1.0 - clipped))


def expit(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    return 1.0 / (1.0 + np.exp(-values))


def design_matrix(x: np.ndarray, threshold: float | None = None) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    if threshold is None:
        return np.column_stack([np.ones_like(x), x])
    return np.column_stack([np.ones_like(x), x, np.maximum(0.0, x - threshold)])


def require_columns(df: pd.DataFrame, cols: list[str], name: str) -> None:
    missing = [col for col in cols if col not in df.columns]
    if missing:
        raise ValueError(f"{name} missing required columns: {missing}")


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


def load_results() -> pd.DataFrame:
    results = pd.read_csv(ABC_RESULT_CSV).replace([np.inf, -np.inf], np.nan)
    required = [
        "scheme",
        "n",
        "threshold",
        "delta_aic_linear_minus_piecewise",
        "delta_bic_linear_minus_piecewise",
        "slope_before",
        "slope_after",
        "slope_change",
        "p_slope_change",
        "linear_slope",
        "linear_p_slope",
    ]
    require_columns(results, required, "ABC scheme threshold table")
    for col in required:
        if col != "scheme":
            results[col] = pd.to_numeric(results[col], errors="coerce")
    results = results[results["scheme"].isin(SCHEME_ORDER)].copy()
    results["scheme_label"] = results["scheme"].map(SCHEME_LABELS)
    results["scheme_title"] = results["scheme"].map(SCHEME_TITLES)
    results["scheme_color"] = results["scheme"].map(SCHEME_COLORS)
    results["scheme_dark"] = results["scheme"].map(SCHEME_DARK)
    results["display_order"] = results["scheme"].map({scheme: idx for idx, scheme in enumerate(SCHEME_ORDER)})
    return results.sort_values("display_order").reset_index(drop=True)


def load_scheme_events(results: pd.DataFrame) -> pd.DataFrame:
    frames = []
    for scheme in SCHEME_ORDER:
        path = SCHEME_FILES[scheme]
        event = pd.read_csv(path).replace([np.inf, -np.inf], np.nan)
        if "Dose_Total" not in event.columns:
            event["Dose_Total"] = np.log1p(pd.to_numeric(event["I_sum_abs"], errors="coerce"))
        required = [
            "Event_ID",
            "Pixel_Count",
            "Dose_Total",
            "LL_Ratio_w",
            "AreaWeight_Sum",
            "I_sum_abs",
            "Duration_Months",
            "Max_Area_km2",
        ]
        require_columns(event, required, f"{scheme} event table")
        for col in required:
            event[col] = pd.to_numeric(event[col], errors="coerce")
        event["LL_Ratio_w"] = event["LL_Ratio_w"].clip(0, 1)
        event = event[
            (event["Pixel_Count"] >= MIN_PIXEL_COUNT)
            & event["Dose_Total"].notna()
            & event["LL_Ratio_w"].notna()
            & event["AreaWeight_Sum"].notna()
            & (event["AreaWeight_Sum"] > 0)
        ].copy()
        threshold = float(results.loc[results["scheme"] == scheme, "threshold"].iloc[0])
        event["scheme"] = scheme
        event["scheme_label"] = SCHEME_LABELS[scheme]
        event["threshold"] = threshold
        event["threshold_group"] = np.where(event["Dose_Total"] <= threshold, "Below", "Above")
        frames.append(event)
    return pd.concat(frames, ignore_index=True)


def binned_weighted_means(event: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    rows = []
    for scheme, group in event.groupby("scheme", observed=True):
        work = group[["Dose_Total", "LL_Ratio_w", "AreaWeight_Sum"]].dropna().sort_values("Dose_Total").copy()
        work["Bin"] = pd.qcut(work["Dose_Total"], q=N_BINS, duplicates="drop")
        for bin_id, (_, sub) in enumerate(work.groupby("Bin", observed=True), start=1):
            y_lo, y_hi = bootstrap_weighted_mean(
                sub["LL_Ratio_w"].to_numpy(dtype=float),
                sub["AreaWeight_Sum"].to_numpy(dtype=float),
                rng,
            )
            rows.append(
                {
                    "scheme": scheme,
                    "scheme_label": SCHEME_LABELS[scheme],
                    "bin_id": bin_id,
                    "Dose_Total": weighted_mean(sub["Dose_Total"], sub["AreaWeight_Sum"]),
                    "LL_Ratio_w": weighted_mean(sub["LL_Ratio_w"], sub["AreaWeight_Sum"]),
                    "LL_Ratio_w_ci_low": y_lo,
                    "LL_Ratio_w_ci_high": y_hi,
                    "n_events": int(len(sub)),
                    "weight_sum": float(sub["AreaWeight_Sum"].sum()),
                    "dose_min": float(sub["Dose_Total"].min()),
                    "dose_max": float(sub["Dose_Total"].max()),
                }
            )
    return pd.DataFrame(rows)


def fit_curves(event: pd.DataFrame, results: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for scheme, group in event.groupby("scheme", observed=True):
        result_row = results[results["scheme"] == scheme].iloc[0]
        threshold = float(result_row["threshold"])
        x = group["Dose_Total"].to_numpy(dtype=float)
        y = safe_logit(group["LL_Ratio_w"].to_numpy(dtype=float))
        weights = group["AreaWeight_Sum"].to_numpy(dtype=float)
        weights = np.where(np.isfinite(weights) & (weights > 0), weights, 1.0)
        linear = sm.WLS(y, design_matrix(x), weights=weights).fit()
        piecewise = sm.WLS(y, design_matrix(x, threshold), weights=weights).fit()
        x_grid = np.linspace(float(np.nanmin(x)), float(np.nanmax(x)), 360)
        for model_name, model, matrix in [
            ("linear", linear, design_matrix(x_grid)),
            ("piecewise", piecewise, design_matrix(x_grid, threshold)),
        ]:
            pred = np.clip(expit(matrix @ model.params), 0.0, 1.0)
            rows.append(
                pd.DataFrame(
                    {
                        "scheme": scheme,
                        "scheme_label": SCHEME_LABELS[scheme],
                        "model": model_name,
                        "Dose_Total": x_grid,
                        "LL_Ratio_w_fit": pred,
                        "threshold": threshold if model_name == "piecewise" else np.nan,
                        "beta_0": float(model.params[0]),
                        "beta_1": float(model.params[1]),
                        "beta_2": float(model.params[2]) if len(model.params) > 2 else np.nan,
                    }
                )
            )
    return pd.concat(rows, ignore_index=True)


def source_summary(results: pd.DataFrame, event: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "n_schemes": int(len(results)),
                "threshold_min": float(results["threshold"].min()),
                "threshold_max": float(results["threshold"].max()),
                "threshold_range": float(results["threshold"].max() - results["threshold"].min()),
                "n_delta_aic_ge_2": int((results["delta_aic_linear_minus_piecewise"] >= 2).sum()),
                "n_delta_bic_gt_0": int((results["delta_bic_linear_minus_piecewise"] > 0).sum()),
                "n_slope_change_p_lt_0p05": int((results["p_slope_change"] < 0.05).sum()),
                "total_source_events": int(len(event)),
            }
        ]
    )


def style_axis(ax: plt.Axes, grid_axis: str = "both") -> None:
    ax.set_facecolor(PANEL_BG)
    if grid_axis in ("both", "y"):
        ax.grid(axis="y", color="white", linewidth=0.85)
    if grid_axis in ("both", "x"):
        ax.grid(axis="x", color="white", linewidth=0.50, alpha=0.9)
    ax.tick_params(length=2.5, width=0.45, color="#444444")


def scatter_sizes(weights: pd.Series) -> np.ndarray:
    values = np.sqrt(np.clip(weights.to_numpy(dtype=float), 0, None))
    if not np.isfinite(values).any() or np.nanmax(values) <= 0:
        return np.full(len(weights), 8.0)
    scaled = 4.5 + 16.0 * values / np.nanpercentile(values, 95)
    return np.clip(scaled, 4.5, 22.0)


def draw_scheme_fit_panel(
    ax: plt.Axes,
    scheme: str,
    event: pd.DataFrame,
    bins: pd.DataFrame,
    curves: pd.DataFrame,
    results: pd.DataFrame,
    label: str,
) -> None:
    color = SCHEME_COLORS[scheme]
    dark = SCHEME_DARK[scheme]
    data = event[event["scheme"] == scheme]
    bin_df = bins[bins["scheme"] == scheme]
    curve_df = curves[curves["scheme"] == scheme]
    result = results[results["scheme"] == scheme].iloc[0]
    threshold = float(result["threshold"])

    ax.scatter(
        data["Dose_Total"],
        data["LL_Ratio_w"],
        s=scatter_sizes(data["AreaWeight_Sum"]),
        color="#8F8F8F",
        alpha=0.17,
        linewidths=0,
        rasterized=True,
        zorder=1,
    )
    linear = curve_df[curve_df["model"] == "linear"]
    piece = curve_df[curve_df["model"] == "piecewise"]
    ax.plot(linear["Dose_Total"], linear["LL_Ratio_w_fit"], color=NEUTRAL_MID, lw=1.0, ls="--", zorder=2)
    ax.plot(piece["Dose_Total"], piece["LL_Ratio_w_fit"], color=dark, lw=1.55, zorder=4)
    ax.axvline(threshold, color=dark, lw=0.85, ls="--", zorder=3)
    ax.errorbar(
        bin_df["Dose_Total"],
        bin_df["LL_Ratio_w"],
        yerr=[
            np.maximum(0.0, bin_df["LL_Ratio_w"] - bin_df["LL_Ratio_w_ci_low"]),
            np.maximum(0.0, bin_df["LL_Ratio_w_ci_high"] - bin_df["LL_Ratio_w"]),
        ],
        fmt="o",
        ms=3.1,
        mfc="white",
        mec=dark,
        mew=0.75,
        ecolor=dark,
        elinewidth=0.55,
        capsize=1.5,
        zorder=5,
    )
    ax.text(
        0.045,
        0.93,
        f"n={int(result['n'])}\nT={threshold:.2f}\nDelta AIC={result['delta_aic_linear_minus_piecewise']:.1f}",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=5.25,
        color=NEUTRAL_DARK,
        linespacing=1.10,
    )
    ax.set_xlim(4.15, 14.25)
    ax.set_ylim(-0.04, 1.04)
    ax.yaxis.set_major_formatter(FuncFormatter(percent_formatter))
    ax.set_xlabel(r"MYD total dose, $\log(1+\Sigma |SPEI_{12}|)$")
    if scheme == "A_strict":
        ax.set_ylabel("LL ratio")
    else:
        ax.set_ylabel("")
        ax.set_yticklabels([])
    panel_title(ax, label, SCHEME_TITLES[scheme])


def draw_panel_d(ax: plt.Axes, results: pd.DataFrame) -> None:
    plot_df = results.sort_values("display_order", ascending=False).reset_index(drop=True)
    y = np.arange(len(plot_df))
    for yi, row in zip(y, plot_df.itertuples(index=False)):
        color = SCHEME_COLORS[row.scheme]
        ax.scatter(row.threshold, yi, s=58, color=color, edgecolor="white", linewidth=0.65, zorder=4)
        ax.text(row.threshold + 0.045, yi, f"{row.threshold:.2f}", ha="left", va="center", fontsize=5.25, color=NEUTRAL_DARK)
    ax.axvline(float(results.loc[results["scheme"] == "B_main", "threshold"].iloc[0]), color=SCHEME_DARK["B_main"], lw=0.75, ls="--", zorder=2)
    ax.set_yticks(y)
    ax.set_yticklabels(plot_df["scheme_label"])
    ax.set_xlim(7.55, 9.20)
    ax.set_xlabel("Estimated Dose_Total threshold")
    ax.tick_params(axis="y", length=0)
    panel_title(ax, "d", "Threshold repeatability")


def draw_panel_e(ax: plt.Axes, results: pd.DataFrame) -> None:
    plot_df = results.sort_values("display_order", ascending=False).reset_index(drop=True)
    y = np.arange(len(plot_df))
    colors = [SCHEME_COLORS[scheme] for scheme in plot_df["scheme"]]
    ax.barh(
        y,
        plot_df["delta_aic_linear_minus_piecewise"],
        height=0.56,
        color=colors,
        edgecolor="white",
        linewidth=0.55,
        alpha=0.88,
        zorder=3,
        label="Delta AIC",
    )
    ax.scatter(plot_df["delta_bic_linear_minus_piecewise"], y, color=NEUTRAL_DARK, s=17, zorder=5, label="Delta BIC")
    ax.axvline(0, color=NEUTRAL_DARK, lw=0.55, zorder=1)
    ax.axvline(2, color=NEUTRAL_MID, lw=0.7, ls="--", zorder=1)
    ax.axvline(10, color=NEUTRAL_MID, lw=0.7, ls=":", zorder=1)
    ax.text(2, len(plot_df) - 0.28, "2", ha="center", va="bottom", fontsize=5.0, color=NEUTRAL_MID)
    ax.text(10, len(plot_df) - 0.28, "10", ha="center", va="bottom", fontsize=5.0, color=NEUTRAL_MID)
    for yi, row in zip(y, plot_df.itertuples(index=False)):
        ax.text(row.delta_aic_linear_minus_piecewise + 0.18, yi, f"{row.delta_aic_linear_minus_piecewise:.1f}", ha="left", va="center", fontsize=5.0, color=NEUTRAL_DARK)
    ax.set_yticks(y)
    ax.set_yticklabels([])
    ax.set_xlim(-0.6, 11.0)
    ax.set_xlabel("Delta AIC (bar); Delta BIC (dot)")
    ax.tick_params(axis="y", length=0)
    panel_title(ax, "e", "Piecewise-model support")


def draw_panel_f(ax: plt.Axes, results: pd.DataFrame) -> None:
    plot_df = results.sort_values("display_order", ascending=False).reset_index(drop=True)
    y = np.arange(len(plot_df))
    for yi, row in zip(y, plot_df.itertuples(index=False)):
        color = SCHEME_COLORS[row.scheme]
        ax.plot([row.slope_before, row.slope_after], [yi, yi], color=color, lw=1.35, alpha=0.85, zorder=3)
        ax.scatter(row.slope_before, yi, s=32, marker="o", facecolor="white", edgecolor=color, linewidth=0.8, zorder=4)
        ax.scatter(row.slope_after, yi, s=36, marker="s", facecolor=color, edgecolor="white", linewidth=0.55, zorder=5)
        ax.text(row.slope_after + 0.055, yi, p_formatter(row.p_slope_change), ha="left", va="top", fontsize=5.0, color=NEUTRAL_DARK)
    ax.axvline(0, color=NEUTRAL_DARK, lw=0.55, zorder=1)
    ax.set_yticks(y)
    ax.set_yticklabels([])
    ax.set_xlim(-0.07, 1.10)
    ax.set_xlabel("Slope (open=before T; filled=after T)")
    ax.tick_params(axis="y", length=0)
    panel_title(ax, "f", "Saturating slope after threshold")


def export_source_data(
    event: pd.DataFrame,
    bins: pd.DataFrame,
    curves: pd.DataFrame,
    results: pd.DataFrame,
    summary: pd.DataFrame,
) -> None:
    keep_cols = [
        "scheme",
        "scheme_label",
        "Event_ID",
        "Pixel_Count",
        "Dose_Total",
        "LL_Ratio_w",
        "AreaWeight_Sum",
        "I_sum_abs",
        "Duration_Months",
        "Max_Area_km2",
        "threshold",
        "threshold_group",
    ]
    event[keep_cols].to_csv(SOURCE_EVENTS, index=False)
    bins.to_csv(SOURCE_BINS, index=False)
    curves.to_csv(SOURCE_FITS, index=False)
    results.to_csv(SOURCE_RESULTS, index=False)
    summary.to_csv(SOURCE_SUMMARY, index=False)


def build_figure() -> tuple[plt.Figure, pd.DataFrame]:
    configure_style()
    results = load_results()
    event = load_scheme_events(results)
    rng = np.random.default_rng(RANDOM_STATE)
    bins = binned_weighted_means(event, rng)
    curves = fit_curves(event, results)
    summary = source_summary(results, event)

    fig = plt.figure(figsize=(mm_to_in(183), mm_to_in(150)), dpi=600)
    gs = fig.add_gridspec(
        nrows=2,
        ncols=3,
        left=0.070,
        right=0.985,
        top=0.885,
        bottom=0.087,
        hspace=0.47,
        wspace=0.18,
        height_ratios=[1.08, 0.92],
    )
    fit_axes = [fig.add_subplot(gs[0, i]) for i in range(3)]
    summary_axes = [fig.add_subplot(gs[1, i]) for i in range(3)]
    for ax in [*fit_axes, *summary_axes]:
        style_axis(ax)

    for ax, scheme, label in zip(fit_axes, SCHEME_ORDER, ["a", "b", "c"]):
        draw_scheme_fit_panel(ax, scheme, event, bins, curves, results, label)
    draw_panel_d(summary_axes[0], results)
    draw_panel_e(summary_axes[1], results)
    draw_panel_f(summary_axes[2], results)

    legend_handles = [
        Line2D([0], [0], color=NEUTRAL_MID, lw=1.0, ls="--", label="Linear fit"),
        Line2D([0], [0], color=NEUTRAL_DARK, lw=1.45, label="Piecewise fit"),
        Line2D([0], [0], marker="o", color=NEUTRAL_DARK, markerfacecolor="white", markersize=4.2, lw=0, label="Binned mean +/- 95% CI"),
    ]
    fig.legend(
        handles=legend_handles,
        loc="upper center",
        bbox_to_anchor=(0.535, 0.982),
        ncol=3,
        handlelength=1.35,
        columnspacing=1.05,
        handletextpad=0.35,
        fontsize=5.5,
        frameon=False,
    )
    export_source_data(event, bins, curves, results, summary)
    return fig, summary


def save_figure(fig: plt.Figure) -> None:
    fig.savefig(f"{OUT_BASE}.svg", bbox_inches="tight")
    fig.savefig(f"{OUT_BASE}.pdf", bbox_inches="tight")
    fig.savefig(f"{OUT_BASE}.png", dpi=600, bbox_inches="tight")
    fig.savefig(f"{OUT_BASE}.tiff", dpi=600, bbox_inches="tight")


def main() -> None:
    fig, summary = build_figure()
    save_figure(fig)
    plt.close(fig)

    row = summary.iloc[0]
    print(f"Saved {OUT_BASE}.svg/.pdf/.png/.tiff")
    print(f"schemes={int(row['n_schemes'])}; threshold_range={row['threshold_range']:.3f}")
    print(f"Delta AIC>=2: {int(row['n_delta_aic_ge_2'])}/{int(row['n_schemes'])}")
    print(f"slope-change p<0.05: {int(row['n_slope_change_p_lt_0p05'])}/{int(row['n_schemes'])}")


if __name__ == "__main__":
    main()
