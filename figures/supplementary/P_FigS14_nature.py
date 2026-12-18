"""
Figure S14: Correlation structure among candidate MYD dose indices.

Panel map:
  a. Spearman rank-correlation matrix for candidate event-level dose metrics.
"""

from __future__ import annotations

from pathlib import Path
import warnings

import matplotlib as mpl

mpl.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap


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

OUT_BASE = OUT_DIR / "FigureS14_candidate_dose_metric_correlation_Nature"
SOURCE_VALUES = OUT_DIR / "FigureS14_candidate_dose_metric_values.csv"
SOURCE_CORR = OUT_DIR / "FigureS14_candidate_dose_metric_spearman_matrix.csv"
SOURCE_CORR_LONG = OUT_DIR / "FigureS14_candidate_dose_metric_spearman_long.csv"
SOURCE_SUMMARY = OUT_DIR / "FigureS14_candidate_dose_metric_summary.csv"
SOURCE_PCA = OUT_DIR / "FigureS14_candidate_dose_metric_pc1_loadings.csv"

MIN_PIXEL_COUNT = 5

METRIC_ORDER = [
    "Dose_Total",
    "Dose_VolumeIntensity",
    "Dose_AreaTimeIntensity",
    "log_Volume",
    "log_Max_Area",
    "Severity_Rank_Burden",
    "Severity_Rank_Full",
    "Severity_PC1_ChenLike",
    "Severity_Rank_ITA",
    "Dose_ID",
    "Duration_Months",
    "I_max_abs",
    "I_mean_abs",
]

METRIC_LABELS = {
    "Dose_Total": "Total\ndose",
    "Dose_VolumeIntensity": "Volume-\nintensity",
    "Dose_AreaTimeIntensity": "Area-time\nintensity",
    "log_Volume": "Log\nvolume",
    "log_Max_Area": "Log max\narea",
    "Severity_Rank_Burden": "Rank\nburden",
    "Severity_Rank_Full": "Rank\nfull",
    "Severity_PC1_ChenLike": "PC1\nseverity",
    "Severity_Rank_ITA": "Rank\nITA",
    "Dose_ID": "Intensity-\nduration",
    "Duration_Months": "Duration",
    "I_max_abs": "Max\ndeficit",
    "I_mean_abs": "Mean\ndeficit",
}

METRIC_FORMULAS = {
    "Dose_Total": "log1p(I_sum_abs)",
    "Dose_VolumeIntensity": "log1p(I_mean_abs * Volume_Voxels)",
    "Dose_AreaTimeIntensity": "log1p(I_mean_abs * Duration_Months * Max_Area_km2)",
    "log_Volume": "log1p(Volume_Voxels)",
    "log_Max_Area": "log1p(Max_Area_km2)",
    "Severity_Rank_Burden": "mean(rank_I_sum_abs, rank_Duration, rank_Area)",
    "Severity_Rank_Full": "mean(rank_Imean, rank_Imax, rank_Duration, rank_Area, rank_Volume)",
    "Severity_PC1_ChenLike": "PC1 of I_mean, I_mean^2, I_max, log_Area, log_Area^2, log_Time, log_Time^2",
    "Severity_Rank_ITA": "mean(rank_Imean, rank_Duration, rank_Area)",
    "Dose_ID": "I_mean_abs * Duration_Months",
    "Duration_Months": "Event duration",
    "I_max_abs": "Maximum absolute SPEI deficit",
    "I_mean_abs": "Mean absolute SPEI deficit",
}

CORR_CMAP = LinearSegmentedColormap.from_list(
    "dose_corr",
    ["#F7F7F4", "#E1E6D4", "#B9D2C6", "#76A6A8", "#477D99", "#244D70"],
)
CORR_CMAP.set_bad(color="white")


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
            "xtick.labelsize": 5.2,
            "ytick.labelsize": 5.2,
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
        0.045,
        y,
        title,
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=7.0,
        fontweight="bold",
        color="black",
    )


def add_rank_based_severity(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["rank_Imean"] = df["I_mean_abs"].rank(pct=True)
    df["rank_Imax"] = df["I_max_abs"].rank(pct=True)
    df["rank_Duration"] = df["Duration_Months"].rank(pct=True)
    df["rank_Area"] = df["Max_Area_km2"].rank(pct=True)
    df["rank_Volume"] = df["Volume_Voxels"].rank(pct=True)
    df["rank_Isum"] = df["I_sum_abs"].rank(pct=True)

    df["Severity_Rank_ITA"] = (df["rank_Imean"] + df["rank_Duration"] + df["rank_Area"]) / 3.0
    df["Severity_Rank_Full"] = (
        df["rank_Imean"]
        + df["rank_Imax"]
        + df["rank_Duration"]
        + df["rank_Area"]
        + df["rank_Volume"]
    ) / 5.0
    df["Severity_Rank_Burden"] = (df["rank_Isum"] + df["rank_Duration"] + df["rank_Area"]) / 3.0
    return df


def add_pc1_chenlike_severity(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, float]:
    df = df.copy()
    log_area = np.log1p(df["Max_Area_km2"])
    log_time = np.log1p(df["Duration_Months"])
    features = pd.DataFrame(
        {
            "I_mean": df["I_mean_abs"],
            "I_mean2": df["I_mean_abs"] ** 2,
            "I_max": df["I_max_abs"],
            "Area": log_area,
            "Area2": log_area**2,
            "Time": log_time,
            "Time2": log_time**2,
        },
        index=df.index,
    )

    valid = features.replace([np.inf, -np.inf], np.nan).dropna().index
    x = features.loc[valid].to_numpy(dtype=float)
    x = (x - x.mean(axis=0)) / x.std(axis=0, ddof=0)
    _u, s, vt = np.linalg.svd(x, full_matrices=False)
    pc1 = x @ vt[0]

    df["Severity_PC1_ChenLike"] = np.nan
    df.loc[valid, "Severity_PC1_ChenLike"] = pc1
    direction_corr = np.corrcoef(
        df.loc[valid, "Severity_PC1_ChenLike"].to_numpy(dtype=float),
        df.loc[valid, "Dose_Total"].to_numpy(dtype=float),
    )[0, 1]
    loadings = vt[0].copy()
    if direction_corr < 0:
        df["Severity_PC1_ChenLike"] = -df["Severity_PC1_ChenLike"]
        loadings = -loadings

    explained = float((s[0] ** 2) / np.sum(s**2))
    loading_df = pd.DataFrame(
        {
            "feature": features.columns,
            "PC1_loading": loadings,
            "explained_variance_ratio": explained,
        }
    )
    return df, loading_df, explained


def load_metric_values() -> tuple[pd.DataFrame, pd.DataFrame, float]:
    df = pd.read_csv(EVENT_DOSE_CSV).replace([np.inf, -np.inf], np.nan)
    numeric_cols = [
        "Event_ID",
        "Pixel_Count",
        "AreaWeight_Sum",
        "LL_Ratio_w",
        "Duration_Months",
        "Max_Area_km2",
        "I_mean_abs",
        "I_max_abs",
        "I_sum_abs",
        "Volume_Voxels",
    ]
    missing = [col for col in numeric_cols if col not in df.columns]
    if missing:
        raise ValueError(f"Event-dose table missing required columns: {missing}")

    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df[
        (df["Pixel_Count"] >= MIN_PIXEL_COUNT)
        & df["LL_Ratio_w"].notna()
        & df["AreaWeight_Sum"].notna()
        & df["I_sum_abs"].notna()
    ].copy()

    df["Dose_ID"] = df["I_mean_abs"] * df["Duration_Months"]
    df["Dose_Total"] = np.log1p(df["I_sum_abs"])
    df["Dose_VolumeIntensity"] = np.log1p(df["I_mean_abs"] * df["Volume_Voxels"])
    df["Dose_AreaTimeIntensity"] = np.log1p(
        df["I_mean_abs"] * df["Duration_Months"] * df["Max_Area_km2"]
    )
    df["log_I_sum_abs"] = np.log1p(df["I_sum_abs"])
    df["log_Max_Area"] = np.log1p(df["Max_Area_km2"])
    df["log_Volume"] = np.log1p(df["Volume_Voxels"])

    df = add_rank_based_severity(df)
    df, pca_loadings, pca_explained = add_pc1_chenlike_severity(df)

    return df, pca_loadings, pca_explained


def source_tables(metric_values: pd.DataFrame, pca_loadings: pd.DataFrame, pca_explained: float) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    values = metric_values[["Event_ID", "Pixel_Count", "AreaWeight_Sum", "LL_Ratio_w", *METRIC_ORDER]].copy()
    corr = values[METRIC_ORDER].corr(method="spearman")

    long_rows = []
    for metric_i in METRIC_ORDER:
        for metric_j in METRIC_ORDER:
            pair = values[[metric_i, metric_j]].dropna()
            long_rows.append(
                {
                    "metric_i": metric_i,
                    "metric_j": metric_j,
                    "label_i": METRIC_LABELS[metric_i].replace("\n", " "),
                    "label_j": METRIC_LABELS[metric_j].replace("\n", " "),
                    "spearman_rho": float(corr.loc[metric_i, metric_j]),
                    "n_pairwise": int(len(pair)),
                }
            )
    corr_long = pd.DataFrame(long_rows)

    summary_rows = []
    for metric in METRIC_ORDER:
        series = values[metric].replace([np.inf, -np.inf], np.nan).dropna()
        summary_rows.append(
            {
                "metric": metric,
                "label": METRIC_LABELS[metric].replace("\n", " "),
                "formula": METRIC_FORMULAS[metric],
                "n": int(len(series)),
                "mean": float(series.mean()),
                "median": float(series.median()),
                "q05": float(series.quantile(0.05)),
                "q25": float(series.quantile(0.25)),
                "q75": float(series.quantile(0.75)),
                "q95": float(series.quantile(0.95)),
                "min": float(series.min()),
                "max": float(series.max()),
                "spearman_with_Dose_Total": float(corr.loc[metric, "Dose_Total"]),
                "pc1_explained_variance_ratio": pca_explained,
            }
        )
    metric_summary = pd.DataFrame(summary_rows)

    values.to_csv(SOURCE_VALUES, index=False)
    corr.to_csv(SOURCE_CORR)
    corr_long.to_csv(SOURCE_CORR_LONG, index=False)
    metric_summary.to_csv(SOURCE_SUMMARY, index=False)
    pca_loadings.to_csv(SOURCE_PCA, index=False)
    return values, corr, metric_summary


def draw_heatmap(ax: plt.Axes, corr: pd.DataFrame, n_events: int) -> None:
    values = corr.loc[METRIC_ORDER, METRIC_ORDER].to_numpy(dtype=float)
    image = ax.imshow(values, cmap=CORR_CMAP, vmin=0, vmax=1, interpolation="nearest")

    labels = [METRIC_LABELS[metric] for metric in METRIC_ORDER]
    ax.set_xticks(np.arange(len(METRIC_ORDER)))
    ax.set_yticks(np.arange(len(METRIC_ORDER)))
    ax.set_xticklabels(labels, rotation=45, ha="right", va="top", rotation_mode="anchor")
    ax.set_yticklabels(labels)
    ax.tick_params(axis="both", length=0, pad=2)

    ax.set_xticks(np.arange(-0.5, len(METRIC_ORDER), 1), minor=True)
    ax.set_yticks(np.arange(-0.5, len(METRIC_ORDER), 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=0.75)
    ax.tick_params(which="minor", bottom=False, left=False)
    for spine in ax.spines.values():
        spine.set_visible(False)

    for i in range(values.shape[0]):
        for j in range(values.shape[1]):
            if j > i:
                continue
            rho = values[i, j]
            color = "white" if rho >= 0.72 else "#2B2B2B"
            ax.text(
                j,
                i,
                f"{rho:.2f}",
                ha="center",
                va="center",
                fontsize=4.9,
                color=color,
                fontweight="bold" if rho >= 0.90 else "normal",
            )

    panel_title(ax, "a", "Candidate MYD dose-index correlations", y=1.035)
    return image


def build_figure() -> plt.Figure:
    configure_style()
    metric_values, pca_loadings, pca_explained = load_metric_values()
    values, corr, _summary = source_tables(metric_values, pca_loadings, pca_explained)

    fig = plt.figure(figsize=(mm_to_in(138), mm_to_in(118)), dpi=600)
    ax = fig.add_axes([0.138, 0.135, 0.675, 0.762])
    image = draw_heatmap(ax, corr, n_events=int(len(values)))

    cax = fig.add_axes([0.855, 0.155, 0.018, 0.735])
    cbar = fig.colorbar(image, cax=cax, orientation="vertical")
    cbar.set_label("Spearman rho", fontsize=5.8, labelpad=4.0)
    cbar.set_ticks([0, 0.25, 0.50, 0.75, 1.0])
    cbar.ax.tick_params(labelsize=5.2, length=1.8, width=0.35, pad=1.5)
    cbar.outline.set_linewidth(0.35)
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
    print(f"Saved {SOURCE_CORR}")
    print(f"Saved {SOURCE_CORR_LONG}")
    print(f"Saved {SOURCE_SUMMARY}")
    print(f"Saved {SOURCE_PCA}")


if __name__ == "__main__":
    main()
