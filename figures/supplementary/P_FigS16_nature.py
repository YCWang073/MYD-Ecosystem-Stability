"""
Figure S16: Chen-like PCA severity loadings and explained variance.

Panel map:
  a. PC1 loadings for standardized Chen-like severity features.
  b. Variance explained by PC1-PC7 and cumulative explained variance.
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

EVENT_DOSE_CSV = (
    ROOT
    / "res"
    / "selected_scheme_runs"
    / "B_lag18_rec0p0_stable3_ecom0p05_mindur6_event_level_global_quadrant_with_dose.csv"
)

OUT_BASE = OUT_DIR / "FigureS16_chenlike_pca_severity_Nature"
SOURCE_FEATURES = OUT_DIR / "FigureS16_chenlike_pca_feature_values.csv"
SOURCE_SCORES = OUT_DIR / "FigureS16_chenlike_pca_event_scores.csv"
SOURCE_LOADINGS = OUT_DIR / "FigureS16_chenlike_pca_loadings.csv"
SOURCE_EXPLAINED = OUT_DIR / "FigureS16_chenlike_pca_explained_variance.csv"
SOURCE_SUMMARY = OUT_DIR / "FigureS16_chenlike_pca_summary.csv"

MIN_PIXEL_COUNT = 5

FEATURE_SPECS = [
    ("I_mean", "Mean deficit", "Deficit", "#A87C4F"),
    ("I_mean2", "Mean deficit squared", "Deficit", "#A87C4F"),
    ("I_max", "Maximum deficit", "Deficit", "#A87C4F"),
    ("log_Area", "Log maximum area", "Area", "#4F78A8"),
    ("log_Area2", "Log maximum area squared", "Area", "#4F78A8"),
    ("log_Time", "Log duration", "Time", "#2F806F"),
    ("log_Time2", "Log duration squared", "Time", "#2F806F"),
]

FEATURE_LABELS = {
    "I_mean": r"$I_{mean}$",
    "I_mean2": r"$I_{mean}^{2}$",
    "I_max": r"$I_{max}$",
    "log_Area": "log(area)",
    "log_Area2": r"log(area)$^{2}$",
    "log_Time": "log(time)",
    "log_Time2": r"log(time)$^{2}$",
}

FAMILY_COLORS = {
    "Deficit": "#A87C4F",
    "Area": "#4F78A8",
    "Time": "#2F806F",
}

BAR_LIGHT = "#D9DFE4"
NEUTRAL_DARK = "#282828"
NEUTRAL_MID = "#707070"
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


def percent_formatter(value: float, _pos: int) -> str:
    return f"{value:.0f}%"


def load_events() -> pd.DataFrame:
    df = pd.read_csv(EVENT_DOSE_CSV).replace([np.inf, -np.inf], np.nan)
    required = [
        "Event_ID",
        "Pixel_Count",
        "AreaWeight_Sum",
        "LL_Ratio_w",
        "Duration_Months",
        "Max_Area_km2",
        "I_mean_abs",
        "I_max_abs",
        "I_sum_abs",
    ]
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"Event-dose table missing required columns: {missing}")
    for col in required:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df[
        (df["Pixel_Count"] >= MIN_PIXEL_COUNT)
        & df["LL_Ratio_w"].notna()
        & df["AreaWeight_Sum"].notna()
        & df["I_sum_abs"].notna()
        & (df["Duration_Months"] > 0)
        & (df["Max_Area_km2"] > 0)
        & df["I_mean_abs"].notna()
        & df["I_max_abs"].notna()
    ].copy()
    df["Dose_Total"] = np.log1p(df["I_sum_abs"])
    return df


def make_feature_table(df: pd.DataFrame) -> pd.DataFrame:
    log_area = np.log1p(df["Max_Area_km2"])
    log_time = np.log1p(df["Duration_Months"])
    features = pd.DataFrame(
        {
            "Event_ID": df["Event_ID"].astype(int),
            "Dose_Total": df["Dose_Total"],
            "I_mean": df["I_mean_abs"],
            "I_mean2": df["I_mean_abs"] ** 2,
            "I_max": df["I_max_abs"],
            "log_Area": log_area,
            "log_Area2": log_area**2,
            "log_Time": log_time,
            "log_Time2": log_time**2,
        },
        index=df.index,
    )
    return features.replace([np.inf, -np.inf], np.nan).dropna().copy()


def run_pca(features: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    feature_cols = [spec[0] for spec in FEATURE_SPECS]
    x = features[feature_cols].to_numpy(dtype=float)
    means = x.mean(axis=0)
    stds = x.std(axis=0, ddof=0)
    z = (x - means) / stds

    _u, singular_values, vt = np.linalg.svd(z, full_matrices=False)
    scores = z @ vt.T
    explained = (singular_values**2) / np.sum(singular_values**2)

    pc1_corr = float(np.corrcoef(scores[:, 0], features["Dose_Total"].to_numpy(dtype=float))[0, 1])
    if pc1_corr < 0:
        scores *= -1
        vt *= -1
        pc1_corr = -pc1_corr

    pc_names = [f"PC{i + 1}" for i in range(len(feature_cols))]
    scores_df = pd.DataFrame(scores, columns=pc_names, index=features.index)
    scores_df.insert(0, "Event_ID", features["Event_ID"].to_numpy(dtype=int))
    scores_df.insert(1, "Dose_Total", features["Dose_Total"].to_numpy(dtype=float))
    scores_df["PC1_Pearson_with_Dose_Total"] = pc1_corr

    loading_rows = []
    for pc_idx, pc_name in enumerate(pc_names):
        for feat_idx, (feature, description, family, color) in enumerate(FEATURE_SPECS):
            loading_rows.append(
                {
                    "component": pc_name,
                    "feature": feature,
                    "feature_label": FEATURE_LABELS[feature].replace("$", ""),
                    "description": description,
                    "family": family,
                    "loading": float(vt[pc_idx, feat_idx]),
                    "absolute_loading": float(abs(vt[pc_idx, feat_idx])),
                    "family_color": color,
                }
            )
    loadings_df = pd.DataFrame(loading_rows)

    explained_df = pd.DataFrame(
        {
            "component": pc_names,
            "component_number": np.arange(1, len(pc_names) + 1),
            "explained_variance_ratio": explained,
            "explained_variance_percent": explained * 100.0,
            "cumulative_explained_variance_ratio": np.cumsum(explained),
            "cumulative_explained_variance_percent": np.cumsum(explained) * 100.0,
            "singular_value": singular_values,
        }
    )

    standardization_df = pd.DataFrame(
        {
            "feature": feature_cols,
            "mean_before_standardization": means,
            "std_before_standardization": stds,
        }
    )
    return scores_df, loadings_df, explained_df, standardization_df


def write_source_tables(
    features: pd.DataFrame,
    scores: pd.DataFrame,
    loadings: pd.DataFrame,
    explained: pd.DataFrame,
    standardization: pd.DataFrame,
) -> pd.DataFrame:
    pc1 = loadings[loadings["component"] == "PC1"].copy()
    pc1 = pc1.merge(standardization, on="feature", how="left")
    pc1_explained = float(explained.loc[explained["component"] == "PC1", "explained_variance_ratio"].iloc[0])
    pc1_corr = float(scores["PC1_Pearson_with_Dose_Total"].iloc[0])
    summary = pd.DataFrame(
        [
            {
                "sample_filter": f"Pixel_Count >= {MIN_PIXEL_COUNT}; LL_Ratio_w, AreaWeight_Sum, I_sum_abs finite",
                "n_events": int(len(features)),
                "n_features": int(len(FEATURE_SPECS)),
                "PC1_explained_variance_ratio": pc1_explained,
                "PC1_explained_variance_percent": pc1_explained * 100.0,
                "PC1_Pearson_with_Dose_Total": pc1_corr,
                "sign_rule": "PC1 sign aligned to positive Pearson correlation with Dose_Total",
            }
        ]
    )

    features.to_csv(SOURCE_FEATURES, index=False)
    scores.to_csv(SOURCE_SCORES, index=False)
    loadings.to_csv(SOURCE_LOADINGS, index=False)
    explained.to_csv(SOURCE_EXPLAINED, index=False)
    summary.to_csv(SOURCE_SUMMARY, index=False)
    return summary


def style_axis(ax: plt.Axes) -> None:
    ax.set_facecolor(PANEL_BG)
    ax.grid(axis="x", color="white", linewidth=0.8)
    ax.grid(axis="y", color="white", linewidth=0.45, alpha=0.8)
    ax.tick_params(length=2.5, width=0.45, color="#444444")


def draw_panel_a(ax: plt.Axes, loadings: pd.DataFrame, summary: pd.DataFrame) -> None:
    pc1 = loadings[loadings["component"] == "PC1"].copy()
    pc1["order"] = pc1["feature"].map({feature: idx for idx, (feature, *_rest) in enumerate(FEATURE_SPECS)})
    pc1 = pc1.sort_values("order", ascending=False)
    y = np.arange(len(pc1))
    colors = pc1["family"].map(FAMILY_COLORS).to_list()

    ax.barh(y, pc1["loading"], height=0.68, color=colors, alpha=0.88, edgecolor="white", linewidth=0.6, zorder=3)
    ax.axvline(0, color=NEUTRAL_DARK, lw=0.65, zorder=4)
    ax.set_yticks(y)
    ax.set_yticklabels([FEATURE_LABELS[f] for f in pc1["feature"]])
    ax.set_xlim(0, max(0.50, float(pc1["loading"].max()) * 1.25))
    ax.set_xlabel("PC1 loading")

    for yi, value in zip(y, pc1["loading"]):
        ax.text(
            value + 0.012,
            yi,
            f"{value:.2f}",
            ha="left",
            va="center",
            fontsize=5.4,
            color=NEUTRAL_DARK,
        )

    handles = [Patch(facecolor=color, edgecolor="none", label=family) for family, color in FAMILY_COLORS.items()]
    ax.legend(handles=handles, loc="lower right", handlelength=1.2, handletextpad=0.45, borderaxespad=0.35)
    ax.text(
        0.98,
        0.96,
        f"PC1={summary.loc[0, 'PC1_explained_variance_percent']:.1f}%\n"
        f"r(PC1, Dose_Total)={summary.loc[0, 'PC1_Pearson_with_Dose_Total']:.2f}",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=5.6,
        color=NEUTRAL_DARK,
        linespacing=1.15,
    )
    panel_title(ax, "a", "PC1 loading structure")


def draw_panel_b(ax: plt.Axes, explained: pd.DataFrame) -> None:
    x = explained["component_number"].to_numpy(dtype=int)
    labels = explained["component"].to_list()
    variance = explained["explained_variance_percent"].to_numpy(dtype=float)
    cumulative = explained["cumulative_explained_variance_percent"].to_numpy(dtype=float)

    bar_colors = [FAMILY_COLORS["Area"] if i == 1 else BAR_LIGHT for i in x]
    ax.bar(x, variance, width=0.68, color=bar_colors, edgecolor="white", linewidth=0.55, zorder=3, label="Component")
    ax.plot(
        x,
        cumulative,
        color=NEUTRAL_DARK,
        lw=1.05,
        marker="o",
        ms=3.3,
        mfc=NEUTRAL_DARK,
        mec="white",
        mew=0.5,
        zorder=5,
        label="Cumulative",
    )
    ax.axhline(80, color=NEUTRAL_MID, lw=0.65, ls=":", zorder=2)
    ax.axhline(95, color=NEUTRAL_MID, lw=0.65, ls=":", zorder=2)
    ax.text(7.35, 80, "80%", ha="right", va="bottom", fontsize=5.2, color=NEUTRAL_MID)
    ax.text(7.35, 95, "95%", ha="right", va="bottom", fontsize=5.2, color=NEUTRAL_MID)

    ax.text(x[0], variance[0] - 4.0, f"{variance[0]:.1f}", ha="center", va="top", fontsize=5.2, color="white")
    for xi, yi in zip(x[1:4], variance[1:4]):
        ax.text(xi, yi + 2.2, f"{yi:.1f}", ha="center", va="bottom", fontsize=5.2, color=NEUTRAL_DARK)
    for xi, yi in zip(x[1:4], cumulative[1:4]):
        ax.text(xi + 0.08, yi + 1.5, f"{yi:.1f}", ha="left", va="bottom", fontsize=5.0, color=NEUTRAL_DARK)

    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_xlim(0.35, len(labels) + 0.65)
    ax.set_ylim(0, 105)
    ax.set_xlabel("Principal component")
    ax.set_ylabel("Variance explained")
    ax.yaxis.set_major_formatter(FuncFormatter(percent_formatter))
    ax.legend(
        handles=[
            Patch(facecolor=FAMILY_COLORS["Area"], edgecolor="none", label="Explained variance"),
            Line2D([0], [0], color=NEUTRAL_DARK, lw=1.05, marker="o", ms=3.3, label="Cumulative"),
        ],
        loc="center right",
        handlelength=1.6,
        handletextpad=0.45,
        borderaxespad=0.35,
    )
    panel_title(ax, "b", "Variance captured by each component")


def save_figure(fig: plt.Figure) -> None:
    fig.savefig(f"{OUT_BASE}.svg", bbox_inches="tight")
    fig.savefig(f"{OUT_BASE}.pdf", bbox_inches="tight")
    fig.savefig(f"{OUT_BASE}.png", dpi=600, bbox_inches="tight")
    fig.savefig(f"{OUT_BASE}.tiff", dpi=600, bbox_inches="tight")


def main() -> None:
    configure_style()
    event = load_events()
    features = make_feature_table(event)
    scores, loadings, explained, standardization = run_pca(features)
    summary = write_source_tables(features, scores, loadings, explained, standardization)

    fig = plt.figure(figsize=(mm_to_in(183), mm_to_in(82)))
    gs = fig.add_gridspec(
        1,
        2,
        left=0.065,
        right=0.99,
        bottom=0.16,
        top=0.88,
        wspace=0.27,
        width_ratios=[1.06, 1.0],
    )
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    for ax in (ax_a, ax_b):
        style_axis(ax)

    draw_panel_a(ax_a, loadings, summary)
    draw_panel_b(ax_b, explained)
    save_figure(fig)
    plt.close(fig)

    print(f"Saved {OUT_BASE}.svg/.pdf/.png/.tiff")
    print(f"n={len(features)}")
    print(f"PC1 explained={summary.loc[0, 'PC1_explained_variance_percent']:.3f}%")
    print(f"PC1 Pearson with Dose_Total={summary.loc[0, 'PC1_Pearson_with_Dose_Total']:.3f}")


if __name__ == "__main__":
    main()
