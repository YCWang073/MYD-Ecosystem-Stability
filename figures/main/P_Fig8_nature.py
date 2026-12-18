"""
Figure 8: Semi-arid systems show higher background vulnerability under
low-dose MYD, without a higher low-dose unrecovered-event fraction.

Panel map:
  a. LL_Ratio_w across dose bins and AI zones
  b. HH_Ratio_w across dose bins and AI zones
  c. Rt_Resistance_wmean across dose bins and AI zones
  d. Fraction of events with unrecovered pixels across dose bins and AI zones
"""

from __future__ import annotations

from pathlib import Path
import warnings

import matplotlib as mpl

mpl.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter
from scipy.stats import fisher_exact, mannwhitneyu


warnings.filterwarnings("ignore", category=UserWarning)


ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "res" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

EVENT_ZONE_CSV = ROOT / "res" / "threshold_detection_diagnostics" / "B_event_zone_level_with_dose.csv"

OUT_BASE = OUT_DIR / "Figure8_low_dose_background_vulnerability_Nature"
SOURCE_EVENTS = OUT_DIR / "Figure8_event_zone_dosebin_data.csv"
SOURCE_SUMMARY = OUT_DIR / "Figure8_panel_summary.csv"
SOURCE_COMPARISONS = OUT_DIR / "Figure8_zone_comparisons.csv"
SOURCE_BIN_DEFINITIONS = OUT_DIR / "Figure8_dose_bin_definitions.csv"

N_BOOT = 2000
RANDOM_STATE = 826

DOSE_BINS = ["Low", "Medium", "High"]
ZONES = ["humid_mask", "semi_arid_mask"]
ZONE_LABELS = {"humid_mask": "Humid", "semi_arid_mask": "Semi-arid"}
ZONE_COLORS = {"humid_mask": "#3F7E98", "semi_arid_mask": "#B7763A"}
ZONE_DARK = {"humid_mask": "#174F66", "semi_arid_mask": "#7C4A21"}

NEUTRAL_DARK = "#272727"
NEUTRAL_MID = "#747474"
NEUTRAL_LIGHT = "#D8D8D8"
PANEL_BG = "#FAFAFA"
LOW_DOSE_SHADE = "#F3E8C5"

PANEL_CONFIG = [
    {
        "panel": "A_LL",
        "label": "a",
        "title": "Low-resistance, low-resilience state",
        "metric": "LL_Ratio_w",
        "response_col": "LL_Ratio_w",
        "summary": "mean",
        "ylabel": "LL ratio",
        "percent": True,
        "ylim": (-0.035, 1.035),
    },
    {
        "panel": "B_HH",
        "label": "b",
        "title": "High-resistance, high-resilience state",
        "metric": "HH_Ratio_w",
        "response_col": "HH_Ratio_w",
        "summary": "mean",
        "ylabel": "HH ratio",
        "percent": True,
        "ylim": (-0.035, 1.035),
    },
    {
        "panel": "C_Rt",
        "label": "c",
        "title": "Resistance under low-to-high dose",
        "metric": "Rt_Resistance_wmean",
        "response_col": "Rt_Resistance_wmean",
        "summary": "mean",
        "ylabel": "Resistance, Rt",
        "percent": False,
        "ylim": (0, 900),
        "symlog": True,
    },
    {
        "panel": "D_unrecovered",
        "label": "d",
        "title": "Events with unrecovered pixels",
        "metric": "Has_Unrecovered",
        "response_col": "Has_Unrecovered",
        "summary": "proportion",
        "ylabel": "Events with unrecovered pixels",
        "percent": True,
        "ylim": (-0.035, 1.035),
    },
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
            "axes.labelsize": 6.4,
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


def percent_formatter(value: float, _pos: int) -> str:
    return f"{value * 100:.0f}%"


def plain_formatter(value: float, _pos: int) -> str:
    if value >= 100:
        return f"{value:.0f}"
    if value >= 10:
        return f"{value:.0f}"
    return f"{value:g}"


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
        0.052,
        y,
        title,
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=7.0,
        fontweight="bold",
        color="black",
    )


def load_event_data() -> pd.DataFrame:
    df = pd.read_csv(EVENT_ZONE_CSV).replace([np.inf, -np.inf], np.nan)
    required = [
        "Event_ID",
        "AI_Zone",
        "Dose_Total",
        "LL_Ratio_w",
        "HH_Ratio_w",
        "Rt_Resistance_wmean",
        "Unrecovered_Ratio_w",
        "Pixel_Count",
        "AreaWeight_Sum",
    ]
    missing = [col for col in required if col not in df.columns]
    if missing:
        raise ValueError(f"Event-zone table is missing required columns: {missing}")

    for col in required:
        if col != "AI_Zone":
            df[col] = pd.to_numeric(df[col], errors="coerce")
    for col in ["LL_Ratio_w", "HH_Ratio_w", "Unrecovered_Ratio_w"]:
        df[col] = df[col].clip(0, 1)

    df = df[df["AI_Zone"].isin(ZONES) & df["Dose_Total"].notna()].copy()
    df["Dose_Bin"] = pd.qcut(
        df["Dose_Total"],
        q=[0, 0.33, 0.66, 1.0],
        labels=DOSE_BINS,
        duplicates="drop",
    )
    df["Dose_Bin"] = pd.Categorical(df["Dose_Bin"], categories=DOSE_BINS, ordered=True)
    df["Has_Unrecovered"] = (df["Unrecovered_Ratio_w"] > 0).astype(float)
    return df


def bootstrap_ci(values: np.ndarray, stat: str, rng: np.random.Generator) -> tuple[float, float, float]:
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if len(values) == 0:
        return np.nan, np.nan, np.nan
    if stat in {"mean", "proportion"}:
        center = float(np.nanmean(values))
    elif stat == "median":
        center = float(np.nanmedian(values))
    else:
        raise ValueError(f"Unsupported statistic: {stat}")

    if len(values) < 3:
        return center, center, center

    boot = np.empty(N_BOOT, dtype=float)
    for i in range(N_BOOT):
        sample = values[rng.integers(0, len(values), len(values))]
        boot[i] = np.nanmedian(sample) if stat == "median" else np.nanmean(sample)
    return center, float(np.nanpercentile(boot, 2.5)), float(np.nanpercentile(boot, 97.5))


def compute_summary(df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    rows = []
    for cfg in PANEL_CONFIG:
        metric = cfg["response_col"]
        for dose_bin in DOSE_BINS:
            for zone in ZONES:
                sub = df[(df["Dose_Bin"] == dose_bin) & (df["AI_Zone"] == zone)]
                values = sub[metric].dropna().to_numpy(dtype=float)
                center, lo, hi = bootstrap_ci(values, cfg["summary"], rng)
                rows.append(
                    {
                        "panel": cfg["panel"],
                        "metric": cfg["metric"],
                        "Dose_Bin": dose_bin,
                        "AI_Zone": zone,
                        "zone_label": ZONE_LABELS[zone],
                        "n": int(len(values)),
                        "estimate_type": cfg["summary"],
                        "estimate": center,
                        "ci_low": lo,
                        "ci_high": hi,
                        "dose_min": float(sub["Dose_Total"].min()) if len(sub) else np.nan,
                        "dose_max": float(sub["Dose_Total"].max()) if len(sub) else np.nan,
                    }
                )
    return pd.DataFrame(rows)


def p_label(p_value: float) -> str:
    if not np.isfinite(p_value):
        return "P = NA"
    if p_value < 0.001:
        return "P < 0.001"
    return f"P = {p_value:.3f}"


def dose_bin_definitions(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for dose_bin in DOSE_BINS:
        sub = df[df["Dose_Bin"] == dose_bin]
        rows.append(
            {
                "Dose_Bin": dose_bin,
                "dose_min": float(sub["Dose_Total"].min()) if len(sub) else np.nan,
                "dose_max": float(sub["Dose_Total"].max()) if len(sub) else np.nan,
                "n_event_zone": int(len(sub)),
                "n_humid": int((sub["AI_Zone"] == "humid_mask").sum()),
                "n_semi_arid": int((sub["AI_Zone"] == "semi_arid_mask").sum()),
            }
        )
    return pd.DataFrame(rows)


def compute_comparisons(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for cfg in PANEL_CONFIG:
        metric = cfg["response_col"]
        for dose_bin in DOSE_BINS:
            humid = df[(df["Dose_Bin"] == dose_bin) & (df["AI_Zone"] == "humid_mask")][metric].dropna()
            semi = df[(df["Dose_Bin"] == dose_bin) & (df["AI_Zone"] == "semi_arid_mask")][metric].dropna()
            if len(humid) < 3 or len(semi) < 3:
                p_value = np.nan
                method = "insufficient"
            elif cfg["summary"] == "proportion":
                table = [
                    [int(semi.sum()), int(len(semi) - semi.sum())],
                    [int(humid.sum()), int(len(humid) - humid.sum())],
                ]
                _, p_value = fisher_exact(table, alternative="two-sided")
                method = "fisher_exact"
            else:
                _, p_value = mannwhitneyu(semi, humid, alternative="two-sided")
                method = "mannwhitneyu"
            rows.append(
                {
                    "panel": cfg["panel"],
                    "metric": cfg["metric"],
                    "Dose_Bin": dose_bin,
                    "n_humid": int(len(humid)),
                    "n_semi_arid": int(len(semi)),
                    "humid_mean": float(humid.mean()) if len(humid) else np.nan,
                    "semi_arid_mean": float(semi.mean()) if len(semi) else np.nan,
                    "semi_minus_humid_mean": float(semi.mean() - humid.mean()) if len(humid) and len(semi) else np.nan,
                    "test": method,
                    "p_value": p_value,
                    "p_label": p_label(p_value),
                }
            )
    return pd.DataFrame(rows)


def jitter_positions(n: int, center: float, rng: np.random.Generator) -> np.ndarray:
    if n == 0:
        return np.array([])
    return center + rng.normal(0, 0.035, n)


def draw_low_dose_bracket(ax, cfg: dict, comparison: pd.Series) -> None:
    y_min, y_max = cfg["ylim"]
    if cfg.get("symlog", False):
        y = 650
        tick = 55
        text_y = 720
    else:
        y = y_max - (y_max - y_min) * 0.105
        tick = (y_max - y_min) * 0.025
        text_y = y + tick * 1.15
    x0, x1 = -0.18, 0.18
    ax.plot([x0, x0, x1, x1], [y - tick, y, y, y - tick], color=NEUTRAL_DARK, lw=0.55, clip_on=False)
    ax.text(0, text_y, comparison["p_label"], ha="center", va="bottom", fontsize=5.4, color=NEUTRAL_DARK)


def draw_panel(
    ax,
    df: pd.DataFrame,
    summary: pd.DataFrame,
    comparisons: pd.DataFrame,
    cfg: dict,
    rng: np.random.Generator,
) -> None:
    metric = cfg["response_col"]
    ax.set_facecolor(PANEL_BG)
    ax.axvspan(-0.50, 0.50, color=LOW_DOSE_SHADE, alpha=0.26, lw=0, zorder=0)

    offsets = {"humid_mask": -0.18, "semi_arid_mask": 0.18}
    x_centers = np.arange(len(DOSE_BINS), dtype=float)

    for zone in ZONES:
        zone_color = ZONE_COLORS[zone]
        zone_dark = ZONE_DARK[zone]
        xs = []
        estimates = []
        ci_low = []
        ci_high = []
        for bin_index, dose_bin in enumerate(DOSE_BINS):
            xpos = x_centers[bin_index] + offsets[zone]
            sub = df[(df["AI_Zone"] == zone) & (df["Dose_Bin"] == dose_bin)]
            values = sub[metric].dropna().to_numpy(dtype=float)
            if len(values):
                sample = values if len(values) <= 160 else rng.choice(values, size=160, replace=False)
                display_sample = sample.copy()
                if cfg["summary"] == "proportion":
                    display_sample = np.clip(display_sample + rng.normal(0, 0.014, len(display_sample)), 0, 1)
                ax.scatter(
                    jitter_positions(len(sample), xpos, rng),
                    display_sample,
                    s=6.0,
                    color=zone_color,
                    alpha=0.15,
                    linewidths=0,
                    rasterized=True,
                    zorder=1,
                )

            row = summary[
                (summary["panel"] == cfg["panel"])
                & (summary["Dose_Bin"] == dose_bin)
                & (summary["AI_Zone"] == zone)
            ].iloc[0]
            xs.append(xpos)
            estimates.append(row["estimate"])
            ci_low.append(row["ci_low"])
            ci_high.append(row["ci_high"])

        estimates = np.asarray(estimates, dtype=float)
        ci_low = np.asarray(ci_low, dtype=float)
        ci_high = np.asarray(ci_high, dtype=float)
        ax.plot(xs, estimates, color=zone_dark, lw=1.0, alpha=0.92, zorder=3)
        ax.errorbar(
            xs,
            estimates,
            yerr=[np.maximum(0, estimates - ci_low), np.maximum(0, ci_high - estimates)],
            fmt="o",
            ms=3.5,
            mfc="white",
            mec=zone_dark,
            mew=0.75,
            ecolor=zone_dark,
            elinewidth=0.62,
            capsize=1.9,
            zorder=4,
        )

    low_comparison = comparisons[(comparisons["panel"] == cfg["panel"]) & (comparisons["Dose_Bin"] == "Low")].iloc[0]
    draw_low_dose_bracket(ax, cfg, low_comparison)

    ax.set_xlim(-0.55, 2.55)
    ax.set_ylim(*cfg["ylim"])
    ax.set_xticks(x_centers)
    bin_counts = df.groupby("Dose_Bin", observed=True).size().reindex(DOSE_BINS).fillna(0).astype(int)
    ax.set_xticklabels([f"{dose_bin}\nn={int(bin_counts.loc[dose_bin])}" for dose_bin in DOSE_BINS])
    ax.set_xlabel("MYD dose bin")
    ax.set_ylabel(cfg["ylabel"])
    ax.grid(axis="y", color="0.88", lw=0.35)
    if cfg.get("symlog", False):
        ax.set_yscale("symlog", linthresh=5, linscale=0.55)
        ax.set_yticks([0, 10, 30, 100, 300, 800])
        ax.yaxis.set_major_formatter(FuncFormatter(plain_formatter))
    elif cfg["percent"]:
        ax.yaxis.set_major_formatter(FuncFormatter(percent_formatter))
    panel_title(ax, cfg["label"], cfg["title"])


def add_shared_legend(fig: plt.Figure) -> None:
    handles = [
        Patch(facecolor=ZONE_COLORS["humid_mask"], edgecolor="none", alpha=0.42, label="Humid"),
        Patch(facecolor=ZONE_COLORS["semi_arid_mask"], edgecolor="none", alpha=0.42, label="Semi-arid"),
        Patch(facecolor=LOW_DOSE_SHADE, edgecolor="none", alpha=0.45, label="Low-dose bin"),
    ]
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.52, 0.985),
        ncol=3,
        handlelength=1.1,
        columnspacing=1.25,
        handletextpad=0.35,
        fontsize=5.8,
        frameon=False,
    )


def export_source_data(
    df: pd.DataFrame,
    summary: pd.DataFrame,
    comparisons: pd.DataFrame,
    bin_defs: pd.DataFrame,
) -> None:
    event_cols = [
        "Event_ID",
        "AI_Zone",
        "Dose_Total",
        "Dose_Bin",
        "Pixel_Count",
        "AreaWeight_Sum",
        "LL_Ratio_w",
        "HH_Ratio_w",
        "Rt_Resistance_wmean",
        "Unrecovered_Ratio_w",
        "Has_Unrecovered",
    ]
    df[event_cols].to_csv(SOURCE_EVENTS, index=False)
    summary.to_csv(SOURCE_SUMMARY, index=False)
    comparisons.to_csv(SOURCE_COMPARISONS, index=False)
    bin_defs.to_csv(SOURCE_BIN_DEFINITIONS, index=False)


def build_figure() -> plt.Figure:
    configure_style()
    rng = np.random.default_rng(RANDOM_STATE)
    df = load_event_data()
    bin_defs = dose_bin_definitions(df)
    summary = compute_summary(df, rng)
    comparisons = compute_comparisons(df)
    export_source_data(df, summary, comparisons, bin_defs)

    fig = plt.figure(figsize=(mm_to_in(183), mm_to_in(138)), dpi=600)
    grid = fig.add_gridspec(
        nrows=2,
        ncols=2,
        left=0.080,
        right=0.985,
        top=0.895,
        bottom=0.090,
        hspace=0.330,
        wspace=0.255,
    )
    axes = [
        fig.add_subplot(grid[0, 0]),
        fig.add_subplot(grid[0, 1]),
        fig.add_subplot(grid[1, 0]),
        fig.add_subplot(grid[1, 1]),
    ]
    for ax, cfg in zip(axes, PANEL_CONFIG):
        draw_panel(ax, df, summary, comparisons, cfg, rng)
    add_shared_legend(fig)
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
    print(f"Saved {SOURCE_SUMMARY}")
    print(f"Saved {SOURCE_COMPARISONS}")
    print(f"Saved {SOURCE_BIN_DEFINITIONS}")


if __name__ == "__main__":
    main()
