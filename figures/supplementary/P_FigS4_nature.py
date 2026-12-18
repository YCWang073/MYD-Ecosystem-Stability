"""
Figure S4: NDVI ensemble averaging before/after comparison.

Panel map:
  Single panel. Faded lines show three global area-weighted NDVI products
  before averaging; the dark line shows the merged NDVI ensemble mean.
"""

from __future__ import annotations

from pathlib import Path
import warnings

import matplotlib as mpl

mpl.use("Agg")

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr
from matplotlib.lines import Line2D


warnings.filterwarnings("ignore", category=UserWarning)


ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "res" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

NDVI_MEMBER_DIR = ROOT / "res" / "NDVI_BF_MERGE"
NDVI_MERGED_NC = ROOT / "res" / "NDVI_MERGED.nc"

OUT_BASE = OUT_DIR / "FigureS4_ndvi_ensemble_time_series_Nature"
SOURCE_TIMESERIES = OUT_DIR / "FigureS4_ndvi_global_timeseries.csv"
SOURCE_SUMMARY = OUT_DIR / "FigureS4_ndvi_summary.csv"

TIME_START = "1981-06-01"
TIME_END = "2022-12-31"
MIN_VALID_COVERAGE_OF_MEMBER_MAX = 0.50

MEMBERS = [
    ("NOAA CDR", "NOAA_NDVI_MONTHLY_BF_MERGE.nc", "#4F78A8"),
    ("PKU GIMMS", "PKU_GIMMS_NDVI_MONTHLY_BF_MERGE.nc", "#7F9F63"),
    ("VIP30", "VIP-30_NDVI_MONTHLY_BF_MERGE.nc", "#C98735"),
]

NEUTRAL_DARK = "#222222"


def mm_to_in(value: float) -> float:
    return value / 25.4


def configure_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "font.size": 6.6,
            "axes.titlesize": 7.0,
            "axes.labelsize": 6.4,
            "xtick.labelsize": 5.8,
            "ytick.labelsize": 5.8,
            "legend.fontsize": 5.8,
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


def panel_title(ax: plt.Axes, title: str, y: float = 1.030) -> None:
    ax.set_title(title, fontsize=10.0, fontweight="bold", pad=5)


def ndvi_var_name(ds: xr.Dataset) -> str:
    if "ndvi" in ds.data_vars:
        return "ndvi"
    if "NDVI" in ds.data_vars:
        return "NDVI"
    raise ValueError(f"Dataset variables do not include ndvi/NDVI: {list(ds.data_vars)}")


def area_weighted_global_ndvi(path: Path) -> tuple[pd.Series, pd.Series]:
    with xr.open_dataset(path) as ds:
        var_name = ndvi_var_name(ds)
        ndvi = ds[var_name].sel(time=slice(TIME_START, TIME_END)).astype(float)
        ndvi = ndvi.where((ndvi >= -1.0) & (ndvi <= 1.0))

        lat = ds["lat"].astype(float)
        weights = xr.DataArray(
            np.cos(np.deg2rad(lat.values)).clip(min=0),
            coords={"lat": ds["lat"]},
            dims=("lat",),
        )
        valid_area = ndvi.notnull().astype(float).weighted(weights).sum(dim=("lat", "lon")).load()
        max_valid_area = float(valid_area.max(skipna=True))
        if max_valid_area <= 0 or not np.isfinite(max_valid_area):
            coverage = xr.full_like(valid_area, np.nan, dtype=float)
        else:
            coverage = valid_area / max_valid_area

        ndvi = ndvi.where(coverage >= MIN_VALID_COVERAGE_OF_MEMBER_MAX)
        ts = ndvi.weighted(weights).mean(dim=("lat", "lon"), skipna=True).load()
        dates = pd.to_datetime(ts["time"].values)
        value_series = pd.Series(ts.values.astype(float), index=dates, name=path.stem)
        coverage_series = pd.Series(coverage.values.astype(float), index=dates, name=f"{path.stem}_coverage")
        return value_series, coverage_series


def load_timeseries() -> tuple[pd.DataFrame, pd.DataFrame]:
    series = []
    coverage_series = []
    for label, filename, _color in MEMBERS:
        member_ts, member_coverage = area_weighted_global_ndvi(NDVI_MEMBER_DIR / filename)
        member_ts.name = label
        member_coverage.name = f"{label}_ValidCoverageOfMax"
        series.append(member_ts)
        coverage_series.append(member_coverage)

    member_df = pd.concat(series, axis=1, join="outer").sort_index()
    coverage_df = pd.concat(coverage_series, axis=1, join="outer").sort_index()
    member_cols = [label for label, _filename, _color in MEMBERS]
    member_df["Member_Count"] = member_df[member_cols].notna().sum(axis=1)
    member_df["Member_Mean"] = member_df[member_cols].mean(axis=1)
    member_df["Member_SD"] = member_df[member_cols].std(axis=1, ddof=1)
    member_df["Member_Min"] = member_df[member_cols].min(axis=1)
    member_df["Member_Max"] = member_df[member_cols].max(axis=1)

    merged, merged_coverage = area_weighted_global_ndvi(NDVI_MERGED_NC)
    merged.name = "Merged_NDVI"
    merged_coverage.name = "Merged_ValidCoverageOfMax"

    df = pd.DataFrame(index=merged.index).join(member_df, how="left")
    df = df.join(merged, how="left")
    df = df.join(coverage_df, how="left")
    df = df.join(merged_coverage, how="left")
    df.insert(0, "Date", df.index)
    df.insert(1, "Year", df.index.year)
    df.insert(2, "Month", df.index.month)

    summary = summarize_timeseries(df, member_cols)
    return df.reset_index(drop=True), summary


def summarize_timeseries(df: pd.DataFrame, member_cols: list[str]) -> pd.DataFrame:
    diff = df["Merged_NDVI"] - df["Member_Mean"]
    corr = df["Merged_NDVI"].corr(df["Member_Mean"])
    rmse = float(np.sqrt(np.nanmean(diff.to_numpy(dtype=float) ** 2)))

    rows = [
        {"Metric": "Time_start", "Value": pd.to_datetime(df["Date"].min()).strftime("%Y-%m-%d")},
        {"Metric": "Time_end", "Value": pd.to_datetime(df["Date"].max()).strftime("%Y-%m-%d")},
        {"Metric": "N_months", "Value": int(len(df))},
        {"Metric": "N_members", "Value": int(len(member_cols))},
        {"Metric": "N_months_all_members_valid", "Value": int((df["Member_Count"] == len(member_cols)).sum())},
        {"Metric": "N_months_two_or_more_members_valid", "Value": int((df["Member_Count"] >= 2).sum())},
        {"Metric": "Min_valid_coverage_of_member_max", "Value": MIN_VALID_COVERAGE_OF_MEMBER_MAX},
        {"Metric": "Mean_member_SD", "Value": float(df["Member_SD"].mean())},
        {"Metric": "Median_member_SD", "Value": float(df["Member_SD"].median())},
        {"Metric": "Max_member_SD", "Value": float(df["Member_SD"].max())},
        {"Metric": "Mean_member_range", "Value": float((df["Member_Max"] - df["Member_Min"]).mean())},
        {"Metric": "Merged_vs_member_mean_r", "Value": float(corr)},
        {"Metric": "Merged_vs_member_mean_RMSE", "Value": rmse},
        {"Metric": "Merged_vs_member_mean_mean_abs_diff", "Value": float(np.nanmean(np.abs(diff)))},
        {"Metric": "Merged_NDVI_min", "Value": float(df["Merged_NDVI"].min())},
        {"Metric": "Merged_NDVI_max", "Value": float(df["Merged_NDVI"].max())},
    ]

    for col in member_cols:
        coverage_col = f"{col}_ValidCoverageOfMax"
        rows.extend(
            [
                {"Metric": f"Available_months_{col}", "Value": int(df[col].notna().sum())},
                {
                    "Metric": f"Low_coverage_months_{col}",
                    "Value": int((df[coverage_col] < MIN_VALID_COVERAGE_OF_MEMBER_MAX).sum()),
                },
                {"Metric": f"Mean_NDVI_{col}", "Value": float(df[col].mean())},
            ]
        )
    return pd.DataFrame(rows)


def compute_ylim(df: pd.DataFrame, member_cols: list[str]) -> tuple[float, float]:
    values = df[member_cols + ["Merged_NDVI"]].to_numpy(dtype=float)
    ymin = np.nanmin(values)
    ymax = np.nanmax(values)
    pad = max(0.025, (ymax - ymin) * 0.10)
    low = max(-0.05, np.floor((ymin - pad) * 20) / 20)
    high = min(1.0, np.ceil((ymax + pad) * 20) / 20)
    return float(low), float(high)


def style_time_axis(ax: plt.Axes) -> None:
    ax.grid(axis="y", color="#D9D9D9", linewidth=0.32, alpha=0.72)
    ax.tick_params(axis="both", length=2.4, width=0.42, color="#444444", pad=2)
    ax.xaxis.set_major_locator(mdates.YearLocator(5))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.xaxis.set_minor_locator(mdates.YearLocator(1))
    ax.set_axisbelow(True)


def add_overlay_legend(fig: plt.Figure) -> None:
    handles = [Line2D([0], [0], color=NEUTRAL_DARK, lw=1.55, label="Merged ensemble mean")]
    handles.extend(
        Line2D([0], [0], color=color, lw=0.85, alpha=0.52, label=label)
        for label, _filename, color in MEMBERS
    )
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.545, 0.070),
        ncol=4,
        handlelength=1.45,
        columnspacing=1.05,
        handletextpad=0.35,
        fontsize=5.8,
        frameon=False,
    )


def build_figure() -> plt.Figure:
    configure_style()
    df, summary = load_timeseries()
    member_cols = [label for label, _filename, _color in MEMBERS]

    df.to_csv(SOURCE_TIMESERIES, index=False)
    summary.to_csv(SOURCE_SUMMARY, index=False)

    x = mdates.date2num(pd.to_datetime(df["Date"]).to_numpy(dtype="datetime64[ns]"))
    ylim = compute_ylim(df, member_cols)

    fig, ax = plt.subplots(1, 1, figsize=(mm_to_in(183), mm_to_in(82)), dpi=600)
    fig.subplots_adjust(left=0.073, right=0.985, top=0.905, bottom=0.145)

    for label, _filename, color in MEMBERS:
        ax.plot(
            x,
            df[label],
            color=color,
            lw=0.72,
            alpha=0.44,
            solid_capstyle="round",
            zorder=2,
        )
    ax.plot(
        x,
        df["Merged_NDVI"].to_numpy(dtype=float),
        color=NEUTRAL_DARK,
        lw=1.55,
        solid_capstyle="round",
        zorder=5,
    )

    panel_title(ax, "NDVI products before averaging and merged ensemble mean")
    ax.set_ylabel("Global mean NDVI")
    ax.set_xlabel("Year")
    ax.set_ylim(*ylim)
    style_time_axis(ax)
    add_overlay_legend(fig)

    ax.set_xlim(x.min(), x.max())
    ax.xaxis_date()
    for spine in ["left", "bottom"]:
        ax.spines[spine].set_color("#333333")
        ax.spines[spine].set_linewidth(0.45)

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
    print(f"Saved {SOURCE_TIMESERIES}")
    print(f"Saved {SOURCE_SUMMARY}")


if __name__ == "__main__":
    main()
