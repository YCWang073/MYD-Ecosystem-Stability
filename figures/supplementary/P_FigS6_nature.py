"""
Figure S6: Temporal characteristics of kNDVI used for ecological response
screening.

Panel map:
  a. Global area-weighted monthly NDVI and kNDVI.
  b. kNDVI monthly climatology after linear detrending of the global series.
  c. Standardized kNDVI anomaly of the global series.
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

NDVI_MERGED_NC = ROOT / "res" / "NDVI_MERGED.nc"

OUT_BASE = OUT_DIR / "FigureS6_kndvi_time_series_characteristics_Nature"
SOURCE_TIMESERIES = OUT_DIR / "FigureS6_kndvi_global_timeseries.csv"
SOURCE_CLIMATOLOGY = OUT_DIR / "FigureS6_kndvi_monthly_climatology.csv"
SOURCE_SUMMARY = OUT_DIR / "FigureS6_kndvi_summary.csv"

TIME_START = "1981-06-01"
TIME_END = "2022-12-31"
ROLLING_WINDOW = 12

NDVI_COLOR = "#6F8FB4"
KNDVI_COLOR = "#1F6F64"
KNDVI_LIGHT = "#BBD6C8"
ANOM_COLOR = "#343434"
NEG_FILL = "#9CB9CF"
POS_FILL = "#D9C48F"
ZERO_COLOR = "#333333"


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
            "legend.fontsize": 5.7,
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


def panel_title(ax: plt.Axes, label: str, title: str, y: float = 1.030) -> None:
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


def load_global_series() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    with xr.open_dataset(NDVI_MERGED_NC) as ds:
        if "ndvi" not in ds:
            raise ValueError("NDVI_MERGED.nc does not contain variable 'ndvi'.")

        ndvi = ds["ndvi"].sel(time=slice(TIME_START, TIME_END)).astype(float)
        ndvi = ndvi.where((ndvi >= -1.0) & (ndvi <= 1.0))
        kndvi = np.tanh(ndvi**2)

        lat = ds["lat"].astype(float)
        weights = xr.DataArray(
            np.cos(np.deg2rad(lat.values)).clip(min=0),
            coords={"lat": ds["lat"]},
            dims=("lat",),
        )
        valid_area = ndvi.notnull().astype(float).weighted(weights).sum(dim=("lat", "lon")).load()
        max_valid_area = float(valid_area.max(skipna=True))
        coverage = valid_area / max_valid_area if max_valid_area > 0 else xr.full_like(valid_area, np.nan, dtype=float)

        ndvi_ts = ndvi.weighted(weights).mean(dim=("lat", "lon"), skipna=True).load()
        kndvi_ts = kndvi.weighted(weights).mean(dim=("lat", "lon"), skipna=True).load()

    dates = pd.to_datetime(ndvi_ts["time"].values)
    df = pd.DataFrame(
        {
            "Date": dates,
            "Year": dates.year,
            "Month": dates.month,
            "NDVI_GlobalMean": ndvi_ts.values.astype(float),
            "kNDVI_GlobalMean": kndvi_ts.values.astype(float),
            "ValidCoverageOfMax": coverage.values.astype(float),
        }
    )

    df = add_temporal_features(df)
    climatology = compute_monthly_climatology(df)
    summary = summarize(df, climatology)
    return df, climatology, summary


def add_temporal_features(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    y = df["kNDVI_GlobalMean"].to_numpy(dtype=float)
    t = np.arange(len(y), dtype=float)
    valid = np.isfinite(y)
    slope, intercept = np.polyfit(t[valid], y[valid], 1)
    trend = slope * t + intercept
    detrended = y - trend + np.nanmean(y)

    tmp = pd.DataFrame(
        {
            "Month": df["Month"].to_numpy(dtype=int),
            "kNDVI_Detrended": detrended,
        }
    )
    month_mean = tmp.groupby("Month")["kNDVI_Detrended"].transform("mean").to_numpy(dtype=float)
    month_std = tmp.groupby("Month")["kNDVI_Detrended"].transform("std").to_numpy(dtype=float)
    z = (detrended - month_mean) / month_std

    df["kNDVI_LinearTrend"] = trend
    df["kNDVI_Detrended_GlobalMean"] = detrended
    df["kNDVI_StandardizedAnomaly"] = z
    df["kNDVI_StandardizedAnomaly_Roll12"] = (
        pd.Series(z).rolling(ROLLING_WINDOW, center=True, min_periods=6).mean().to_numpy(dtype=float)
    )
    df["NDVI_GlobalMean_Roll12"] = (
        df["NDVI_GlobalMean"].rolling(ROLLING_WINDOW, center=True, min_periods=6).mean().to_numpy(dtype=float)
    )
    df["kNDVI_GlobalMean_Roll12"] = (
        df["kNDVI_GlobalMean"].rolling(ROLLING_WINDOW, center=True, min_periods=6).mean().to_numpy(dtype=float)
    )
    return df


def compute_monthly_climatology(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for month, group in df.groupby("Month", sort=True):
        values = group["kNDVI_Detrended_GlobalMean"].to_numpy(dtype=float)
        rows.append(
            {
                "Month": int(month),
                "Month_Label": pd.Timestamp(year=2001, month=int(month), day=1).strftime("%b"),
                "kNDVI_Climatology_Mean": float(np.nanmean(values)),
                "kNDVI_Climatology_SD": float(np.nanstd(values, ddof=1)),
                "kNDVI_Climatology_Q05": float(np.nanpercentile(values, 5)),
                "kNDVI_Climatology_Q95": float(np.nanpercentile(values, 95)),
                "N_Years": int(np.isfinite(values).sum()),
            }
        )
    return pd.DataFrame(rows)


def summarize(df: pd.DataFrame, climatology: pd.DataFrame) -> pd.DataFrame:
    years = df["Year"].to_numpy(dtype=float)
    kndvi = df["kNDVI_GlobalMean"].to_numpy(dtype=float)
    slope_per_year = float(np.polyfit(years - years.min(), kndvi, 1)[0])
    anomaly = df["kNDVI_StandardizedAnomaly"].to_numpy(dtype=float)
    rows = [
        {"Metric": "Time_start", "Value": pd.to_datetime(df["Date"].min()).strftime("%Y-%m-%d")},
        {"Metric": "Time_end", "Value": pd.to_datetime(df["Date"].max()).strftime("%Y-%m-%d")},
        {"Metric": "N_months", "Value": int(len(df))},
        {"Metric": "Mean_NDVI_global", "Value": float(df["NDVI_GlobalMean"].mean())},
        {"Metric": "Mean_kNDVI_global", "Value": float(df["kNDVI_GlobalMean"].mean())},
        {"Metric": "Min_kNDVI_global", "Value": float(df["kNDVI_GlobalMean"].min())},
        {"Metric": "Max_kNDVI_global", "Value": float(df["kNDVI_GlobalMean"].max())},
        {"Metric": "kNDVI_slope_per_year_global_mean", "Value": slope_per_year},
        {"Metric": "Min_monthly_climatology_SD", "Value": float(climatology["kNDVI_Climatology_SD"].min())},
        {"Metric": "Max_monthly_climatology_SD", "Value": float(climatology["kNDVI_Climatology_SD"].max())},
        {"Metric": "Min_standardized_anomaly", "Value": float(np.nanmin(anomaly))},
        {"Metric": "Max_standardized_anomaly", "Value": float(np.nanmax(anomaly))},
        {"Metric": "Fraction_negative_anomaly", "Value": float(np.nanmean(anomaly < 0))},
        {"Metric": "Min_valid_coverage_of_max", "Value": float(df["ValidCoverageOfMax"].min())},
    ]
    return pd.DataFrame(rows)


def style_time_axis(ax: plt.Axes) -> None:
    ax.grid(axis="y", color="#D9D9D9", linewidth=0.32, alpha=0.72)
    ax.tick_params(axis="both", length=2.4, width=0.42, color="#444444", pad=2)
    ax.xaxis.set_major_locator(mdates.YearLocator(5))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.xaxis.set_minor_locator(mdates.YearLocator(1))
    ax.set_axisbelow(True)


def build_figure() -> plt.Figure:
    configure_style()
    df, climatology, summary = load_global_series()

    df.to_csv(SOURCE_TIMESERIES, index=False)
    climatology.to_csv(SOURCE_CLIMATOLOGY, index=False)
    summary.to_csv(SOURCE_SUMMARY, index=False)

    dates = pd.to_datetime(df["Date"])
    x = mdates.date2num(dates.to_numpy(dtype="datetime64[ns]"))

    fig = plt.figure(figsize=(mm_to_in(183), mm_to_in(122)), dpi=600)
    gs = fig.add_gridspec(
        3,
        1,
        left=0.074,
        right=0.985,
        top=0.935,
        bottom=0.085,
        hspace=0.365,
        height_ratios=[1.0, 0.82, 1.0],
    )
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[1, 0])
    ax_c = fig.add_subplot(gs[2, 0])

    ax_a.plot(x, df["NDVI_GlobalMean"], color=NDVI_COLOR, lw=0.58, alpha=0.30, zorder=1)
    ax_a.plot(x, df["kNDVI_GlobalMean"], color=KNDVI_COLOR, lw=0.65, alpha=0.40, zorder=2)
    ax_a.plot(x, df["NDVI_GlobalMean_Roll12"], color=NDVI_COLOR, lw=1.05, alpha=0.90, zorder=3)
    ax_a.plot(x, df["kNDVI_GlobalMean_Roll12"], color=KNDVI_COLOR, lw=1.15, alpha=0.95, zorder=4)
    panel_title(ax_a, "a", "Global monthly NDVI and kNDVI")
    ax_a.set_ylabel("Global mean index")
    ax_a.set_ylim(0.0, 0.58)
    style_time_axis(ax_a)
    ax_a.legend(
        handles=[
            Line2D([0], [0], color=NDVI_COLOR, lw=1.05, label="NDVI, 12-month mean"),
            Line2D([0], [0], color=KNDVI_COLOR, lw=1.15, label="kNDVI, 12-month mean"),
        ],
        loc="upper right",
        bbox_to_anchor=(0.995, 0.995),
        borderaxespad=0.2,
        fontsize=5.7,
    )

    months = climatology["Month"].to_numpy(dtype=int)
    clim_mean = climatology["kNDVI_Climatology_Mean"].to_numpy(dtype=float)
    clim_q05 = climatology["kNDVI_Climatology_Q05"].to_numpy(dtype=float)
    clim_q95 = climatology["kNDVI_Climatology_Q95"].to_numpy(dtype=float)
    ax_b.fill_between(months, clim_q05, clim_q95, color=KNDVI_LIGHT, alpha=0.78, linewidth=0)
    ax_b.plot(months, clim_mean, color=KNDVI_COLOR, lw=1.35, marker="o", ms=2.2)
    panel_title(ax_b, "b", "Seasonal climatology of detrended kNDVI")
    ax_b.set_ylabel("kNDVI")
    ax_b.set_xlim(1, 12)
    ax_b.set_xticks(months)
    ax_b.set_xticklabels(climatology["Month_Label"])
    ax_b.set_ylim(max(0, clim_q05.min() - 0.012), clim_q95.max() + 0.014)
    ax_b.grid(axis="y", color="#D9D9D9", linewidth=0.32, alpha=0.72)
    ax_b.tick_params(axis="both", length=2.4, width=0.42, color="#444444", pad=2)
    ax_b.set_axisbelow(True)

    anomaly = df["kNDVI_StandardizedAnomaly"].to_numpy(dtype=float)
    anomaly_roll = df["kNDVI_StandardizedAnomaly_Roll12"].to_numpy(dtype=float)
    ax_c.axhline(0, color=ZERO_COLOR, lw=0.50, zorder=1)
    ax_c.fill_between(x, 0, anomaly, where=anomaly < 0, color=NEG_FILL, alpha=0.33, linewidth=0, zorder=2)
    ax_c.fill_between(x, 0, anomaly, where=anomaly > 0, color=POS_FILL, alpha=0.30, linewidth=0, zorder=2)
    ax_c.plot(x, anomaly, color=ANOM_COLOR, lw=0.45, alpha=0.38, zorder=3)
    ax_c.plot(x, anomaly_roll, color=ANOM_COLOR, lw=1.15, alpha=0.95, zorder=4)
    panel_title(ax_c, "c", "Standardized kNDVI anomaly")
    ax_c.set_ylabel("z-score")
    ax_c.set_xlabel("Year")
    ax_c.set_ylim(-6.4, 4.8)
    style_time_axis(ax_c)

    for ax in [ax_a, ax_b, ax_c]:
        for spine in ["left", "bottom"]:
            ax.spines[spine].set_color("#333333")
            ax.spines[spine].set_linewidth(0.45)
    for ax in [ax_a, ax_c]:
        ax.set_xlim(x.min(), x.max())
        ax.xaxis_date()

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
    print(f"Saved {SOURCE_CLIMATOLOGY}")
    print(f"Saved {SOURCE_SUMMARY}")


if __name__ == "__main__":
    main()
