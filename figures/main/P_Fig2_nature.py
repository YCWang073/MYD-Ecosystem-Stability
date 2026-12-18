"""
Figure 2: 1981-2022 monthly-scale MYD event catalogue.

Panel order follows the manuscript design:
  a. Global cumulative monthly MYD exposure
  b. Top 10 MYD event timeline
  c. Monthly MYD vs Chen-style annual MYD comparison
  d. Top 10 MYD event spatial footprints
"""

from __future__ import annotations

from pathlib import Path
import warnings

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib as mpl

mpl.use("Agg")

import matplotlib.colors as mcolors
import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr
from matplotlib.colors import BoundaryNorm, LinearSegmentedColormap, ListedColormap
from matplotlib.patches import Rectangle


warnings.filterwarnings("ignore", category=UserWarning)


ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "res" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

MYD_ID_NC = ROOT / "res" / "MYD_Event.nc"
MYD_ID_VAR = "event_id"
EVENT_ATTR_CSV = ROOT / "res" / "MYD_Event_Attr.csv"
COMPARE_CSV = ROOT / "res" / "MYDs" / "MYD_compare" / "candidate_summary_all.csv"

OUT_BASE = OUT_DIR / "Figure2_1981_2022_monthly_MYD_Nature"
SOURCE_TOP10 = OUT_DIR / "Figure2_1981_2022_monthly_MYD_top10_events.csv"
SOURCE_COMPARE = OUT_DIR / "Figure2_1981_2022_monthly_MYD_comparison_matrix.csv"

START_YEAR = 1981
END_YEAR = 2022
TOP_RANK_COL = "I_sum_abs"
N_TOP = 10
SELECTED_SCHEME = "dur13_gap2"

COMPARISON_METRICS = [
    ("global_F1", "F1"),
    ("area_ts_pearson_r", "Area\nr"),
    ("best_match_IoU_mean", "Best\nIoU"),
    ("closeness_score", "Closeness"),
]

RANK_COLORS = [
    "#4f78a8",
    "#d9904d",
    "#6fa36b",
    "#bf6b6b",
    "#8a78a8",
    "#9a7a5d",
    "#c7839f",
    "#7f7f7f",
    "#a99a4b",
    "#5c9ea6",
]

EXPOSURE_CMAP = LinearSegmentedColormap.from_list(
    "myd_exposure",
    ["#fff9ed", "#f8ddb1", "#eda365", "#c65d4b", "#6d1f3b"],
)


def mm_to_in(value: float) -> float:
    return value / 25.4


def configure_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "font.size": 6.5,
            "axes.titlesize": 7.0,
            "axes.labelsize": 6.5,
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


def infer_coord_names(ds: xr.Dataset) -> tuple[str, str, str]:
    lat_candidates = ["lat", "latitude", "y", "Lat", "Latitude"]
    lon_candidates = ["lon", "longitude", "x", "Lon", "Longitude"]
    time_candidates = ["time", "Time", "month", "date"]

    lat_name = next((c for c in lat_candidates if c in ds.coords or c in ds.dims), None)
    lon_name = next((c for c in lon_candidates if c in ds.coords or c in ds.dims), None)
    time_name = next((c for c in time_candidates if c in ds.coords or c in ds.dims), None)

    if lat_name is None or lon_name is None or time_name is None:
        raise ValueError(
            "Cannot infer lat/lon/time names. "
            f"coords={list(ds.coords)}, dims={list(ds.dims)}"
        )
    return lat_name, lon_name, time_name


def convert_lon_if_needed(da: xr.DataArray, lon_name: str) -> xr.DataArray:
    lon = da[lon_name]
    if float(lon.min()) >= 0 and float(lon.max()) > 180:
        new_lon = ((lon + 180) % 360) - 180
        da = da.assign_coords({lon_name: new_lon}).sortby(lon_name)
    return da


def standardize_event_table(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    if "Event_ID" not in df.columns:
        raise ValueError("Event table must contain Event_ID.")

    start_col = next(
        (c for c in ["Start_Time", "Event_Start_Date_Global", "start_time", "Start_Date"] if c in df.columns),
        None,
    )
    end_col = next(
        (c for c in ["End_Time", "Event_End_Date_Global", "end_time", "End_Date"] if c in df.columns),
        None,
    )
    peak_col = next((c for c in ["Peak_Time", "peak_time", "Peak_Date"] if c in df.columns), None)

    if start_col is None or end_col is None:
        raise ValueError(f"Cannot find start/end date columns in {df.columns.tolist()}.")

    df["Start_Date"] = pd.to_datetime(df[start_col])
    df["End_Date"] = pd.to_datetime(df[end_col])
    df["Peak_Date"] = pd.to_datetime(df[peak_col]) if peak_col else pd.NaT

    if "Duration_Months" not in df.columns:
        df["Duration_Months"] = (
            (df["End_Date"].dt.year - df["Start_Date"].dt.year) * 12
            + (df["End_Date"].dt.month - df["Start_Date"].dt.month)
            + 1
        )

    if "Dose_Total" not in df.columns and "I_sum_abs" in df.columns:
        df["Dose_Total"] = np.log1p(pd.to_numeric(df["I_sum_abs"], errors="coerce"))

    for col in ["Max_Area_km2", "I_mean_abs", "I_max_abs", "I_sum_abs", "Volume_Voxels"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    return df


def load_data() -> tuple[xr.DataArray, str, str, str, pd.DataFrame, pd.DataFrame]:
    ds = xr.open_dataset(MYD_ID_NC)
    lat_name, lon_name, time_name = infer_coord_names(ds)

    if MYD_ID_VAR not in ds:
        raise ValueError(f"{MYD_ID_VAR} not found. Available variables: {list(ds.data_vars)}")

    myd = ds[MYD_ID_VAR].astype("float32").load()
    myd = convert_lon_if_needed(myd, lon_name)
    ds.close()

    events = standardize_event_table(pd.read_csv(EVENT_ATTR_CSV))
    events = events[
        (events["Start_Date"].dt.year <= END_YEAR)
        & (events["End_Date"].dt.year >= START_YEAR)
    ].copy()

    compare = pd.read_csv(COMPARE_CSV)
    compare = compare.dropna(subset=["candidate"]).copy()
    for metric, _ in COMPARISON_METRICS:
        compare[metric] = pd.to_numeric(compare[metric], errors="coerce")
    compare = compare.sort_values("closeness_score", ascending=False)

    return myd, lat_name, lon_name, time_name, events, compare


def get_top_events(events: pd.DataFrame) -> pd.DataFrame:
    if TOP_RANK_COL not in events.columns:
        raise ValueError(f"{TOP_RANK_COL} is not in event table.")

    top = events.dropna(subset=[TOP_RANK_COL, "Start_Date", "End_Date"]).copy()
    top = top.sort_values(TOP_RANK_COL, ascending=False).head(N_TOP).copy()
    top["Rank"] = np.arange(1, len(top) + 1)
    top["Rank_Color"] = [RANK_COLORS[i] for i in range(len(top))]
    return top


def compute_cumulative_exposure(myd: xr.DataArray, time_name: str) -> xr.DataArray:
    exposure = xr.where(np.isfinite(myd) & (myd > 0), 1, 0).sum(dim=time_name)
    return exposure.astype("float32")


def compute_event_duration_years(
    myd: xr.DataArray, event_id: int, time_name: str
) -> xr.DataArray:
    dur = (myd == float(event_id)).sum(dim=time_name).astype("float32") / 12.0
    return dur.where(dur > 0)


def mix_with_white(color: str, frac: float) -> tuple[float, float, float]:
    rgb = np.array(mcolors.to_rgb(color))
    return tuple((1.0 - frac) * rgb + frac * np.array([1.0, 1.0, 1.0]))


def event_cmap_and_norm(base_color: str) -> tuple[ListedColormap, BoundaryNorm, np.ndarray]:
    bounds = np.array([0, 2, 4, 6, 8, 10, 12, 1.0e6], dtype=float)
    colors = [mix_with_white(base_color, frac) for frac in np.linspace(0.86, 0.04, len(bounds) - 1)]
    cmap = ListedColormap(colors)
    norm = BoundaryNorm(bounds, cmap.N, clip=True)
    return cmap, norm, bounds


def plot_world_base(ax, extent=None, draw_labels=True) -> None:
    if extent is None:
        ax.set_global()
    else:
        ax.set_extent(extent, crs=ccrs.PlateCarree())
    ax.add_feature(cfeature.OCEAN, facecolor="#f7f7f7", zorder=0)
    ax.add_feature(cfeature.LAND, facecolor="#ffffff", edgecolor="none", zorder=0)
    ax.coastlines(linewidth=0.35, color="0.22", zorder=3)
    ax.add_feature(cfeature.BORDERS, linewidth=0.14, edgecolor="0.50", alpha=0.55, zorder=3)
    gl = ax.gridlines(
        draw_labels=draw_labels,
        linewidth=0.18,
        color="0.76",
        alpha=0.42,
        linestyle="--",
    )
    gl.top_labels = False
    gl.right_labels = False
    if draw_labels:
        gl.xlabel_style = {"size": 5.4}
        gl.ylabel_style = {"size": 5.4}


def panel_title(ax, label: str, title: str, y: float = 1.02) -> None:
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
        0.038,
        y,
        title,
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=7.0,
        fontweight="bold",
        color="black",
    )


def duration_extent(
    dur_map: xr.DataArray,
    lat_name: str,
    lon_name: str,
    pad_lon: float = 8,
    pad_lat: float = 5,
    min_span_lon: float = 35,
    min_span_lat: float = 20,
) -> tuple[float, float, float, float]:
    arr = dur_map.values
    yy, xx = np.where(np.isfinite(arr) & (arr > 0))
    if len(yy) == 0:
        return (-180, 180, -60, 85)

    lat_vals = dur_map[lat_name].values
    lon_vals = dur_map[lon_name].values
    lat_sel = lat_vals[yy]
    lon_sel = lon_vals[xx]

    lat_min = float(np.nanmin(lat_sel) - pad_lat)
    lat_max = float(np.nanmax(lat_sel) + pad_lat)
    lon_min = float(np.nanmin(lon_sel) - pad_lon)
    lon_max = float(np.nanmax(lon_sel) + pad_lon)

    if lat_max - lat_min < min_span_lat:
        mid = (lat_max + lat_min) / 2.0
        lat_min = mid - min_span_lat / 2.0
        lat_max = mid + min_span_lat / 2.0
    if lon_max - lon_min < min_span_lon:
        mid = (lon_max + lon_min) / 2.0
        lon_min = mid - min_span_lon / 2.0
        lon_max = mid + min_span_lon / 2.0

    return (
        max(-180, lon_min),
        min(180, lon_max),
        max(-60, lat_min),
        min(85, lat_max),
    )


def weighted_centroid(
    dur_map: xr.DataArray, lat_name: str, lon_name: str
) -> tuple[float, float]:
    arr = dur_map.values
    yy, xx = np.where(np.isfinite(arr) & (arr > 0))
    if len(yy) == 0:
        return 0.0, 0.0

    lat_vals = dur_map[lat_name].values
    lon_vals = dur_map[lon_name].values
    weights = arr[yy, xx]
    wsum = float(np.nansum(weights))
    if not np.isfinite(wsum) or wsum <= 0:
        return float(np.nanmean(lon_vals[xx])), float(np.nanmean(lat_vals[yy]))

    lat_c = float(np.nansum(lat_vals[yy] * weights) / wsum)
    lon_c = float(np.nansum(lon_vals[xx] * weights) / wsum)
    return lon_c, lat_c


def draw_panel_a(fig, spec, exposure, lat_name: str, lon_name: str) -> None:
    ax = fig.add_subplot(spec, projection=ccrs.Robinson())
    plot_world_base(ax, extent=[-180, 180, -60, 80], draw_labels=True)

    exposure_plot = exposure.where(exposure > 0)
    vmax = float(np.nanpercentile(exposure_plot.values, 98))
    if not np.isfinite(vmax) or vmax <= 0:
        vmax = float(np.nanmax(exposure_plot.values))

    mesh = ax.pcolormesh(
        exposure_plot[lon_name],
        exposure_plot[lat_name],
        exposure_plot,
        transform=ccrs.PlateCarree(),
        cmap=EXPOSURE_CMAP,
        vmin=0,
        vmax=vmax,
        shading="auto",
        rasterized=True,
        zorder=2,
    )
    panel_title(ax, "a", "Global cumulative monthly MYD exposure")
    cb = fig.colorbar(mesh, ax=ax, orientation="vertical", fraction=0.072, pad=0.023, shrink=0.73)
    cb.set_label("Cumulative MYD months, 1981-2022")
    cb.outline.set_linewidth(0.35)


def draw_panel_b(fig, spec, top_events: pd.DataFrame) -> None:
    ax = fig.add_subplot(spec)
    plot_df = top_events.sort_values("Rank").copy()
    y = np.arange(len(plot_df))
    x_right = mdates.date2num(pd.Timestamp(f"{END_YEAR}-12-31"))

    for i, row in enumerate(plot_df.itertuples(index=False)):
        rank = int(row.Rank)
        color = RANK_COLORS[rank - 1]
        start = mdates.date2num(row.Start_Date)
        end = mdates.date2num(row.End_Date)
        width = end - start
        ax.barh(i, width, left=start, height=0.62, color=color, edgecolor="0.22", linewidth=0.35)

        if pd.notna(row.Peak_Date):
            peak = mdates.date2num(row.Peak_Date)
            ax.plot(peak, i, marker="o", ms=2.2, color="black", zorder=4)

        label_inside = end > x_right - 1200
        label_x = end - 120 if label_inside else end + 120
        ax.text(
            label_x,
            i,
            f"{int(row.Duration_Months)} mo",
            ha="right" if label_inside else "left",
            va="center",
            fontsize=5.8,
            color="white" if label_inside else "0.20",
            fontweight="bold" if label_inside else "normal",
        )

    ax.set_yticks(y)
    ax.set_yticklabels([f"#{int(r.Rank)}" for r in plot_df.itertuples(index=False)])
    ax.invert_yaxis()
    ax.set_xlim(pd.Timestamp(f"{START_YEAR}-01-01"), pd.Timestamp(f"{END_YEAR}-12-31"))
    ax.xaxis.set_major_locator(mdates.YearLocator(base=10))
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    ax.set_xlabel("Year")
    ax.grid(axis="x", linestyle="--", linewidth=0.28, color="0.78")
    panel_title(ax, "b", "Top 10 MYD event timelines")


def draw_duration_rank_legend(
    ax,
    top_events: pd.DataFrame,
    bounds: np.ndarray,
) -> None:
    display_bounds = np.array([0, 2, 4, 6, 8, 10, 12, 14], dtype=float)
    ax.set_xlim(display_bounds[0], display_bounds[-1])
    ax.set_ylim(0.5, N_TOP + 0.5)
    ax.invert_yaxis()

    for row in top_events.sort_values("Rank").itertuples(index=False):
        rank = int(row.Rank)
        cmap, norm, _ = event_cmap_and_norm(RANK_COLORS[rank - 1])
        for idx, (left, right) in enumerate(zip(display_bounds[:-1], display_bounds[1:])):
            color = cmap(idx)
            ax.add_patch(
                Rectangle(
                    (left, rank - 0.38),
                    right - left,
                    0.76,
                    facecolor=color,
                    edgecolor="white",
                    linewidth=0.22,
                )
            )

    ax.set_yticks(np.arange(1, N_TOP + 1))
    ax.set_yticklabels([f"#{i}" for i in range(1, N_TOP + 1)], fontsize=4.7)
    ax.set_xticks(display_bounds)
    ax.set_xticklabels(["0", "2", "4", "6", "8", "10", "12", ">=12"], fontsize=4.5)
    ax.set_xlabel("")
    ax.set_ylabel("Rank", fontsize=5.0, labelpad=1.0)
    ax.tick_params(length=1.6, width=0.35, pad=1.0)
    ax.set_title("Duration key (yr; 2-yr bins)", loc="left", fontsize=5.4, fontweight="bold", pad=0.8)
    for spine in ax.spines.values():
        spine.set_linewidth(0.35)


def draw_panel_c(
    fig,
    spec,
    myd: xr.DataArray,
    top_events: pd.DataFrame,
    lat_name: str,
    lon_name: str,
    time_name: str,
) -> None:
    grid = spec.subgridspec(
        4,
        12,
        height_ratios=[0.04, 0.96, 0.41, 0.96],
        hspace=-0.30,
        wspace=0.08,
    )

    event_maps: dict[int, xr.DataArray] = {}
    event_cmaps: dict[int, ListedColormap] = {}
    event_norms: dict[int, BoundaryNorm] = {}
    centroids: dict[int, tuple[float, float]] = {}
    duration_bounds = None

    for row in top_events.sort_values("Rank").itertuples(index=False):
        eid = int(row.Event_ID)
        rank = int(row.Rank)
        dur_map = compute_event_duration_years(myd, eid, time_name)
        cmap, norm, bounds = event_cmap_and_norm(RANK_COLORS[rank - 1])
        event_maps[eid] = dur_map
        event_cmaps[eid] = cmap
        event_norms[eid] = norm
        centroids[eid] = weighted_centroid(dur_map, lat_name, lon_name)
        duration_bounds = bounds

    title_ax = fig.add_subplot(grid[0, 0:4])
    title_ax.axis("off")
    title_ax.text(0.0, -2.0, "d", ha="left", va="center", fontsize=8.0, fontweight="bold")
    title_ax.text(
        0.06,
        -2.0,
        "Spatial footprints of Top 10 MYD events",
        ha="left",
        va="center",
        fontsize=7.0,
        fontweight="bold",
        linespacing=1.0,
    )

    ax_main = fig.add_subplot(grid[2, 3:9], projection=ccrs.Robinson())
    pos = ax_main.get_position()
    ax_main.set_position([pos.x0 - 0.165, pos.y0 - 0.040, pos.width*1.7, pos.height*1.7])
    plot_world_base(ax_main, draw_labels=False)

    for row in top_events.sort_values("Rank", ascending=False).itertuples(index=False):
        eid = int(row.Event_ID)
        ax_main.pcolormesh(
            event_maps[eid][lon_name],
            event_maps[eid][lat_name],
            event_maps[eid],
            transform=ccrs.PlateCarree(),
            cmap=event_cmaps[eid],
            norm=event_norms[eid],
            shading="auto",
            rasterized=True,
            zorder=2,
        )

    for row in top_events.sort_values("Rank").itertuples(index=False):
        eid = int(row.Event_ID)
        rank = int(row.Rank)
        lon_c, lat_c = centroids[eid]
        ax_main.text(
            lon_c,
            lat_c,
            str(rank),
            transform=ccrs.PlateCarree(),
            ha="center",
            va="center",
            fontsize=2.5,
            fontweight="bold",
            color="black",
            bbox=dict(boxstyle="circle,pad=0.10", fc="white", ec=RANK_COLORS[rank - 1], lw=0.5),
            zorder=5,
        )

    ax_main.text(
        0.5,
        -0.028,
        "Darker shades indicate longer local event duration.",
        transform=ax_main.transAxes,
        ha="center",
        va="top",
        fontsize=5.4,
        color="0.35",
    )

    small_pos = {
        1: (1, slice(0, 3)),
        2: (1, slice(3, 6)),
        3: (1, slice(6, 9)),
        4: (1, slice(9, 12)),
        5: (2, slice(0, 3)),
        6: (2, slice(9, 12)),
        7: (3, slice(0, 3)),
        8: (3, slice(3, 6)),
        9: (3, slice(6, 9)),
        10: (3, slice(9, 12)),
    }

    legend_ax = fig.add_subplot(grid[2, 7:9])
    draw_duration_rank_legend(legend_ax, top_events, duration_bounds)

    for row in top_events.sort_values("Rank").itertuples(index=False):
        rank = int(row.Rank)
        eid = int(row.Event_ID)
        rr, cc = small_pos[rank]
        ax = fig.add_subplot(grid[rr, cc], projection=ccrs.PlateCarree())
        extent = duration_extent(event_maps[eid], lat_name, lon_name)
        plot_world_base(ax, extent=extent, draw_labels=False)
        ax.pcolormesh(
            event_maps[eid][lon_name],
            event_maps[eid][lat_name],
            event_maps[eid],
            transform=ccrs.PlateCarree(),
            cmap=event_cmaps[eid],
            norm=event_norms[eid],
            shading="auto",
            rasterized=True,
            zorder=2,
        )
        for spine in ax.spines.values():
            spine.set_edgecolor(RANK_COLORS[rank - 1])
            spine.set_linewidth(0.7)

        ax.set_title(f"#{rank}  ID {eid}", loc="left", fontsize=5.9, fontweight="bold", pad=1.5)
        ax.text(
            0.02,
            0.02,
            f"{row.Start_Date.year}-{row.End_Date.year} | {int(row.Duration_Months)} mo",
            transform=ax.transAxes,
            ha="left",
            va="bottom",
            fontsize=4.9,
            bbox=dict(
                boxstyle="round,pad=0.14",
                fc="white",
                ec=RANK_COLORS[rank - 1],
                lw=0.55,
                alpha=0.92,
            ),
        )


def draw_panel_d(fig, spec, compare: pd.DataFrame) -> None:
    ax = fig.add_subplot(spec)
    metrics = [m for m, _ in COMPARISON_METRICS]
    metric_labels = [lab for _, lab in COMPARISON_METRICS]
    compare = compare.dropna(subset=metrics, how="all").copy()
    candidates = compare["candidate"].astype(str).tolist()
    candidate_labels = [c.replace("_", "\n") for c in candidates]
    if SELECTED_SCHEME not in candidates and candidates:
        selected = candidates[0]
    else:
        selected = SELECTED_SCHEME

    mat = compare.set_index("candidate")[metrics].to_numpy(dtype=float)
    rows, cols = mat.shape
    col_step = 0.46
    x_positions = np.arange(cols, dtype=float) * col_step
    xvals, yvals, values = [], [], []
    for i in range(rows):
        for j in range(cols):
            xvals.append(x_positions[j])
            yvals.append(i)
            values.append(mat[i, j])
    xvals = np.array(xvals)
    yvals = np.array(yvals)
    values = np.array(values)

    sizes = 36 + 235 * np.clip(values, 0, 1)
    scatter = ax.scatter(
        xvals,
        yvals,
        s=sizes,
        c=values,
        cmap="YlGnBu",
        vmin=0,
        vmax=1,
        edgecolor="0.10",
        linewidth=0.35,
        zorder=3,
    )

    for i in range(rows):
        for j in range(cols):
            value = mat[i, j]
            if not np.isfinite(value):
                continue
            ax.text(
                x_positions[j],
                i,
                f"{value:.2f}",
                ha="center",
                va="center",
                fontsize=5.7,
                fontweight="bold" if value >= 0.75 else "normal",
                color="white" if value >= 0.74 else "black",
                zorder=4,
            )

    for x in np.r_[x_positions - col_step / 2.0, x_positions[-1] + col_step / 2.0]:
        ax.axvline(x, color="0.88", lw=0.45, zorder=0)
    for y in np.arange(-0.5, rows, 1.0):
        ax.axhline(y, color="0.88", lw=0.45, zorder=0)

    if selected in candidates:
        selected_idx = candidates.index(selected)
        ax.add_patch(
            Rectangle(
                (x_positions[0] - col_step / 2.0 + 0.03, selected_idx - 0.42),
                (x_positions[-1] - x_positions[0]) + col_step - 0.06,
                0.84,
                fill=False,
                edgecolor="black",
                linewidth=0.9,
                zorder=5,
            )
        )

    ax.set_xticks(x_positions)
    ax.set_xticklabels(metric_labels)
    ax.set_yticks(np.arange(rows))
    ax.set_yticklabels(candidate_labels)
    for tick, candidate in zip(ax.get_yticklabels(), candidates):
        if candidate == selected:
            tick.set_fontweight("bold")
    n_x = x_positions[-1] + 0.52
    ax.set_xlim(x_positions[0] - 0.46, n_x + 0.38)
    ax.set_ylim(rows - 0.5, -0.5)

    annual_n = compare["annual_n_events"].iloc[0] if "annual_n_events" in compare else np.nan
    ax.text(
        n_x,
        6.30,
        "n\nM/A",
        ha="left",
        va="bottom",
        fontsize=5.0,
        fontweight="bold",
    )
    for i, row in enumerate(compare.itertuples(index=False)):
        monthly_n = getattr(row, "monthly_dec_n_events", np.nan)
        annual = getattr(row, "annual_n_events", annual_n)
        if np.isfinite(monthly_n) and np.isfinite(annual):
            ax.text(n_x, i, f"{int(monthly_n)}/{int(annual)}", ha="left", va="center", fontsize=4.8)

    panel_title(ax, "c", "Monthly vs annual MYD comparison", y=1.03)
    cb = fig.colorbar(scatter, ax=ax, orientation="vertical", fraction=0.099, pad=0.014, aspect=17)
    cb.set_label("Metric value", labelpad=1.0)
    cb.ax.tick_params(labelsize=5.2, length=1.5, width=0.35)
    cb.outline.set_linewidth(0.35)


def export_source_tables(top_events: pd.DataFrame, compare: pd.DataFrame) -> None:
    top_cols = [
        "Rank",
        "Event_ID",
        "Start_Date",
        "End_Date",
        "Peak_Date",
        "Duration_Months",
        "Max_Area_km2",
        "I_mean_abs",
        "I_max_abs",
        "I_sum_abs",
        "Volume_Voxels",
        "Global_Centroid_Lat",
        "Global_Centroid_Lon",
    ]
    top_events[[c for c in top_cols if c in top_events.columns]].to_csv(SOURCE_TOP10, index=False)

    compare_cols = [
        "candidate",
        "annual_n_events",
        "monthly_native_n_events",
        "monthly_dec_n_events",
        "global_IoU",
        "global_precision",
        "global_recall",
        "global_F1",
        "area_ts_pearson_r",
        "best_match_IoU_mean",
        "closeness_score",
        "area_time_relative_bias",
    ]
    compare[[c for c in compare_cols if c in compare.columns]].to_csv(SOURCE_COMPARE, index=False)


def build_figure() -> plt.Figure:
    configure_style()
    myd, lat_name, lon_name, time_name, events, compare = load_data()
    top_events = get_top_events(events)
    exposure = compute_cumulative_exposure(myd, time_name)
    export_source_tables(top_events, compare)

    fig = plt.figure(figsize=(mm_to_in(183), mm_to_in(282)), dpi=600)
    outer = fig.add_gridspec(
        nrows=3,
        ncols=2,
        width_ratios=[1.35, 0.65],
        height_ratios=[2.05, 0.95, 3.10],
        left=0.060,
        right=0.975,
        top=0.999,
        bottom=0.001,
        hspace=0.010,
        wspace=0.120,
    )

    draw_panel_a(fig, outer[0, :], exposure, lat_name, lon_name)
    draw_panel_b(fig, outer[1, 0], top_events)
    draw_panel_d(fig, outer[1, 1], compare)
    draw_panel_c(fig, outer[2, :], myd, top_events, lat_name, lon_name, time_name)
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
    print(f"Saved {SOURCE_TOP10}")
    print(f"Saved {SOURCE_COMPARE}")


if __name__ == "__main__":
    main()
