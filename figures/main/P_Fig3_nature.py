"""
Figure 3: Effective ecological MYD events show heterogeneous resistance-
resilience structures.

Panel map:
  a. Event-pixel samples in the Rt-Rs state space
  b. Dominant HH/HL/LH/LL state per grid cell
  c. Overall stability-state composition
"""

from __future__ import annotations

from pathlib import Path
import warnings

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import matplotlib as mpl

mpl.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import BoundaryNorm, LinearSegmentedColormap, ListedColormap
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter


plt.rcParams["font.family"] = "sans-serif"
plt.rcParams["font.sans-serif"] = ["Arial", "DejaVu Sans", "Liberation Sans"]
plt.rcParams["svg.fonttype"] = "none"


warnings.filterwarnings("ignore", category=UserWarning)


ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = ROOT / "res" / "figures"
OUT_DIR.mkdir(parents=True, exist_ok=True)

PIXEL_STABILITY_CSV = (
    ROOT
    / "res"
    / "selected_scheme_runs"
    / "B_lag18_rec0p0_stable3_ecom0p05_mindur6_pixel_stability.csv"
)
EVENT_QUADRANT_CSV = (
    ROOT
    / "res"
    / "selected_scheme_runs"
    / "B_lag18_rec0p0_stable3_ecom0p05_mindur6_event_level_global_quadrant.csv"
)

OUT_BASE = OUT_DIR / "Figure3_effective_MYD_stability_structure_Nature"
SOURCE_A = OUT_DIR / "Figure3_panelA_state_samples.csv"
SOURCE_B = OUT_DIR / "Figure3_panelB_spatial_dominant_state.csv"
SOURCE_C = OUT_DIR / "Figure3_panelC_state_composition.csv"

STATE_ORDER = ["HH", "HL", "LH", "LL"]
STATE_LABELS = {
    "HH": "High resistance\nHigh resilience",
    "HL": "High resistance\nLow resilience",
    "LH": "Low resistance\nHigh resilience",
    "LL": "Low resistance\nLow resilience",
}
STATE_SHORT_LABELS = {
    "HH": "High R_t\nHigh R_s",
    "HL": "High R_t\nLow R_s",
    "LH": "Low R_t\nHigh R_s",
    "LL": "Low R_t\nLow R_s",
}
STATE_COLORS = {
    "HH": "#2F7D5B",
    "HL": "#4F78A8",
    "LH": "#D59A3A",
    "LL": "#B64B4B",
}
STATE_TO_CODE = {state: i for i, state in enumerate(STATE_ORDER)}
CODE_TO_STATE = {i: state for state, i in STATE_TO_CODE.items()}
RT_LOG_FLOOR = 1.0
MAP_BIN_DEGREES = 2.0
MAP_MIN_SAMPLES = 2
DENSITY_CMAP = LinearSegmentedColormap.from_list(
    "sample_density_charcoal",
    ["#f2f2f2", "#b9b9b9", "#5d5d5d", "#151515"],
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


def as_bool(series: pd.Series) -> pd.Series:
    if pd.api.types.is_bool_dtype(series):
        return series.fillna(False)
    return series.astype(str).str.lower().isin(["true", "1", "yes", "y"])


def require_columns(df: pd.DataFrame, cols: list[str], table_name: str) -> None:
    missing = [col for col in cols if col not in df.columns]
    if missing:
        raise ValueError(f"{table_name} is missing required columns: {missing}")


def state_from_thresholds(
    rt: pd.Series,
    rs: pd.Series,
    rt_threshold: float,
    rs_threshold: float,
) -> pd.Series:
    rt_high = rt >= rt_threshold
    rs_high = rs >= rs_threshold
    state = np.select(
        [rt_high & rs_high, rt_high & ~rs_high, ~rt_high & rs_high, ~rt_high & ~rs_high],
        ["HH", "HL", "LH", "LL"],
        default=np.nan,
    )
    return pd.Series(state, index=rt.index, dtype="object")


def load_state_data() -> tuple[pd.DataFrame, pd.DataFrame, float, float]:
    pixel = pd.read_csv(PIXEL_STABILITY_CSV)
    event = pd.read_csv(EVENT_QUADRANT_CSV)

    require_columns(
        pixel,
        [
            "Event_ID",
            "Lat",
            "Lon",
            "Rt_Resistance",
            "Rs_Resilience_for_state",
            "For_State_Analysis",
        ],
        "Pixel-level stability table",
    )
    require_columns(
        event,
        [
            "Rt_GlobalThreshold",
            "Rs_GlobalThreshold",
            "HH_Ratio_w",
            "HL_Ratio_w",
            "LH_Ratio_w",
            "LL_Ratio_w",
        ],
        "Event-level quadrant table",
    )

    rt_threshold = float(event["Rt_GlobalThreshold"].dropna().iloc[0])
    rs_threshold = float(event["Rs_GlobalThreshold"].dropna().iloc[0])

    pixel = pixel.copy()
    pixel["For_State_Analysis"] = as_bool(pixel["For_State_Analysis"])
    for col in ["Lat", "Lon", "Rt_Resistance", "Rs_Resilience_for_state"]:
        pixel[col] = pd.to_numeric(pixel[col], errors="coerce")

    state_samples = pixel[
        pixel["For_State_Analysis"]
        & np.isfinite(pixel["Rt_Resistance"])
        & np.isfinite(pixel["Rs_Resilience_for_state"])
        & (pixel["Rt_Resistance"] >= 0)
        & (pixel["Rs_Resilience_for_state"] > 0)
    ].copy()

    state_samples["State"] = state_from_thresholds(
        state_samples["Rt_Resistance"],
        state_samples["Rs_Resilience_for_state"],
        rt_threshold,
        rs_threshold,
    )
    state_samples["AreaWeight"] = np.cos(np.deg2rad(state_samples["Lat"].clip(-89.9, 89.9)))
    state_samples["AreaWeight"] = state_samples["AreaWeight"].clip(lower=0)
    state_samples["StateCode"] = state_samples["State"].map(STATE_TO_CODE)
    state_samples["Rt_Resistance_plot"] = state_samples["Rt_Resistance"].clip(lower=RT_LOG_FLOOR)

    event = event.copy()
    for col in ["HH_Ratio_w", "HL_Ratio_w", "LH_Ratio_w", "LL_Ratio_w", "AreaWeight_Sum"]:
        if col in event:
            event[col] = pd.to_numeric(event[col], errors="coerce")

    return state_samples, event, rt_threshold, rs_threshold


def spatial_dominant_state(
    state_samples: pd.DataFrame,
    bin_degrees: float = MAP_BIN_DEGREES,
    min_samples: int = MAP_MIN_SAMPLES,
) -> tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray]:
    lon_edges = np.arange(-180.0, 180.0 + bin_degrees, bin_degrees)
    lat_edges = np.arange(-60.0, 82.0 + bin_degrees, bin_degrees)

    mapped = state_samples.copy()
    mapped["LonBin"] = np.digitize(mapped["Lon"], lon_edges) - 1
    mapped["LatBin"] = np.digitize(mapped["Lat"], lat_edges) - 1
    mapped = mapped[
        (mapped["LonBin"] >= 0)
        & (mapped["LonBin"] < len(lon_edges) - 1)
        & (mapped["LatBin"] >= 0)
        & (mapped["LatBin"] < len(lat_edges) - 1)
    ].copy()

    grouped = (
        mapped.groupby(["LatBin", "LonBin", "State"], observed=True)
        .agg(StateWeight=("AreaWeight", "sum"), N_StateSamples=("State", "size"))
        .reset_index()
    )
    grouped["StateOrder"] = grouped["State"].map(STATE_TO_CODE)
    dominant = (
        grouped.sort_values(
            ["LatBin", "LonBin", "StateWeight", "StateOrder"],
            ascending=[True, True, False, True],
        )
        .drop_duplicates(["LatBin", "LonBin"], keep="first")
        .drop(columns="StateOrder")
    )

    totals = (
        mapped.groupby(["LatBin", "LonBin"], observed=True)
        .agg(TotalWeight=("AreaWeight", "sum"), N_TotalSamples=("State", "size"))
        .reset_index()
    )
    dominant = dominant.merge(totals, on=["LatBin", "LonBin"], how="left")
    dominant = dominant[dominant["N_TotalSamples"] >= min_samples].copy()
    dominant["DominantFraction"] = dominant["StateWeight"] / dominant["TotalWeight"]
    dominant["StateCode"] = dominant["State"].map(STATE_TO_CODE)
    dominant["Lat_Center"] = lat_edges[dominant["LatBin"].to_numpy()] + bin_degrees / 2.0
    dominant["Lon_Center"] = lon_edges[dominant["LonBin"].to_numpy()] + bin_degrees / 2.0
    dominant["Bin_Degrees"] = bin_degrees

    grid = np.full((len(lat_edges) - 1, len(lon_edges) - 1), np.nan, dtype=float)
    for row in dominant.itertuples(index=False):
        grid[int(row.LatBin), int(row.LonBin)] = float(row.StateCode)

    return dominant, lat_edges, lon_edges, grid


def compute_composition(state_samples: pd.DataFrame, event: pd.DataFrame) -> pd.DataFrame:
    sample_weight = (
        state_samples.groupby("State", observed=True)["AreaWeight"]
        .sum()
        .reindex(STATE_ORDER)
        .fillna(0.0)
    )
    sample_props = sample_weight / sample_weight.sum()

    event_mean_props = pd.Series(
        {
            "HH": event["HH_Ratio_w"].mean(),
            "HL": event["HL_Ratio_w"].mean(),
            "LH": event["LH_Ratio_w"].mean(),
            "LL": event["LL_Ratio_w"].mean(),
        }
    ).reindex(STATE_ORDER)
    event_mean_props = event_mean_props / event_mean_props.sum()

    composition = pd.DataFrame(
        [
            {
                "Summary": "Event-pixel area-weighted",
                "N": len(state_samples),
                **sample_props.to_dict(),
            },
            {
                "Summary": "Equal-event mean",
                "N": len(event),
                **event_mean_props.to_dict(),
            },
        ]
    )
    return composition


def panel_title(ax, label: str, title: str, y: float = 1.015) -> None:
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
        0.040,
        y,
        title,
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=7.0,
        fontweight="bold",
        color="black",
    )


def plot_world_base(ax) -> None:
    ax.set_global()
    ax.add_feature(cfeature.OCEAN, facecolor="#f7f7f7", zorder=0)
    ax.add_feature(cfeature.LAND, facecolor="#ffffff", edgecolor="none", zorder=0)
    ax.coastlines(linewidth=0.32, color="0.25", zorder=3)
    ax.add_feature(cfeature.BORDERS, linewidth=0.12, edgecolor="0.55", alpha=0.55, zorder=3)
    gl = ax.gridlines(
        draw_labels=False,
        linewidth=0.16,
        color="0.76",
        alpha=0.42,
        linestyle="--",
    )
    gl.top_labels = False
    gl.right_labels = False


def fmt_plain_log_tick(value: float, _pos: int) -> str:
    if value >= 1:
        return f"{value:g}"
    return f"{value:.3g}"


def add_state_background(
    ax,
    xlim_log: tuple[float, float],
    ylim_log: tuple[float, float],
    rt_threshold_log: float,
    rs_threshold_log: float,
) -> None:
    x0, x1 = xlim_log
    y0, y1 = ylim_log
    rects = [
        ("LL", x0, rt_threshold_log, y0, rs_threshold_log),
        ("LH", x0, rt_threshold_log, rs_threshold_log, y1),
        ("HL", rt_threshold_log, x1, y0, rs_threshold_log),
        ("HH", rt_threshold_log, x1, rs_threshold_log, y1),
    ]
    for state, xmin, xmax, ymin, ymax in rects:
        ax.fill_between(
            [xmin, xmax],
            ymin,
            ymax,
            color=STATE_COLORS[state],
            alpha=0.105,
            linewidth=0,
            zorder=0,
        )


def draw_panel_a(
    ax,
    state_samples: pd.DataFrame,
    rt_threshold: float,
    rs_threshold: float,
) -> None:
    xlim = (0.8, 800.0)
    ylim = (7.5e-4, 0.24)
    xlim_log = (np.log10(xlim[0]), np.log10(xlim[1]))
    ylim_log = (np.log10(ylim[0]), np.log10(ylim[1]))
    rt_threshold_log = np.log10(rt_threshold)
    rs_threshold_log = np.log10(rs_threshold)
    add_state_background(ax, xlim_log, ylim_log, rt_threshold_log, rs_threshold_log)

    ax.hexbin(
        np.log10(state_samples["Rt_Resistance_plot"].to_numpy(dtype=float)),
        np.log10(state_samples["Rs_Resilience_for_state"].to_numpy(dtype=float)),
        gridsize=58,
        extent=[xlim_log[0], xlim_log[1], ylim_log[0], ylim_log[1]],
        bins="log",
        mincnt=1,
        cmap=DENSITY_CMAP,
        linewidths=0,
        alpha=0.82,
        rasterized=True,
        zorder=2,
    )

    ax.axvline(rt_threshold_log, color="0.18", lw=0.78, ls="--", zorder=5)
    ax.axhline(rs_threshold_log, color="0.18", lw=0.78, ls="--", zorder=5)
    ax.set_xlim(*xlim_log)
    ax.set_ylim(*ylim_log)
    xticks = np.array([1, 3, 10, 30, 100, 300, 800], dtype=float)
    yticks = np.array([0.001, 0.003, 0.01, 0.03, 0.1], dtype=float)
    ax.set_xticks(np.log10(xticks))
    ax.set_yticks(np.log10(yticks))
    ax.set_xticklabels([fmt_plain_log_tick(v, 0) for v in xticks])
    ax.set_yticklabels([fmt_plain_log_tick(v, 0) for v in yticks])
    ax.set_xlabel(r"Resistance, $R_t=T_1/|Loss|$")
    ax.set_ylabel(r"Resilience, $R_s=|Loss|/T_2$")
    ax.grid(True, which="major", color="0.88", lw=0.35, ls="-", zorder=0)
    ax.text(
        0.030,
        0.885,
        f"log-scaled axes\nmedian Rt={rt_threshold:.1f}\nmedian Rs={rs_threshold:.3g}",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=5.3,
        color="0.22",
        bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="0.76", lw=0.35, alpha=0.90),
        zorder=6,
    )

    quad_positions = {
        "LH": (0.050, 0.970),
        "HH": (0.950, 0.970),
        "LL": (0.050, 0.030),
        "HL": (0.950, 0.030),
    }
    for state, (x, y) in quad_positions.items():
        ax.text(
            x,
            y,
            state,
            transform=ax.transAxes,
            ha="left",
            va="top" if y > 0.5 else "bottom",
            fontsize=7.2,
            color=STATE_COLORS[state],
            fontweight="bold",
        )

    panel_title(ax, "a", "Effective MYD samples in the stability-state space", y=1.018)


def draw_panel_b(
    fig,
    spec,
    spatial_grid: tuple[pd.DataFrame, np.ndarray, np.ndarray, np.ndarray],
) -> None:
    ax = fig.add_subplot(spec, projection=ccrs.Robinson())
    plot_world_base(ax)

    spatial_summary, lat_edges, lon_edges, grid = spatial_grid
    cmap = ListedColormap([STATE_COLORS[state] for state in STATE_ORDER])
    cmap.set_bad((1, 1, 1, 0))
    norm = BoundaryNorm(np.arange(-0.5, len(STATE_ORDER) + 0.5, 1), cmap.N)
    ax.pcolormesh(
        lon_edges,
        lat_edges,
        grid,
        transform=ccrs.PlateCarree(),
        cmap=cmap,
        norm=norm,
        shading="auto",
        rasterized=True,
        zorder=2,
    )

    panel_title(ax, "b", "Spatial imprint of dominant stability states", y=1.015)


def draw_panel_c(ax, composition: pd.DataFrame) -> None:
    y_positions = np.arange(len(composition))[::-1]
    left = np.zeros(len(composition), dtype=float)
    for state in STATE_ORDER:
        values = composition[state].to_numpy(dtype=float)
        ax.barh(
            y_positions,
            values,
            left=left,
            height=0.50,
            color=STATE_COLORS[state],
            edgecolor="white",
            linewidth=0.45,
            label=state,
        )
        for y, x0, value in zip(y_positions, left, values):
            if value >= 0.075:
                ax.text(
                    x0 + value / 2,
                    y,
                    f"{value * 100:.0f}%",
                    ha="center",
                    va="center",
                    fontsize=5.4,
                    color="white",
                    fontweight="bold",
                )
        left += values

    labels = []
    for row in composition.itertuples(index=False):
        if row.Summary == "Event-pixel area-weighted":
            labels.append(f"Event-pixel\nweighted\nn={int(row.N):,}")
        else:
            labels.append(f"Event mean\nn={int(row.N):,}")
    ax.set_yticks(y_positions)
    ax.set_yticklabels(labels)
    ax.set_xlim(0, 1)
    ax.set_xticks([0, 0.25, 0.50, 0.75, 1.0])
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _pos: f"{v * 100:.0f}%"))
    ax.set_xlabel("State proportion")
    ax.grid(axis="x", color="0.88", lw=0.35)
    ax.tick_params(axis="y", length=0)
    panel_title(ax, "c", "Overall state composition", y=1.055)


def add_common_legend(fig: plt.Figure) -> None:
    handles = [
        Patch(facecolor=STATE_COLORS[state], edgecolor="0.25", linewidth=0.25)
        for state in STATE_ORDER
    ]
    labels = [
        r"HH: high $R_t$ / high $R_s$",
        r"HL: high $R_t$ / low $R_s$",
        r"LH: low $R_t$ / high $R_s$",
        r"LL: low $R_t$ / low $R_s$",
    ]
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.535, 0.985),
        ncol=4,
        frameon=False,
        handlelength=0.92,
        columnspacing=1.15,
        handletextpad=0.35,
        fontsize=6.0,
    )


def export_source_data(
    state_samples: pd.DataFrame,
    spatial_summary: pd.DataFrame,
    composition: pd.DataFrame,
) -> None:
    state_samples[
        [
            "Event_ID",
            "Lat",
            "Lon",
            "Rt_Resistance",
            "Rs_Resilience_for_state",
            "State",
            "AreaWeight",
        ]
    ].to_csv(SOURCE_A, index=False)
    spatial_summary[
        [
            "Lat_Center",
            "Lon_Center",
            "LatBin",
            "LonBin",
            "Bin_Degrees",
            "State",
            "StateCode",
            "N_StateSamples",
            "N_TotalSamples",
            "DominantFraction",
            "StateWeight",
            "TotalWeight",
        ]
    ].to_csv(SOURCE_B, index=False)
    composition.to_csv(SOURCE_C, index=False)


def build_figure() -> plt.Figure:
    configure_style()
    state_samples, event, rt_threshold, rs_threshold = load_state_data()
    spatial_summary, lat_edges, lon_edges, spatial_codes = spatial_dominant_state(state_samples)
    spatial_grid = (spatial_summary, lat_edges, lon_edges, spatial_codes)
    composition = compute_composition(state_samples, event)
    export_source_data(state_samples, spatial_summary, composition)

    fig = plt.figure(figsize=(mm_to_in(183), mm_to_in(124)), dpi=600)
    outer = fig.add_gridspec(
        nrows=2,
        ncols=2,
        width_ratios=[1.15, 1.00],
        height_ratios=[1.00, 0.73],
        left=0.075,
        right=0.985,
        top=0.875,
        bottom=0.105,
        hspace=0.245,
        wspace=0.225,
    )

    ax_a = fig.add_subplot(outer[:, 0])
    draw_panel_a(ax_a, state_samples, rt_threshold, rs_threshold)
    draw_panel_b(fig, outer[0, 1], spatial_grid)
    ax_c = fig.add_subplot(outer[1, 1])
    draw_panel_c(ax_c, composition)
    add_common_legend(fig)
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
    print(f"Saved {SOURCE_A}")
    print(f"Saved {SOURCE_B}")
    print(f"Saved {SOURCE_C}")


if __name__ == "__main__":
    main()
