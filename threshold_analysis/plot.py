#%%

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
import xarray as xr
from matplotlib.colors import BoundaryNorm, ListedColormap
from matplotlib.patches import Patch


warnings.filterwarnings("ignore", category=UserWarning)


ROOT = r"E:\MYD_And_ES"
OUT_DIR = ROOT / "res" / "0001"
OUT_DIR.mkdir(parents=True, exist_ok=True)

ARIDITY_MASKS_NC = ROOT / "res" / "aridity_masks.nc"

OUT_BASE = OUT_DIR / "Figure1-1"
SOURCE_GRID = OUT_DIR / "Figure1-1.csv"
SOURCE_SUMMARY = OUT_DIR / "Figure1-1.csv"

ZONE_ORDER = ["Arid_excluded", "Semi_arid", "Humid"]
ZONE_LABELS = {
    "Arid_excluded": "AI < 0.2",
    "Semi_arid": "Semi-arid\n0.2 <= AI < 0.65",
    "Humid": "Humid\nAI >= 0.65",
}
ZONE_CODES = {name: i for i, name in enumerate(ZONE_ORDER)}
ZONE_COLORS = {
    "Arid_excluded": "#D6D2C4",
    "Semi_arid": "#C99256",
    "Humid": "#4F8EA3",
}
LAT_MIN = -60.0
LAT_MAX = 82.0


def mm_to_in(value: float) -> float:
    return value / 25.4


def configure_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans", "sans-serif"],
            "font.size": 6.6,
            "axes.titlesize": 7.0,
            "legend.fontsize": 6.0,
            "axes.linewidth": 0.45,
            "legend.frameon": False,
            "figure.facecolor": "white",
            "savefig.facecolor": "white",
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def edges_from_centers(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    step = float(np.nanmedian(np.diff(values)))
    return np.concatenate([[values[0] - step / 2.0], values[:-1] + step / 2.0, [values[-1] + step / 2.0]])


def panel_title(ax, label: str, title: str, y: float = 1.012) -> None:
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
    ax.set_title(title, fontsize=10.0, fontweight="bold", pad=5)


def plot_world_base(ax) -> None:
    ax.set_extent([-180, 180, LAT_MIN, LAT_MAX], crs=ccrs.PlateCarree())
    ax.spines['geo'].set_visible(False)
    # ax.add_feature(cfeature.OCEAN, facecolor="#F7F7F7", zorder=0)
    ax.add_feature(cfeature.LAND, facecolor="#FFFFFF", edgecolor="none", zorder=0)
    ax.coastlines(linewidth=0.32, color="0.25", zorder=3)
    ax.add_feature(cfeature.BORDERS, linewidth=0.11, edgecolor="0.55", alpha=0.55, zorder=3)
    """ax.gridlines(
        draw_labels=False,
        linewidth=0.15,
        color="0.76",
        alpha=0.36,
        linestyle="--",
    )"""


def load_aridity_grid() -> tuple[np.ndarray, np.ndarray, np.ndarray, pd.DataFrame, pd.DataFrame]:
    ds = xr.open_dataset(ARIDITY_MASKS_NC)
    ai = ds["ai"].astype(float)
    lat = ds["lat"].to_numpy().astype(float)
    lon = ds["lon"].to_numpy().astype(float)

    grid = np.full(ai.shape, np.nan, dtype=float)
    ai_values = ai.to_numpy()
    valid = np.isfinite(ai_values)
    grid[valid & (ai_values < 0.2)] = ZONE_CODES["Arid_excluded"]
    grid[valid & (ai_values >= 0.2) & (ai_values < 0.65)] = ZONE_CODES["Semi_arid"]
    grid[valid & (ai_values >= 0.65)] = ZONE_CODES["Humid"]

    lat2d, lon2d = np.meshgrid(lat, lon, indexing="ij")
    zone_name = np.full(ai_values.shape, None, dtype=object)
    for name, code in ZONE_CODES.items():
        zone_name[grid == code] = name

    source = pd.DataFrame(
        {
            "Lat": lat2d[valid],
            "Lon": lon2d[valid],
            "AI": ai_values[valid],
            "Zone": zone_name[valid],
        }
    )

    area_weight = np.cos(np.deg2rad(source["Lat"].clip(-89.9, 89.9))).clip(lower=0)
    source["AreaWeight"] = area_weight
    summary = (
        source.groupby("Zone", observed=True)
        .agg(
            N_Pixels=("Zone", "size"),
            AreaWeight_Sum=("AreaWeight", "sum"),
            AI_Mean=("AI", "mean"),
            AI_Median=("AI", "median"),
        )
        .reindex(ZONE_ORDER)
        .reset_index()
    )
    summary["AreaWeight_Fraction"] = summary["AreaWeight_Sum"] / summary["AreaWeight_Sum"].sum()
    summary["Label"] = summary["Zone"].map(ZONE_LABELS)

    return lat, lon, grid, source, summary


def add_legend(fig: plt.Figure, summary: pd.DataFrame) -> None:
    handles = []
    for row in summary.itertuples(index=False):
        label = f"{row.Label} ({row.AreaWeight_Fraction * 100:.1f}%)"
        handles.append(Patch(facecolor=ZONE_COLORS[row.Zone], edgecolor="none", label=label))
    fig.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.515, 0.100),
        ncol=3,
        handlelength=1.05,
        columnspacing=1.35,
        handletextpad=0.40,
        fontsize=6.0,
        frameon=False,
    )


def export_source_data(source: pd.DataFrame, summary: pd.DataFrame) -> None:
    source.to_csv(SOURCE_GRID, index=False)
    summary.to_csv(SOURCE_SUMMARY, index=False)


def build_figure() -> plt.Figure:
    configure_style()
    lat, lon, grid, source, summary = load_aridity_grid()
    export_source_data(source, summary)

    lat_edges = edges_from_centers(lat)
    lon_edges = edges_from_centers(lon)
    cmap = ListedColormap([ZONE_COLORS[name] for name in ZONE_ORDER])
    cmap.set_bad((1, 1, 1, 0))
    norm = BoundaryNorm(np.arange(-0.5, len(ZONE_ORDER) + 0.5, 1), cmap.N)

    fig = plt.figure(figsize=(mm_to_in(183), mm_to_in(92)), dpi=600)
    ax = fig.add_axes([0.025, 0.090, 0.950, 0.800], projection=ccrs.Robinson())
    plot_world_base(ax)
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
    # panel_title(ax, "", "Global aridity zones used for moisture-background analyses", y=1.015)
    # add_legend(fig, summary)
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
    print(f"Saved {SOURCE_GRID}")
    print(f"Saved {SOURCE_SUMMARY}")


if __name__ == "__main__":
    main()

#%%

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

plt.rcParams["font.family"] = "Arial"
plt.rcParams["axes.unicode_minus"] = False

fig, ax = plt.subplots(figsize=(8, 8))
ax.set_xlim(-1.15, 1.15)
ax.set_ylim(-1.15, 1.15)
ax.set_aspect("equal")
ax.axis("off")

# dashed axes
arrow_style = "<|-|>"
ax.add_patch(FancyArrowPatch(
    (-1.0, 0), (1.0, 0),
    arrowstyle=arrow_style,
    mutation_scale=28,
    linewidth=2.6,
    linestyle=(0, (5, 4)),
    color="black"
))

ax.add_patch(FancyArrowPatch(
    (0, -1.0), (0, 1.0),
    arrowstyle=arrow_style,
    mutation_scale=28,
    linewidth=2.6,
    linestyle=(0, (5, 4)),
    color="black"
))

def add_square(x, y, title, subtitle, face, edge):
    size = 0.62
    box = FancyBboxPatch(
        (x - size / 2, y - size / 2),
        size, size,
        boxstyle="round,pad=0.025,rounding_size=0.035",
        linewidth=2.6,
        edgecolor=edge,
        facecolor=face
    )
    ax.add_patch(box)

    ax.text(
        x, y + 0.10, title,
        ha="center", va="center",
        fontsize=40, fontweight="bold"
    )

    ax.text(
        x, y - 0.08, subtitle,
        ha="center", va="center",
        fontsize=25.5, fontweight="bold"
    )

# HH 最好：绿色
add_square(
    0.48, 0.48,
    "HH", "High Rt\nHigh Rs",
    face="#d8f0d2", edge="#2f8f46"
)

# LH：蓝绿色，中等偏好
add_square(
    -0.48, 0.48,
    "LH", "Low Rt\nHigh Rs",
    face="#d8ecf0", edge="#3a8793"
)

# HL：橙色，中等偏差
add_square(
    0.48, -0.48,
    "HL", "High Rt\nLow Rs",
    face="#fde3bd", edge="#e28a1f"
)

# LL 最差：红色
add_square(
    -0.48, -0.48,
    "LL", "Low Rt\nLow Rs",
    face="#f6c8c8", edge="#c23b3b"
)

# axis labels
ax.text(
    -0.95, 0.12,
    "Rs",
    ha="center", va="center",
    fontsize=31, fontweight="bold"
)

ax.text(
    0.12, -0.95,
    "Rt",
    ha="center", va="center",
    fontsize=33, fontweight="bold"
)

plt.tight_layout(pad=0)
out = "RtRs_Four.svg"
plt.savefig(out, dpi=600, bbox_inches="tight",
            pad_inches=0.08, facecolor="white")
plt.close()

#%%
import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import label

plt.rcParams["font.family"] = "Arial"
plt.rcParams["axes.unicode_minus"] = False

BG = "#FFFFFF"
GRID_FACE = "#F8FAFC"
GRID_EDGE = "#4F7896"
COLORS = {1: "#D95F5F", 2: "#F2C94C", 3: "#5DAE6B"}

NX, NY, NT = 10, 8, 6
binary = np.zeros((NX, NY, NT), dtype=int)

# ── 事件 1：左侧不规则团块 ──
coords1 = [
    (0,0,0), (1,0,0), (2,0,0),
    (0,1,0), (1,1,0), (2,1,0),
    (0,2,0), (1,2,0),
    (1,0,1), (2,0,1),
    (0,1,1), (1,1,1), (2,1,1),
    (0,2,1),
    (2,1,2), (3,1,2),
    (1,2,2), (2,2,2),
    (2,0,3), (3,0,3),
    (1,1,3), (2,1,3), (3,1,3),
    (1,2,3), (2,2,3),
    (2,1,4), (3,1,4),
    (1,2,4), (2,2,4),
]
for x,y,z in coords1:
    binary[x,y,z] = 1

# ── 事件 2：右下侧延伸团块 ──
coords2 = [
    (6,0,1), (7,0,1), (8,0,1),
    (6,1,1), (7,1,1), (8,1,1),
    (7,0,2), (8,0,2), (9,0,2),
    (6,1,2), (7,1,2), (8,1,2), (9,1,2),
    (6,2,2), (7,2,2),
    (6,0,3), (7,0,3), (8,0,3), (9,0,3),
    (6,1,3), (7,1,3), (8,1,3), (9,1,3),
    (7,2,3), (8,2,3),
    (6,0,4), (7,0,4), (8,0,4),
    (6,1,4), (7,1,4), (8,1,4),
    (7,2,4),
]
for x,y,z in coords2:
    binary[x,y,z] = 1

# ── 事件 3：后方凸起团块 ──
coords3 = [
    (1,5,2), (2,5,2), (3,5,2),
    (1,6,2), (2,6,2), (3,6,2),
    (2,5,3), (3,5,3), (4,5,3),
    (1,6,3), (2,6,3), (3,6,3), (4,6,3),
    (1,7,3), (2,7,3),
    (1,5,4), (2,5,4), (3,5,4),
    (1,6,4), (2,6,4), (3,6,4),
    (1,5,5), (2,5,5),
    (1,6,5), (2,6,5),
]
for x,y,z in coords3:
    binary[x,y,z] = 1

structure = np.ones((3, 3, 3), dtype=int)
labeled, n_events = label(binary, structure=structure)

SX = 1.10
SY = 0.62
SZ = 2.4

def iso(x, y, z):
    px = x * SX - y * SY
    py = y * SY * 0.42 + z * SZ
    return px, py

def draw_cell(ax, x, y, z, facecolor, edgecolor=GRID_EDGE, alpha=1.0):
    pts = [iso(x,y,z), iso(x+1,y,z), iso(x+1,y+1,z), iso(x,y+1,z)]
    ax.add_patch(plt.Polygon(pts, facecolor=facecolor, edgecolor=edgecolor,
                             linewidth=0.9, alpha=alpha, joinstyle="miter"))

fig, ax = plt.subplots(figsize=(8, 10), facecolor=BG)
ax.set_facecolor(BG)
ax.axis("off")
ax.set_aspect("equal")

# ── 绘制所有格元和切片外框 ─────────────────────────────────────
for z in range(NT):
    for y in range(NY):
        for x in range(NX):
            eid = labeled[x, y, z]
            if eid > 0:
                face, edge, alpha = COLORS.get(eid, "#999999"), "#35506B", 0.86
            else:
                face, edge, alpha = GRID_FACE, GRID_EDGE, 0.32
            draw_cell(ax, x, y, z, face, edge, alpha)

    corners = [iso(0,0,z), iso(NX,0,z), iso(NX,NY,z), iso(0,NY,z)]
    ax.add_patch(plt.Polygon(corners, facecolor="none",
                             edgecolor="#2F5F88", linewidth=1.8, alpha=0.9))

ax.autoscale_view()
xlim = ax.get_xlim()
ylim = ax.get_ylim()

# ── 坐标轴：三条箭头线，从图形外侧出发，不压叠内容 ────────────

AXIS_COLOR = "#2C3E50"
LABEL_KW = dict(color=AXIS_COLOR, fontsize=21, fontweight="bold",
                ha="center", va="center")
ARROW_KW = dict(color=AXIS_COLOR, lw=1.4,
                arrowstyle="-|>", mutation_scale=11)

# 参考点：底部切片 z=0 的四个角
origin  = iso(0,  0,  0)   # 左前角
lon_end = iso(NX, 0,  0)   # 右前角（Longitude 方向）
lat_end = iso(0,  NY, 0)   # 左后角（Latitude 方向）
time_top = iso(0, 0,  NT-1) # 最高层左前角

# —— Longitude 轴（沿 x 正方向，底层右侧延伸）
lon_start_data = iso(-0.3, 0, 0)
lon_end_data   = iso(NX + 1.5, 0, 0)
ax.annotate("", xy=lon_end_data, xytext=lon_start_data,
            arrowprops=ARROW_KW)
ax.text(lon_end_data[0] + 0.5, lon_end_data[1] - 0.05, "Longitude", color=AXIS_COLOR, fontsize=21, fontweight="bold", ha="left", va="center")

# —— Latitude 轴（沿 y 正方向，底层左侧延伸）
lat_start_data = iso(0, -0.3, 0)
lat_end_data   = iso(0, NY + 1.5, 0)
ax.annotate("", xy=lat_end_data, xytext=lat_start_data,
            arrowprops=ARROW_KW)
ax.text(lat_end_data[0] - 0.3, lat_end_data[1] + 0.1, "Latitude", color=AXIS_COLOR, fontsize=21, fontweight="bold", ha="right", va="center")

# —— Time 轴（沿 z 正方向，左前角向上延伸）
time_start_data = iso(NX, 0, -0.3)          # 右前角底部下方
time_end_data   = iso(NX, 0, NT + 0.5)      # 右前角顶部上方
ax.annotate("", xy=time_end_data, xytext=time_start_data,
            arrowprops=ARROW_KW)
ax.text(time_end_data[0] + 0.2, time_end_data[1] + 0.25,
        "Time", color=AXIS_COLOR, fontsize=21, fontweight="bold",
        ha="left", va="center")

# ── 恢复自动缩放后重设视图留白 ──────────────────────────────────
ax.set_xlim(xlim[0] - 1.5, xlim[1] + 2.5)
ax.set_ylim(ylim[0] - 1.2, ylim[1] + 1.5)

plt.tight_layout(pad=0)
out = "MYD_3D_with_axes.svg"
plt.savefig(out, dpi=600, bbox_inches="tight",
            pad_inches=0.08, facecolor="white")
plt.close()
print("saved →", out)
#%%
import numpy as np
import matplotlib.pyplot as plt
matplotlib.use("Agg")
# -----------------------------
# Reconstructed key points
# -----------------------------
# 0~4: normal state, random fluctuation in [-0.5, 1]
# 4~9: event starts, still fluctuating, max <= -0.5, overall downward to -2.9
# 9~16: fluctuating recovery upward to 0
# >16: fluctuate around 0 within [-0.5, 0.5]
plt.rcParams["font.family"] = "Arial"
plt.rcParams["axes.unicode_minus"] = False
x_key = np.array([
    0.0, 0.7, 1.4, 2.1, 2.8, 3.4, 4.0,
    4.6, 5.2, 5.8, 6.5, 7.2, 7.9, 8.5, 9.0,
    9.6, 10.3, 11.0, 11.8, 12.6, 13.4, 14.2, 15.0, 15.6, 16.0,
    16.8, 17.6, 18.4, 19.2, 20.0, 20.8, 21.6, 22.4, 23.2, 24.0
])

y_key = np.array([
    0.30, -0.10, 0.25, -0.20, 0.55, -0.50, 0.15,
    -0.80, -0.65, -1.00, -1.35, -1.15, -1.75, -2.30, -2.90,
    -2.45, -2.60, -2.15, -1.85, -1.55, -1.20, -0.90, -0.55, -0.25, 0.00,
    0.22, -0.12, 0.18, -0.28, 0.12, -0.05, 0.30, -0.18, 0.10, -0.08
])

# Interpolate and smooth slightly
x = np.linspace(0, 24, 900)
y = np.interp(x, x_key, y_key)
kernel = np.ones(9) / 9
y = np.convolve(y, kernel, mode="same")

# -----------------------------
# Key positions
# -----------------------------
event_start = 4.0
loss_x = 9.0
loss_y = -2.9
recovery_x = 16.0
event_end = 12.0
lag_end = 17.0
plot_end = 24.0

event_y = np.interp(event_start, x, y)
recovery_y = np.interp(recovery_x, x, y)

# -----------------------------
# Plot
# -----------------------------
fig, ax = plt.subplots(figsize=(12, 5), dpi=160)

# Background windows
ax.axvspan(4, 12, color="#8bc34a", alpha=0.15)   # Event period
ax.axvspan(12, 17, color="#f7dc6f", alpha=0.25)  # Lag period

# Main curve
ax.plot(x, y, color="black", linewidth=3, solid_capstyle="round")

# Baseline
ax.axhline(0, color="black", linestyle=(0, (6, 4)), linewidth=1.8)

# Vertical guides
ax.vlines(event_start, -3.25, event_y, color="gray", linestyle="--", linewidth=1.4)
ax.vlines(recovery_x, -3.25, 0.0, color="gray", linestyle="--", linewidth=1.4)

# Event start marker and label
ax.annotate(
    "",
    xy=(event_start, -3.2),
    xytext=(event_start, -3.75),
    arrowprops=dict(arrowstyle="-|>", color="black", linewidth=1.8)
)
ax.text(event_start, -3.92, "Event start", ha="center", va="top", fontsize=23)

# Lowest point marker
ax.scatter(loss_x, loss_y, s=170, color="red", zorder=6)

# Recovery marker
ax.scatter(recovery_x, 0, s=380, facecolor="white", edgecolor="black", linewidth=2, zorder=6)

# -----------------------------
# T1 annotation: from x=4 to x=9
# -----------------------------
t1_y = -3.02
ax.annotate(
    "",
    xy=(loss_x, t1_y),
    xytext=(event_start, t1_y),
    arrowprops=dict(arrowstyle="<->", color="#1f5fbf", linewidth=2.8)
)
ax.vlines([event_start, loss_x], t1_y - 0.10, t1_y + 0.10, color="#1f5fbf", linewidth=2)
ax.text((event_start + loss_x) / 2, t1_y + 0.18, "T1",
        color="#1f5fbf", ha="center", va="bottom",
        fontsize=30, fontweight="bold")

# -----------------------------
# T2 annotation: from x=9 to x=16
# -----------------------------
t2_y = -2.72
ax.annotate(
    "",
    xy=(recovery_x, t2_y),
    xytext=(loss_x, t2_y),
    arrowprops=dict(arrowstyle="<->", color="#2e8b57", linewidth=2.8)
)
ax.vlines([loss_x, recovery_x], t2_y - 0.10, t2_y + 0.10, color="#2e8b57", linewidth=2)
ax.text((loss_x + recovery_x) / 2, t2_y + 0.18, "T2",
        color="#2e8b57", ha="center", va="bottom",
        fontsize=30, fontweight="bold")

# -----------------------------
# Loss annotation:
# from the Y value at x=4 down to -2.9
# -----------------------------
loss_annot_x = 9.7
ax.annotate(
    "",
    xy=(loss_annot_x, event_y),
    xytext=(loss_annot_x, loss_y),
    arrowprops=dict(arrowstyle="<->", color="red", linewidth=2.5)
)
ax.hlines(event_y, event_start, loss_annot_x, colors="red", linestyles="--", linewidth=1.8, alpha=0.9)
ax.hlines(loss_y, loss_x, loss_annot_x, colors="red", linewidth=1.8)
ax.text(loss_annot_x + 0.25, (event_y + loss_y) / 2, "Loss",
        color="red", ha="left", va="center",
        fontsize=28, fontweight="bold")

# -----------------------------
# Region labels
# -----------------------------
ax.text(2.0, 1.05, "Normal\nstate", color="black",
        ha="center", va="bottom", fontsize=26, fontweight="bold")

ax.text(8.0, 1.05, "Event\nperiod", color="#1b7f2a",
        ha="center", va="bottom", fontsize=28, fontweight="bold")

ax.text(14.5, 1.05, "Lag\nperiod", color="#9a7d0a",
        ha="center", va="bottom", fontsize=28, fontweight="bold")

ax.text(20.0, 1.05, "Normal\nstate", color="black",
        ha="center", va="bottom", fontsize=26, fontweight="bold")

# -----------------------------
# Axes formatting
# -----------------------------
ax.set_xlim(0, plot_end)
ax.set_ylim(-3.35, 1.35)

ax.set_xticks([0, 5, 10, 15, 20])
ax.set_yticks([-3, -2, -1, 0, 1])

ax.set_xlabel("Time", fontsize=27, rotation=0, labelpad=48)
ax.xaxis.set_label_coords(0.92, -0.04)

ax.set_ylabel("kNDVI\nz-score", fontsize=27, rotation=0, labelpad=48)
ax.yaxis.set_label_coords(-0.08, 0.82)

# Spine styling
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.spines["left"].set_linewidth(2)
ax.spines["bottom"].set_linewidth(2)

ax.tick_params(axis="y", labelsize=25, width=2, length=6)
ax.tick_params(axis="x", labelsize=23, width=1.5, length=5)

plt.tight_layout(pad=0)
out = "kNDVI.svg"
plt.savefig(out, dpi=600, bbox_inches="tight",
            pad_inches=0.08, facecolor="white")
plt.close()
#%%
import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
matplotlib.use("Agg")
plt.rcParams["font.family"] = "Arial"
plt.rcParams["axes.unicode_minus"] = False
# -----------------------------
# Reproducible random data
# -----------------------------
np.random.seed(42)

# Background scatter points, fewer than the original figure
n = 160

x_main = np.random.normal(7.4, 1.4, int(n * 0.75))
x_tail = np.random.uniform(9.0, 14.0, int(n * 0.25))
x = np.concatenate([x_main, x_tail])
x = np.clip(x, 4.5, 14.2)

# Construct low-resistance ratio values
y_trend = 0.06 + 0.025 * (x - 5)
noise = np.random.normal(0, 0.13, len(x))
y = y_trend + noise

# Add a few high scattered values, mimicking the original spread
high_idx = np.random.choice(len(x), size=25, replace=False)
y[high_idx] += np.random.uniform(0.25, 0.65, size=len(high_idx))

y = np.clip(y, 0, 0.95)

# Bubble sizes
sizes = np.interp(x, (x.min(), x.max()), (25, 220))
sizes = sizes * np.random.uniform(0.6, 1.4, size=len(x))

# -----------------------------
# Binned weighted mean points
# -----------------------------
bin_x = np.array([
    4.75, 5.25, 5.55, 5.95, 6.15, 6.30, 6.50,
    6.70, 6.95, 7.20, 7.40, 7.70, 8.10, 8.45,
    8.90, 9.35, 10.90
])

bin_y = np.array([
    0.21, 0.33, 0.28, 0.17, 0.16, 0.28, 0.24,
    0.13, 0.26, 0.23, 0.21, 0.21, 0.24, 0.20,
    0.21, 0.21, 0.27
])

# -----------------------------
# Fitted lines
# -----------------------------
x_fit = np.linspace(4.4, 14.0, 300)

# Linear fit, dashed gray
linear_y = 0.08 + 0.032 * (x_fit - 5)

# -----------------------------
# Piecewise fit, red
# Make the two segments continuous at the threshold
# -----------------------------
threshold = 7.88

x_left = np.linspace(4.4, threshold, 150)
x_right = np.linspace(threshold, 14.0, 180)

# Value of the fitted curve at the threshold
y_threshold = 0.185

# Left segment: nonlinear increasing curve before threshold
t_left = (x_left - x_left.min()) / (threshold - x_left.min())
y_left = 0.03 + (y_threshold - 0.03) * (t_left ** 1.35)

# Right segment: gentler linear increase after threshold
right_slope = 0.020
y_right = y_threshold + right_slope * (x_right - threshold)


# -----------------------------
# Plot
# -----------------------------
fig, ax = plt.subplots(figsize=(10.5, 6), dpi=160)

# Highlighted threshold window
ax.axvspan(6.75, 9.45, color="#ead0d0", alpha=0.45, zorder=0)

# Grid
ax.grid(True, color="#dddddd", linewidth=1.1)
ax.set_axisbelow(True)

# Background scatter
ax.scatter(
    x, y,
    s=sizes,
    color="lightgray",
    alpha=0.55,
    edgecolors="none",
    zorder=1
)

# Binned weighted mean points
ax.scatter(
    bin_x, bin_y,
    s=420,
    facecolors="white",
    edgecolors="#8b2f2f",
    linewidths=2.0,
    zorder=4
)

# Linear fit
ax.plot(
    x_fit, linear_y,
    color="gray",
    linestyle="--",
    linewidth=2.6,
    alpha=0.85,
    zorder=3
)

# Plot the two segments separately to avoid an artificial vertical jump
ax.plot(
    x_left, y_left,
    color="#b84a4a",
    linewidth=4.0,
    zorder=5
)

ax.plot(
    x_right, y_right,
    color="#b84a4a",
    linewidth=4.0,
    zorder=5
)

# Threshold vertical line
ax.axvline(
    threshold,
    color="#8b2f2f",
    linestyle="--",
    linewidth=2.6,
    zorder=6
)

# -----------------------------
# Axes formatting
# -----------------------------
ax.set_xlim(4.1, 14.25)
ax.set_ylim(-0.02, 0.99)

ax.set_xticks([6, 8, 10, 12, 14])
ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8])
ax.yaxis.set_major_formatter(PercentFormatter(xmax=1.0, decimals=0))

ax.set_xlabel(
    r"MYD dose",
    fontsize=28,
    labelpad=12
)

ax.set_ylabel(
    "Low Rt-Low-Rs ratio",
    fontsize=28,
    labelpad=14
)

# Spine and tick styling
ax.spines["top"].set_visible(False)
ax.spines["right"].set_visible(False)
ax.spines["left"].set_linewidth(1.4)
ax.spines["bottom"].set_linewidth(1.4)

ax.tick_params(axis="both", which="major", labelsize=25, width=1.6, length=8)
ax.tick_params(axis="y", pad=8)

plt.tight_layout()
plt.savefig("Total_threshold.svg", dpi=600, bbox_inches="tight")

#%%

import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

matplotlib.use("Agg")
plt.rcParams["font.family"] = "Arial"
plt.rcParams["axes.unicode_minus"] = False

# =============================
# Helper functions
# =============================
def generate_scatter(seed=42, n=160, mode="humid"):
    np.random.seed(seed)

    x_main = np.random.normal(7.4, 1.4, int(n * 0.75))
    x_tail = np.random.uniform(9.0, 14.0, int(n * 0.25))
    x = np.concatenate([x_main, x_tail])
    x = np.clip(x, 4.5, 14.2)

    if mode == "humid":
        y_trend = 0.06 + 0.025 * (x - 5)
        noise = np.random.normal(0, 0.13, len(x))
        y = y_trend + noise
        high_idx = np.random.choice(len(x), size=22, replace=False)
        y[high_idx] += np.random.uniform(0.22, 0.58, size=len(high_idx))
    else:  # semi-arid
        y_trend = 0.10 + 0.015 * (x - 5)
        noise = np.random.normal(0, 0.10, len(x))
        y = y_trend + noise
        high_idx = np.random.choice(len(x), size=15, replace=False)
        y[high_idx] += np.random.uniform(0.12, 0.42, size=len(high_idx))

    y = np.clip(y, 0, 0.95)

    sizes = np.interp(x, (x.min(), x.max()), (25, 220))
    sizes = sizes * np.random.uniform(0.6, 1.4, size=len(x))
    return x, y, sizes


def style_axis(ax, ylabel=True, xlabel=False):
    ax.set_xlim(4.1, 14.25)
    ax.set_ylim(-0.02, 0.99)

    ax.set_xticks([6, 8, 10, 12, 14])
    ax.set_yticks([0, 0.2, 0.4, 0.6, 0.8])
    ax.yaxis.set_major_formatter(PercentFormatter(xmax=1.0, decimals=0))

    if ylabel:
        ax.set_ylabel("Low Rt-Low-Rs ratio", fontsize=24, labelpad=14)

    if xlabel:
        ax.set_xlabel("MYD dose", fontsize=26, labelpad=12)

    ax.grid(True, color="#dddddd", linewidth=1.1)
    ax.set_axisbelow(True)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(1.4)
    ax.spines["bottom"].set_linewidth(1.4)

    ax.tick_params(axis="both", which="major", labelsize=22, width=1.6, length=8)
    ax.tick_params(axis="y", pad=8)


# =============================
# Figure and shared x-grid
# =============================
fig, axes = plt.subplots(2, 1, figsize=(10.5, 12), dpi=160, sharex=True)
x_fit = np.linspace(4.4, 14.0, 300)

# =========================================================
# Top panel: Humid (with threshold)
# =========================================================
ax = axes[0]
humid_color = "#4F8EA3"
threshold = 7.88

# Background scatter
x_h, y_h, s_h = generate_scatter(seed=42, n=160, mode="humid")
ax.scatter(
    x_h, y_h,
    s=s_h,
    color="lightgray",
    alpha=0.55,
    edgecolors="none",
    zorder=1
)

# Highlighted threshold window
ax.axvspan(6.75, 9.45, color=humid_color, alpha=0.10, zorder=0)

# Binned weighted mean points
bin_x_h = np.array([
    4.75, 5.25, 5.55, 5.95, 6.15, 6.30, 6.50,
    6.70, 6.95, 7.20, 7.40, 7.70, 8.10, 8.45,
    8.90, 9.35, 10.90
])

bin_y_h = np.array([
    0.21, 0.33, 0.28, 0.17, 0.16, 0.28, 0.24,
    0.13, 0.26, 0.23, 0.21, 0.21, 0.24, 0.20,
    0.21, 0.21, 0.27
])

ax.scatter(
    bin_x_h, bin_y_h,
    s=420,
    facecolors="white",
    edgecolors=humid_color,
    linewidths=2.0,
    zorder=4
)

# Dashed linear fit
linear_y_h = 0.08 + 0.030 * (x_fit - 5)
ax.plot(
    x_fit, linear_y_h,
    color=humid_color,
    linestyle="--",
    linewidth=2.6,
    alpha=0.55,
    zorder=3
)

# Piecewise fit
x_left = np.linspace(4.4, threshold, 150)
x_right = np.linspace(threshold, 14.0, 180)

y_threshold = 0.19
t_left = (x_left - x_left.min()) / (threshold - x_left.min())
y_left = 0.03 + (y_threshold - 0.03) * (t_left ** 1.35)

right_slope = 0.020
y_right = y_threshold + right_slope * (x_right - threshold)

ax.plot(
    x_left, y_left,
    color=humid_color,
    linewidth=4.0,
    zorder=5
)
ax.plot(
    x_right, y_right,
    color=humid_color,
    linewidth=4.0,
    zorder=5
)

# Threshold vertical line
ax.axvline(
    threshold,
    color=humid_color,
    linestyle="--",
    linewidth=2.6,
    zorder=6
)

# Title
ax.set_title("Humid", loc="left", fontsize=34, color=humid_color, pad=6, fontweight="bold")

style_axis(ax, ylabel=True, xlabel=False)
ax.tick_params(axis="x", labelbottom=True)  # show x tick labels on top panel too

# =========================================================
# Bottom panel: Semi-arid (no threshold)
# =========================================================
ax = axes[1]
semi_color = "#C99256"

# Background scatter
x_s, y_s, s_s = generate_scatter(seed=123, n=150, mode="semi")
ax.scatter(
    x_s, y_s,
    s=s_s,
    color="lightgray",
    alpha=0.55,
    edgecolors="none",
    zorder=1
)

# Binned weighted mean points
bin_x_s = np.array([
    4.80, 5.30, 5.80, 6.20, 6.60, 7.00, 7.40,
    7.90, 8.30, 8.80, 9.30, 10.00, 10.80, 11.60
])

bin_y_s = np.array([
    0.11, 0.13, 0.15, 0.16, 0.17, 0.18, 0.20,
    0.19, 0.21, 0.22, 0.23, 0.24, 0.25, 0.27
])

ax.scatter(
    bin_x_s, bin_y_s,
    s=420,
    facecolors="white",
    edgecolors=semi_color,
    linewidths=2.0,
    zorder=4
)

# Dashed linear fit
linear_y_s = 0.12 + 0.014 * (x_fit - 5)
ax.plot(
    x_fit, linear_y_s,
    color=semi_color,
    linestyle="--",
    linewidth=2.6,
    alpha=0.55,
    zorder=3
)

# Smooth fit without threshold
smooth_y_s = 0.10 + 0.18 * (1 - np.exp(-(x_fit - 4.4) / 5.2))
ax.plot(
    x_fit, smooth_y_s,
    color=semi_color,
    linewidth=4.0,
    zorder=5
)

# Title
ax.set_title("Semi-arid", loc="left", fontsize=34, color=semi_color, pad=6, fontweight="bold")

style_axis(ax, ylabel=True, xlabel=True)

# =============================
# Layout and save
# =============================
plt.tight_layout(h_pad=2.0)
plt.savefig("Humid_Semiarid_combined.svg", dpi=600, bbox_inches="tight")