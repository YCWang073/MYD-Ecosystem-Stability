# %% md
### 01 MYD (Annual Scale, based on Science paper)
# %% md
#### Step 0. Import libraries
# %%
import numpy as np
import pandas as pd
import xarray as xr
from scipy.ndimage import (
    generate_binary_structure,
    label,
    find_objects,
    center_of_mass,
)
import warnings

warnings.filterwarnings("ignore")

# ======================== 路径设置 ========================
SPEI_INPUT = r"E:\MYD_And_ES\res\SPEI_MERGED.nc"      # 输入：月尺度 SPEI-12
MYD_OUTPUT = r"E:\MYD_And_ES\res\MYDs\MYD_Event_Annual.nc" # 输出：事件 ID NetCDF
ATTR_OUTPUT = r"E:\MYD_And_ES\res\MYDs\MYD_Event_Attr_Annual.csv" # 输出：属性表

# %% md
#### Step 1. Extract annual SPEI (December) & binarize
# %%
def prepare_annual_spei(nc_path, var_name='spei', threshold=-1.1):
    """
    从月尺度 SPEI‑12 中提取每年 12 月值，并二值化。
    返回：
        annual_ds : xr.Dataset，包含 'spei_annual' 和 'drought_binary'
    """
    print("读取月尺度 SPEI ...")
    ds = xr.open_dataset(nc_path)
    spei = ds[var_name]

    # 确保时间坐标是 datetime 类型
    if 'time' not in ds.indexes or not hasattr(ds.indexes['time'], 'month'):
        raise ValueError("时间坐标不是标准的 CFTime 或 datetime，请检查")

    # 筛选 12 月
    dec_mask = ds['time.month'] == 12
    spei_dec = spei.sel(time=dec_mask)

    # 只保留整年的记录（如果某年没有 12 月，则跳过）
    # 生成年份坐标
    years = spei_dec['time.year'].values
    # 如果有重复年份（理论上只有一个月），去重
    if len(years) != len(set(years)):
        print("警告：存在同一年份多个 12 月记录，仅保留第一个")
        _, idx = np.unique(years, return_index=True)
        spei_dec = spei_dec.isel(time=sorted(idx))

    # 二值化
    drought_bin = (spei_dec < threshold).astype(np.int8)
    drought_bin = drought_bin.where(~spei_dec.isnull(), 0)

    # 创建新的年尺度数据集，坐标名为 'year'
    annual_ds = xr.Dataset(
        {
            'spei_annual': spei_dec.rename({'time': 'year'}),
            'drought_binary': drought_bin.rename({'time': 'year'}),
        }
    )
    annual_ds['drought_binary'].attrs = {
        'description': f'Binary drought (SPEI-12 Dec < {threshold})',
        'method': 'Annual December SPEI-12 threshold',
    }
    print(f"年尺度数据准备完成，共 {len(annual_ds.year)} 年")
    return annual_ds


annual_ds = prepare_annual_spei(SPEI_INPUT, var_name='spei', threshold=-1.1)

# %% md
#### Step 2. Spatiotemporal connectivity analysis (annual 3D)
# %%
def identify_annual_myd(annual_ds, min_duration_years=2, use_strict_connectivity=False):
    """
    对年尺度干旱二值图进行 3D 连通域标记，筛选持续年数 ≥ min_duration_years 的事件。
    返回：
        event_ds : xr.Dataset，包含 'event_id' (维度 year, lat, lon)
    """
    binary = annual_ds['drought_binary'].values  # (year, lat, lon)
    print(f"二值数据形状: {binary.shape}，开始 3D 连通分析...")

    # 定义连通结构
    if use_strict_connectivity:
        # 6‑连通（面、边相邻）
        structure = generate_binary_structure(3, 1)
        print("使用严格 6‑连通")
    else:
        # 26‑连通（面、边、角相邻）
        structure = np.ones((3, 3, 3), dtype=int)
        print("使用宽松 26‑连通")

    # 连通域标记
    labeled, n_blobs = label(binary, structure=structure)
    print(f"初步检测到 {n_blobs} 个斑块")

    # 筛选持续时间 ≥ min_duration_years
    slices = find_objects(labeled)
    valid_mask = np.zeros(n_blobs + 1, dtype=bool)
    kept = 0
    for i, sl in enumerate(slices):
        if sl is None:
            continue
        duration = sl[0].stop - sl[0].start  # 年数
        if duration >= min_duration_years:
            valid_mask[i + 1] = True
            kept += 1

    print(f"筛选后保留 {kept} 个 MYD 事件（持续 ≥ {min_duration_years} 年）")

    # 应用有效掩膜
    final_labeled = labeled * valid_mask[labeled]

    # 构建输出数据集
    event_ds = xr.Dataset(
        {
            'event_id': (
                ['year', 'lat', 'lon'],
                final_labeled.astype(np.int32),
            )
        },
        coords={
            'year': annual_ds.year.values,
            'lat': annual_ds.lat.values,
            'lon': annual_ds.lon.values,
        },
    )
    event_ds['event_id'].attrs = {
        'description': 'MYD event IDs (annual scale)',
        'method': 'December SPEI-12 threshold + 3D connectivity + year filter',
        'min_duration_years': min_duration_years,
        'original_blobs': n_blobs,
        'final_events': kept,
    }
    return event_ds


event_ds = identify_annual_myd(annual_ds, min_duration_years=2, use_strict_connectivity=False)

# 保存事件 NetCDF（可选，但建议）
encoding = {'event_id': {'zlib': True, 'complevel': 5, 'dtype': 'int32', '_FillValue': 0}}
event_ds.to_netcdf(MYD_OUTPUT, encoding=encoding)
print(f"事件 ID 文件已保存至：{MYD_OUTPUT}")

# %% md
#### Step 3. Attribute extraction for annual events
# %%
def calculate_lat_weights_area(lats, lon_resolution_deg):
    """计算每个纬度像元面积 (km²)"""
    R = 6371.0
    d_lon_rad = np.radians(lon_resolution_deg)
    if len(lats) > 1:
        d_lat_deg = abs(lats[1] - lats[0])
    else:
        d_lat_deg = 0.5
    d_lat_rad = np.radians(d_lat_deg)
    return R**2 * np.cos(np.radians(lats)) * d_lat_rad * d_lon_rad


def extract_annual_attributes(event_ds, spei_annual_ds, output_csv_path):
    """
    提取每年尺度 MYD 事件的属性，输出 CSV。
    包含：起止年份、持续年数、最大面积、强度指标、质心等。
    """
    events = event_ds['event_id'].values  # (year, lat, lon)
    spei_vals = spei_annual_ds['spei_annual'].values  # (year, lat, lon)

    years = event_ds['year'].values
    lats = event_ds['lat'].values
    lons = event_ds['lon'].values
    lon_res = abs(lons[1] - lons[0]) if len(lons) > 1 else 0.5
    area_weights = calculate_lat_weights_area(lats, lon_res)

    unique_ids = np.unique(events)
    unique_ids = unique_ids[unique_ids != 0]
    if len(unique_ids) == 0:
        print("没有检测到 MYD 事件，退出属性提取")
        return pd.DataFrame()

    # 重编号（1,2,3,...）
    mapper = np.zeros(unique_ids.max() + 1, dtype=np.int32)
    new_ids = np.arange(1, len(unique_ids) + 1, dtype=np.int32)
    mapper[unique_ids] = new_ids
    events_renum = mapper[events]

    print(f"开始提取 {len(new_ids)} 个事件的属性...")
    results = []

    for current_id in range(1, len(new_ids) + 1):
        if current_id % 50 == 0:
            print(f"  处理进度: {current_id}/{len(new_ids)}")

        # 3D 掩膜
        mask_3d = events_renum == current_id
        if not np.any(mask_3d):
            continue

        # ------- 时间信息 -------
        time_axis = np.any(mask_3d, axis=(1, 2))
        active_years_ids = np.where(time_axis)[0]
        first_year, last_year = years[active_years_ids[0]], years[active_years_ids[-1]]
        duration_yrs = int(last_year - first_year + 1)

        # 峰值年份（面积最大）
        # 面积序列
        area_grid = np.tile(area_weights[:, np.newaxis], (1, len(lons)))
        area_3d = mask_3d * area_grid[np.newaxis, :, :]
        area_ts = np.sum(area_3d, axis=(1, 2))
        peak_idx = int(np.argmax(area_ts))
        peak_year = years[peak_idx]
        max_area = float(area_ts[peak_idx])

        # ------- 强度指标 -------
        valid_spei = spei_vals[mask_3d]
        valid_spei = valid_spei[~np.isnan(valid_spei)]
        if len(valid_spei) > 0:
            abs_spei = np.abs(valid_spei)
            mean_abs = float(np.mean(abs_spei))
            max_abs = float(np.max(abs_spei))
            sum_abs = float(np.sum(abs_spei))
        else:
            mean_abs = max_abs = sum_abs = np.nan

        # ------- 体素数（活跃像元-年总数） -------
        volume = int(np.sum(mask_3d))

        # ------- 全局质心 -------
        lat_centroids, lon_centroids = [], []
        for t in range(len(years)):
            if not np.any(mask_3d[t]):  # 跳过无像元的年份
                continue
            cy, cx = center_of_mass(mask_3d[t])
            # 线性插值到实际经纬度
            y0 = int(cy); y1 = min(y0 + 1, len(lats) - 1)
            dy = cy - y0
            c_lat = lats[y0] * (1 - dy) + lats[y1] * dy
            x0 = int(cx); x1 = min(x0 + 1, len(lons) - 1)
            dx = cx - x0
            c_lon = lons[x0] * (1 - dx) + lons[x1] * dx
            lat_centroids.append(c_lat)
            lon_centroids.append(c_lon)

        avg_lat = np.mean(lat_centroids) if lat_centroids else np.nan
        avg_lon = np.mean(lon_centroids) if lon_centroids else np.nan

        # 轨迹（每年质心）
        traj_str = "; ".join(
            f"{years[t]}: ({lat_centroids[i]:.2f}, {lon_centroids[i]:.2f})"
            for i, t in enumerate(active_years_ids)
        ) if lat_centroids else ""

        results.append({
            'Event_ID': current_id,
            'Start_Year': int(first_year),
            'End_Year': int(last_year),
            'Duration_Years': duration_yrs,
            'Peak_Year': int(peak_year),
            'Max_Area_km2': round(max_area, 2),
            'Volume_Voxels': volume,
            'I_mean_abs': round(mean_abs, 6) if not np.isnan(mean_abs) else np.nan,
            'I_max_abs': round(max_abs, 6) if not np.isnan(max_abs) else np.nan,
            'I_sum_abs': round(sum_abs, 2) if not np.isnan(sum_abs) else np.nan,
            'Global_Centroid_Lat': round(avg_lat, 4) if not np.isnan(avg_lat) else np.nan,
            'Global_Centroid_Lon': round(avg_lon, 4) if not np.isnan(avg_lon) else np.nan,
            'Trajectory': traj_str,
        })

    df = pd.DataFrame(results)
    col_order = [
        'Event_ID', 'Start_Year', 'End_Year', 'Duration_Years', 'Peak_Year',
        'Max_Area_km2', 'Volume_Voxels',
        'I_mean_abs', 'I_max_abs', 'I_sum_abs',
        'Global_Centroid_Lat', 'Global_Centroid_Lon', 'Trajectory',
    ]
    df = df[col_order]
    df.to_csv(output_csv_path, index=False)
    print(f"属性表已保存至：{output_csv_path}")
    return df


# 运行属性提取（需要 spei_annual 数据集）
df_attr = extract_annual_attributes(event_ds, annual_ds, ATTR_OUTPUT)