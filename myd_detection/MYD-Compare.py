from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
import xarray as xr

try:
    from scipy.stats import pearsonr, spearmanr, wasserstein_distance, ks_2samp
except Exception:  # scipy is optional except for distribution diagnostics
    pearsonr = spearmanr = wasserstein_distance = ks_2samp = None



ANNUAL_EVENT_NC = r"E:\MYD_And_ES\res\MYDs\MYD_Event_Annual.nc"

MONTHLY_CANDIDATES: Dict[str, str] = {
    "dur13_gap2": r"E:\MYD_And_ES\res\MYDs\MYD_Event_dur13_gap2.nc",
    "dur13_gap3": r"E:\MYD_And_ES\res\MYDs\MYD_Event_dur13_gap3.nc",
    "dur18_gap2": r"E:\MYD_And_ES\res\MYDs\MYD_Event_dur18_gap2.nc",
    "dur18_gap3": r"E:\MYD_And_ES\res\MYDs\MYD_Event_dur18_gap3.nc",
    "dur24_gap2": r"E:\MYD_And_ES\res\MYDs\MYD_Event_dur24_gap2.nc",
    "dur24_gap3": r"E:\MYD_And_ES\res\MYDs\MYD_Event_dur24_gap3.nc",
}

OUT_DIR = r"E:\MYD_And_ES\res\MYDs\MYD_compare"
ANNUAL_VAR = "event_id"
MONTHLY_VAR = "event_id"


def _as_int_year_coord(da: xr.DataArray) -> xr.DataArray:
    """Ensure the 'year' coordinate is integer (np.int64)."""
    if "year" not in da.coords:
        return da
    yc = da.coords["year"]
    if np.issubdtype(yc.dtype, np.integer):
        # already integer, cast to int64 for safety
        da = da.assign_coords(year=yc.values.astype(np.int64))
    elif np.issubdtype(yc.dtype, np.datetime64):
        years_int = yc.dt.year.values.astype(np.int64)
        da = da.assign_coords(year=years_int)
    else:
        da = da.assign_coords(year=np.asarray(yc.values, dtype=np.int64))
    return da

def _detect_time_dim(da: xr.DataArray) -> str:
    if "year" in da.dims:
        return "year"
    if "time" in da.dims:
        return "time"
    raise ValueError(f"Cannot find time dimension. dims={da.dims}")

def _detect_event_var(ds: xr.Dataset, preferred: Optional[str] = None) -> str:
    if preferred is not None and preferred in ds.data_vars:
        return preferred
    for v in ds.data_vars:
        if "event" in v.lower() and "id" in v.lower():
            return v
    if len(ds.data_vars) == 1:
        return list(ds.data_vars)[0]
    raise ValueError(f"Cannot detect event variable. Available variables: {list(ds.data_vars)}")

def open_event_da(path: str, var: Optional[str] = None) -> xr.DataArray:
    ds = xr.open_dataset(path)
    v = _detect_event_var(ds, var)
    da = ds[v]
    # Ensure conventional dimension order: time/year, lat, lon
    tdim = _detect_time_dim(da)
    needed = [tdim, "lat", "lon"]
    missing = [d for d in needed if d not in da.dims]
    if missing:
        raise ValueError(f"Missing dimensions {missing} in {path}; dims={da.dims}")
    da = da.transpose(tdim, "lat", "lon")
    return da.load()

def compact_event_ids(da: xr.DataArray) -> Tuple[xr.DataArray, pd.DataFrame]:
    """
    Re-map sparse event IDs to 1..N. This avoids huge pair matrices if scipy.label
    produced large non-contiguous labels before filtering.
    """
    arr = da.values
    old_ids = np.unique(arr)
    old_ids = old_ids[old_ids > 0]
    if old_ids.size == 0:
        out = xr.zeros_like(da, dtype=np.int32)
        mapping = pd.DataFrame(columns=["old_id", "new_id"])
        return out, mapping

    old_ids = np.sort(old_ids.astype(np.int64))
    out_arr = np.zeros(arr.shape, dtype=np.int32)
    valid = arr > 0
    # old_ids is sorted; searchsorted gives compact index for valid cells.
    out_arr[valid] = np.searchsorted(old_ids, arr[valid].astype(np.int64)) + 1

    out = xr.DataArray(out_arr, coords=da.coords, dims=da.dims, name=da.name)
    mapping = pd.DataFrame({"old_id": old_ids, "new_id": np.arange(1, old_ids.size + 1)})
    return out, mapping

def pixel_area_2d(lat: np.ndarray, lon: np.ndarray) -> xr.DataArray:
    """Approximate lat-lon grid-cell area in km^2."""
    R = 6371.0
    lat = np.asarray(lat)
    lon = np.asarray(lon)
    dlat = abs(float(np.nanmedian(np.diff(lat)))) if len(lat) > 1 else 0.5
    dlon = abs(float(np.nanmedian(np.diff(lon)))) if len(lon) > 1 else 0.5
    area_lat = (R ** 2) * np.deg2rad(dlat) * np.deg2rad(dlon) * np.cos(np.deg2rad(lat))
    area = np.repeat(area_lat[:, None], len(lon), axis=1)
    return xr.DataArray(area, coords={"lat": lat, "lon": lon}, dims=("lat", "lon"), name="area_km2")

def monthly_december_to_annual(monthly_da: xr.DataArray) -> xr.DataArray:
    """Take December snapshots from monthly event_id cube and convert time dim to year."""
    if "time" not in monthly_da.dims:
        raise ValueError("monthly_december_to_annual requires a 'time' dimension.")
    if not hasattr(monthly_da["time"].dt, "month"):
        raise ValueError("The monthly time coordinate must be datetime-like.")

    dec = monthly_da.sel(time=monthly_da["time"].dt.month == 12)
    years = dec["time"].dt.year.values.astype(int)
    dec = dec.assign_coords(year=("time", years)).swap_dims({"time": "year"})
    # Drop original time coordinate to avoid xarray alignment confusion.
    if "time" in dec.coords:
        dec = dec.drop_vars("time")
    dec.name = monthly_da.name
    return dec.transpose("year", "lat", "lon")

def monthly_any_month_mask_to_annual(monthly_da: xr.DataArray) -> xr.DataArray:
    """
    Binary annual mask: a pixel-year is active if any month in that year has event_id > 0.
    Used only for binary mask diagnostics, not event-ID matching.
    """
    if "time" not in monthly_da.dims:
        raise ValueError("monthly_any_month_mask_to_annual requires a 'time' dimension.")
    mask = (monthly_da > 0).astype(np.int8)
    ann = mask.groupby("time.year").max("time")
    ann = ann.rename({"year": "year"}) if "year" not in ann.dims else ann
    return ann.transpose("year", "lat", "lon")

def align_annual_cubes(ref: xr.DataArray, cand: xr.DataArray) -> Tuple[xr.DataArray, xr.DataArray]:
    """Align by common years, lat, and lon."""
    if _detect_time_dim(ref) != "year" or _detect_time_dim(cand) != "year":
        raise ValueError("Both cubes must have a 'year' dimension for annual comparison.")
    ref2, cand2 = xr.align(ref, cand, join="inner")
    ref2 = ref2.transpose("year", "lat", "lon")
    cand2 = cand2.transpose("year", "lat", "lon")
    if ref2.sizes["year"] == 0:
        raise ValueError("No overlapping years between annual and monthly candidate.")
    return ref2, cand2

def weighted_binary_metrics(ref_ids: xr.DataArray, cand_ids: xr.DataArray, area2d: xr.DataArray) -> Dict[str, float]:
    ref_mask = ref_ids.values > 0
    cand_mask = cand_ids.values > 0
    area = area2d.values

    inter = union = ref_total = cand_total = 0.0
    for t in range(ref_ids.sizes["year"]):
        w = area
        r = ref_mask[t]
        c = cand_mask[t]
        inter += float(w[r & c].sum())
        union += float(w[r | c].sum())
        ref_total += float(w[r].sum())
        cand_total += float(w[c].sum())

    precision = inter / cand_total if cand_total > 0 else np.nan
    recall = inter / ref_total if ref_total > 0 else np.nan
    f1 = 2 * precision * recall / (precision + recall) if np.isfinite(precision + recall) and (precision + recall) > 0 else np.nan
    iou = inter / union if union > 0 else np.nan
    bias = (cand_total - ref_total) / ref_total if ref_total > 0 else np.nan

    return {
        "global_IoU": iou,
        "global_precision": precision,
        "global_recall": recall,
        "global_F1": f1,
        "ref_area_time_km2yr": ref_total,
        "cand_area_time_km2yr": cand_total,
        "area_time_relative_bias": bias,
    }

def per_year_metrics(ref_ids: xr.DataArray, cand_ids: xr.DataArray, area2d: xr.DataArray) -> pd.DataFrame:
    rows = []
    area = area2d.values
    years = ref_ids["year"].values.astype(int)
    ref_mask = ref_ids.values > 0
    cand_mask = cand_ids.values > 0

    for i, y in enumerate(years):
        r = ref_mask[i]
        c = cand_mask[i]
        inter = float(area[r & c].sum())
        union = float(area[r | c].sum())
        ref_area = float(area[r].sum())
        cand_area = float(area[c].sum())
        precision = inter / cand_area if cand_area > 0 else np.nan
        recall = inter / ref_area if ref_area > 0 else np.nan
        f1 = 2 * precision * recall / (precision + recall) if np.isfinite(precision + recall) and (precision + recall) > 0 else np.nan
        rows.append({
            "year": y,
            "ref_area_km2": ref_area,
            "cand_area_km2": cand_area,
            "intersection_km2": inter,
            "union_km2": union,
            "IoU": inter / union if union > 0 else np.nan,
            "precision": precision,
            "recall": recall,
            "F1": f1,
            "area_bias_km2": cand_area - ref_area,
            "area_bias_frac": (cand_area - ref_area) / ref_area if ref_area > 0 else np.nan,
        })
    return pd.DataFrame(rows)

def event_attrs_from_annual_cube(event_da: xr.DataArray, area2d: xr.DataArray, label: str) -> pd.DataFrame:
    """
    Event attributes from a year x lat x lon event cube.
    This is directly comparable for annual reference and monthly-December snapshots.
    """
    arr = event_da.values.astype(np.int64)
    max_id = int(arr.max())
    if max_id == 0:
        return pd.DataFrame()

    area_flat = area2d.values.ravel()
    ntime = arr.shape[0]
    years = event_da["year"].values.astype(int)

    total_area_time = np.zeros(max_id + 1, dtype=np.float64)
    max_area = np.zeros(max_id + 1, dtype=np.float64)
    active_steps = np.zeros(max_id + 1, dtype=np.int32)
    first = np.full(max_id + 1, ntime, dtype=np.int32)
    last = np.full(max_id + 1, -1, dtype=np.int32)

    for t in range(ntime):
        ids = arr[t].ravel()
        valid = ids > 0
        if not np.any(valid):
            continue
        sums = np.bincount(ids[valid], weights=area_flat[valid], minlength=max_id + 1)
        active = np.nonzero(sums > 0)[0]
        total_area_time[active] += sums[active]
        max_area[active] = np.maximum(max_area[active], sums[active])
        active_steps[active] += 1
        first[active] = np.minimum(first[active], t)
        last[active] = np.maximum(last[active], t)

    eids = np.where(active_steps > 0)[0]
    span_steps = last[eids] - first[eids] + 1
    out = pd.DataFrame({
        f"{label}_Event_ID": eids,
        f"{label}_Start_Year": years[first[eids]],
        f"{label}_End_Year": years[last[eids]],
        f"{label}_Span_Years": span_steps,
        f"{label}_Active_Dec_or_Annual_Years": active_steps[eids],
        f"{label}_Max_Area_km2": max_area[eids],
        f"{label}_Mean_Active_Area_km2": total_area_time[eids] / active_steps[eids],
        f"{label}_AreaTime_km2yr": total_area_time[eids],
    })
    return out

def weighted_pair_overlap(ref_ids: xr.DataArray, cand_ids: xr.DataArray, area2d: xr.DataArray,
                          ref_attr: pd.DataFrame, cand_attr: pd.DataFrame) -> pd.DataFrame:
    """All weighted overlaps between annual-reference event IDs and candidate event IDs."""
    ref = ref_ids.values.astype(np.int64)
    cand = cand_ids.values.astype(np.int64)
    n_ref = int(ref.max())
    n_cand = int(cand.max())
    if n_ref == 0 or n_cand == 0:
        return pd.DataFrame()

    area_flat = area2d.values.ravel()
    pair_size = (n_ref + 1) * (n_cand + 1)
    overlap = np.zeros(pair_size, dtype=np.float64)

    for t in range(ref.shape[0]):
        r = ref[t].ravel()
        c = cand[t].ravel()
        valid = (r > 0) & (c > 0)
        if not np.any(valid):
            continue
        code = r[valid] * (n_cand + 1) + c[valid]
        overlap += np.bincount(code, weights=area_flat[valid], minlength=pair_size)

    nz = np.nonzero(overlap)[0]
    if nz.size == 0:
        return pd.DataFrame()

    ref_id = nz // (n_cand + 1)
    cand_id = nz % (n_cand + 1)
    inter = overlap[nz]

    ref_area_col = [c for c in ref_attr.columns if c.endswith("AreaTime_km2yr")][0]
    cand_area_col = [c for c in cand_attr.columns if c.endswith("AreaTime_km2yr")][0]
    ref_id_col = [c for c in ref_attr.columns if c.endswith("Event_ID")][0]
    cand_id_col = [c for c in cand_attr.columns if c.endswith("Event_ID")][0]

    ref_area_map = ref_attr.set_index(ref_id_col)[ref_area_col].to_dict()
    cand_area_map = cand_attr.set_index(cand_id_col)[cand_area_col].to_dict()

    rows = []
    for r_id, c_id, x in zip(ref_id, cand_id, inter):
        if r_id == 0 or c_id == 0:
            continue
        ra = ref_area_map.get(int(r_id), np.nan)
        ca = cand_area_map.get(int(c_id), np.nan)
        union = ra + ca - x if np.isfinite(ra + ca - x) else np.nan
        rows.append({
            "Annual_Event_ID": int(r_id),
            "Monthly_Event_ID": int(c_id),
            "Intersection_km2yr": float(x),
            "Annual_AreaTime_km2yr": float(ra),
            "MonthlyDec_AreaTime_km2yr": float(ca),
            "Union_km2yr": float(union),
            "IoU": float(x / union) if union and union > 0 else np.nan,
            "OverlapFrac_Annual": float(x / ra) if ra and ra > 0 else np.nan,
            "OverlapFrac_Monthly": float(x / ca) if ca and ca > 0 else np.nan,
        })
    return pd.DataFrame(rows).sort_values("IoU", ascending=False)

def best_matches_from_pairs(pairs: pd.DataFrame) -> pd.DataFrame:
    if pairs.empty:
        return pd.DataFrame()
    best = pairs.sort_values(["Annual_Event_ID", "IoU"], ascending=[True, False])
    best = best.groupby("Annual_Event_ID", as_index=False).head(1).copy()
    return best.sort_values("Annual_Event_ID")

def distribution_diagnostics(ref_attr: pd.DataFrame, cand_attr: pd.DataFrame) -> Dict[str, float]:
    """Compare duration and area distributions. These are diagnostics, not hard criteria."""
    out: Dict[str, float] = {}
    if ref_attr.empty or cand_attr.empty:
        return out

    ref_dur = ref_attr[[c for c in ref_attr.columns if c.endswith("Span_Years")][0]].values
    cand_dur = cand_attr[[c for c in cand_attr.columns if c.endswith("Span_Years")][0]].values
    ref_area = ref_attr[[c for c in ref_attr.columns if c.endswith("Max_Area_km2")][0]].values
    cand_area = cand_attr[[c for c in cand_attr.columns if c.endswith("Max_Area_km2")][0]].values

    out.update({
        "annual_duration_median": float(np.nanmedian(ref_dur)),
        "candidate_duration_median": float(np.nanmedian(cand_dur)),
        "annual_max_area_median_km2": float(np.nanmedian(ref_area)),
        "candidate_max_area_median_km2": float(np.nanmedian(cand_area)),
    })

    if wasserstein_distance is not None:
        out["duration_wasserstein"] = float(wasserstein_distance(ref_dur, cand_dur))
        out["log_max_area_wasserstein"] = float(wasserstein_distance(np.log1p(ref_area), np.log1p(cand_area)))
    if ks_2samp is not None:
        out["duration_ks_stat"] = float(ks_2samp(ref_dur, cand_dur).statistic)
        out["log_max_area_ks_stat"] = float(ks_2samp(np.log1p(ref_area), np.log1p(cand_area)).statistic)
    return out

def safe_corr(x: np.ndarray, y: np.ndarray, method: str = "pearson") -> float:
    mask = np.isfinite(x) & np.isfinite(y)
    if mask.sum() < 3:
        return np.nan
    if np.nanstd(x[mask]) == 0 or np.nanstd(y[mask]) == 0:
        return np.nan
    if method == "spearman" and spearmanr is not None:
        return float(spearmanr(x[mask], y[mask]).correlation)
    if pearsonr is not None:
        return float(pearsonr(x[mask], y[mask])[0])
    return float(np.corrcoef(x[mask], y[mask])[0, 1])

def clipped01(x: float) -> float:
    if not np.isfinite(x):
        return 0.0
    return float(max(0.0, min(1.0, x)))

def compare_one_candidate(
    annual_event_nc: str,
    monthly_event_nc: str,
    candidate_name: str,
    out_dir: str,
    annual_var: str = "event_id",
    monthly_var: str = "event_id",
) -> Dict[str, float]:
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    print(f"\n===== Candidate: {candidate_name} =====")
    print("Loading annual reference...")
    annual_raw = open_event_da(annual_event_nc, annual_var)
    annual, annual_map = compact_event_ids(annual_raw)

    print("Loading monthly candidate...")
    monthly_raw = open_event_da(monthly_event_nc, monthly_var)
    monthly, monthly_map = compact_event_ids(monthly_raw)

    monthly_native_n = int(monthly_map.shape[0])
    annual_n = int(annual_map.shape[0])

    print("Converting monthly candidate to December annual snapshots...")
    monthly_dec = monthly_december_to_annual(monthly)
    annual = _as_int_year_coord(annual)
    monthly_dec = _as_int_year_coord(monthly_dec)
    annual_aligned, monthly_dec_aligned = align_annual_cubes(annual, monthly_dec)

    area = pixel_area_2d(annual_aligned["lat"].values, annual_aligned["lon"].values)

    print("Computing global binary overlap metrics...")
    global_metrics = weighted_binary_metrics(annual_aligned, monthly_dec_aligned, area)
    py = per_year_metrics(annual_aligned, monthly_dec_aligned, area)
    py.to_csv(out_path / f"{candidate_name}_per_year_metrics.csv", index=False)

    # Optional: any-month annual binary diagnostic.
    # This does not preserve event IDs, so it is not used for matching.
    monthly_any = monthly_any_month_mask_to_annual(monthly)
    annual_any_ref, monthly_any_aligned = align_annual_cubes((annual > 0).astype(np.int8), monthly_any)
    any_month_metrics = weighted_binary_metrics(annual_any_ref, monthly_any_aligned, area)
    any_month_metrics = {f"anymonth_{k}": v for k, v in any_month_metrics.items()}

    print("Extracting annual-comparable event attributes...")
    annual_attr = event_attrs_from_annual_cube(annual_aligned, area, label="Annual")
    monthly_dec_attr = event_attrs_from_annual_cube(monthly_dec_aligned, area, label="MonthlyDec")
    annual_attr.to_csv(out_path / f"{candidate_name}_annual_attr.csv", index=False)
    monthly_dec_attr.to_csv(out_path / f"{candidate_name}_monthly_dec_attr.csv", index=False)

    print("Computing event-level weighted overlaps and best matches...")
    pairs = weighted_pair_overlap(annual_aligned, monthly_dec_aligned, area, annual_attr, monthly_dec_attr)
    pairs.to_csv(out_path / f"{candidate_name}_all_overlap_pairs.csv", index=False)
    best = best_matches_from_pairs(pairs)
    best.to_csv(out_path / f"{candidate_name}_annual_to_monthly_best_matches.csv", index=False)

    # Area time series diagnostics.
    ref_area_ts = py["ref_area_km2"].values
    cand_area_ts = py["cand_area_km2"].values
    area_corr = safe_corr(ref_area_ts, cand_area_ts, "pearson")
    area_spearman = safe_corr(ref_area_ts, cand_area_ts, "spearman")
    area_rmse = float(np.sqrt(np.nanmean((cand_area_ts - ref_area_ts) ** 2)))
    area_mae = float(np.nanmean(np.abs(cand_area_ts - ref_area_ts)))

    # Best-match diagnostics.
    if not best.empty:
        best_iou_mean = float(best["IoU"].mean())
        best_iou_median = float(best["IoU"].median())
        pct_iou_01 = float((best["IoU"] >= 0.1).mean())
        pct_iou_03 = float((best["IoU"] >= 0.3).mean())
        pct_iou_05 = float((best["IoU"] >= 0.5).mean())
        pct_annual_overlap_05 = float((best["OverlapFrac_Annual"] >= 0.5).mean())
    else:
        best_iou_mean = best_iou_median = pct_iou_01 = pct_iou_03 = pct_iou_05 = pct_annual_overlap_05 = np.nan

    dist = distribution_diagnostics(annual_attr, monthly_dec_attr)

    n_monthly_dec = int(monthly_dec_attr.shape[0])
    n_diff_native_frac = (monthly_native_n - annual_n) / annual_n if annual_n > 0 else np.nan
    n_diff_dec_frac = (n_monthly_dec - annual_n) / annual_n if annual_n > 0 else np.nan

    summary = {
        "candidate": candidate_name,
        "annual_n_events": annual_n,
        "monthly_native_n_events": monthly_native_n,
        "monthly_dec_n_events": n_monthly_dec,
        "native_event_count_diff_frac": n_diff_native_frac,
        "dec_event_count_diff_frac": n_diff_dec_frac,
        "years_compared": int(annual_aligned.sizes["year"]),
        **global_metrics,
        **any_month_metrics,
        "mean_yearly_IoU": float(py["IoU"].mean(skipna=True)),
        "median_yearly_IoU": float(py["IoU"].median(skipna=True)),
        "mean_yearly_F1": float(py["F1"].mean(skipna=True)),
        "area_ts_pearson_r": area_corr,
        "area_ts_spearman_r": area_spearman,
        "area_ts_RMSE_km2": area_rmse,
        "area_ts_MAE_km2": area_mae,
        "best_match_IoU_mean": best_iou_mean,
        "best_match_IoU_median": best_iou_median,
        "annual_events_best_IoU_ge_0p1": pct_iou_01,
        "annual_events_best_IoU_ge_0p3": pct_iou_03,
        "annual_events_best_IoU_ge_0p5": pct_iou_05,
        "annual_events_overlapfrac_ge_0p5": pct_annual_overlap_05,
        **dist,
    }

    # A transparent composite score for quick ranking. You can ignore or adjust it.
    summary["closeness_score"] = (
        0.30 * clipped01(summary["global_IoU"]) +
        0.25 * clipped01(summary["mean_yearly_IoU"]) +
        0.20 * clipped01(summary["best_match_IoU_median"]) +
        0.15 * clipped01(summary["area_ts_pearson_r"]) +
        0.10 * clipped01(1 - abs(summary["native_event_count_diff_frac"]))
    )

    pd.DataFrame([summary]).to_csv(out_path / f"{candidate_name}_summary.csv", index=False)
    print(f"Done: {candidate_name}")
    print(pd.DataFrame([summary]).T)
    return summary

def compare_many_candidates(
    annual_event_nc: str,
    monthly_candidates: Dict[str, str],
    out_dir: str,
    annual_var: str = "event_id",
    monthly_var: str = "event_id",
) -> pd.DataFrame:
    summaries = []
    for name, path in monthly_candidates.items():
        summaries.append(compare_one_candidate(
            annual_event_nc=annual_event_nc,
            monthly_event_nc=path,
            candidate_name=name,
            out_dir=out_dir,
            annual_var=annual_var,
            monthly_var=monthly_var,
        ))
    summary_df = pd.DataFrame(summaries).sort_values("closeness_score", ascending=False)
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    summary_df.to_csv(out_path / "candidate_summary_all.csv", index=False)
    print("\n===== Overall ranking =====")
    print(summary_df[[
        "candidate", "closeness_score", "annual_n_events", "monthly_native_n_events",
        "global_IoU", "mean_yearly_IoU", "best_match_IoU_median",
        "area_ts_pearson_r", "native_event_count_diff_frac"
    ]])
    return summary_df

if __name__ == "__main__":
    compare_many_candidates(
        annual_event_nc=ANNUAL_EVENT_NC,
        monthly_candidates=MONTHLY_CANDIDATES,
        out_dir=OUT_DIR,
        annual_var=ANNUAL_VAR,
        monthly_var=MONTHLY_VAR,
    )