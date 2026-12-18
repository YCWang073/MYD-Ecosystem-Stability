import os
import re
from pathlib import Path
import gc
from concurrent.futures import ProcessPoolExecutor, as_completed
import warnings
import numpy as np
import pandas as pd
import xarray as xr
from scipy.stats import linregress
from scipy.ndimage import find_objects
from tqdm import tqdm
import os
from itertools import product

def ensure_dir(path):
    Path(path).mkdir(parents=True, exist_ok=True)


def as_float_array(x):
    """Robustly convert stored list/ndarray/string to a 1-D float array."""
    if x is None:
        return np.array([], dtype=float)
    if isinstance(x, np.ndarray):
        return x.astype(float).ravel()
    if isinstance(x, (list, tuple)):
        return np.asarray(x, dtype=float).ravel()
    if isinstance(x, str):
        s = x.strip()
        if s == "" or s.lower() in {"nan", "none"}:
            return np.array([], dtype=float)
        s = s.replace("[", " ").replace("]", " ").replace(",", " ")
        vals = []
        for part in s.split():
            try:
                vals.append(float(part))
            except ValueError:
                pass
        return np.asarray(vals, dtype=float)
    try:
        return np.asarray(x, dtype=float).ravel()
    except Exception:
        return np.array([], dtype=float)


warnings.filterwarnings("ignore")
NDVI_INPUT = r"E:\MYD_And_ES\res\NDVI_MERGED.nc"
kNDVI_OUTPUT = r"E:\MYD_And_ES\res\kNDVI_MERGED.nc"


def extract_resilience_parameters(
    row,
    lag_months=18,
    recovery_threshold=0.0,
    stable_months=3,
    min_valid_ratio=0.8,
):
    """
    Extract Loss, T1 and T2 from one Event_ID x Pixel_ID sample.

    Definitions:
      full_series = Drought_Series + Recovery_Series
      loss search window = from local MYD start to local MYD end + lag_months
      Loss_raw = minimum kNDVI z-score within the loss search window
      Loss_abs = max(0, -Loss_raw)
      T1 = elapsed months from local MYD start to Loss_raw month
      T2 = first month after loss when kNDVI_z >= recovery_threshold for
           stable_months consecutive months
      unrecovered samples are right-censored and retain T2_censored_lowerbound
    """
    drought_series = as_float_array(row.get("Drought_Series", []))
    recovery_series = as_float_array(row.get("Recovery_Series", []))
    drought_len = int(row.get("Drought_Duration_Months", len(drought_series)))
    valid_ratio_full = row.get("Valid_Ratio_FullSeries", np.nan)
    try:
        valid_ratio_full = float(valid_ratio_full)
    except Exception:
        valid_ratio_full = np.nan

    base_empty = {
        "Loss_raw": np.nan,
        "Loss_abs": np.nan,
        "T1_Months": np.nan,
        "T2_Months": np.nan,
        "Is_Recovered": False,
        "t_loss_index": np.nan,
        "recovery_index": np.nan,
        "T2_censored_lowerbound": np.nan,
        "Available_PostMonths": 0,
        "Has_Sufficient_PostWindow": False,
        "Valid_Ratio_FullSeries_Used": valid_ratio_full,
        "Valid_Ratio_SearchWindow": np.nan,
        "QC_Flag": "empty_drought_series",
    }

    if drought_series.size == 0:
        return pd.Series(base_empty)

    full_series = np.concatenate([drought_series, recovery_series]).astype(float)
    if full_series.size == 0:
        out = base_empty.copy()
        out["QC_Flag"] = "empty_full_series"
        return pd.Series(out)

    search_end_idx = min(drought_len + int(lag_months), len(full_series))
    search_window = full_series[:search_end_idx]

    if search_window.size == 0:
        out = base_empty.copy()
        out["QC_Flag"] = "empty_search_window"
        return pd.Series(out)

    valid_mask = ~np.isnan(search_window)
    valid_ratio_search = float(np.mean(valid_mask)) if search_window.size > 0 else 0.0

    if np.sum(valid_mask) == 0:
        out = base_empty.copy()
        out.update({
            "Valid_Ratio_SearchWindow": valid_ratio_search,
            "QC_Flag": "all_nan_in_search_window",
        })
        return pd.Series(out)

    t_loss = int(np.nanargmin(search_window))
    loss_raw = float(search_window[t_loss])
    loss_abs = float(max(0.0, -loss_raw))
    T1 = int(t_loss)

    post_loss_series = full_series[t_loss + 1:]
    n_post = int(len(post_loss_series))
    has_sufficient_post = n_post >= int(stable_months)

    recovery_index = np.nan
    T2 = np.nan
    is_recovered = False

    if has_sufficient_post:
        for i in range(n_post - int(stable_months) + 1):
            window = post_loss_series[i:i + int(stable_months)]
            if np.any(np.isnan(window)):
                continue
            if np.all(window >= recovery_threshold):
                T2 = int(i + 1)
                recovery_index = int(t_loss + T2)
                is_recovered = True
                break

    T2_censored_lowerbound = np.nan if is_recovered else n_post

    qc_flags = []
    if pd.notna(valid_ratio_full) and valid_ratio_full < min_valid_ratio:
        qc_flags.append("low_valid_ratio_full_series")
    if valid_ratio_search < min_valid_ratio:
        qc_flags.append("low_valid_ratio_search_window")
    if loss_raw >= 0:
        qc_flags.append("non_negative_loss")
    if not has_sufficient_post:
        qc_flags.append("insufficient_post_window")

    qc_flag = "ok" if len(qc_flags) == 0 else ";".join(qc_flags)

    return pd.Series({
        "Loss_raw": loss_raw,
        "Loss_abs": loss_abs,
        "T1_Months": T1,
        "T2_Months": T2,
        "Is_Recovered": bool(is_recovered),
        "t_loss_index": t_loss,
        "recovery_index": recovery_index,
        "T2_censored_lowerbound": T2_censored_lowerbound,
        "Available_PostMonths": n_post,
        "Has_Sufficient_PostWindow": bool(has_sufficient_post),
        "Valid_Ratio_FullSeries_Used": valid_ratio_full,
        "Valid_Ratio_SearchWindow": valid_ratio_search,
        "QC_Flag": qc_flag,
    })


def compute_stability_metrics(
    df,
    eco_threshold_main=-0.10,
    min_duration_main=12,
    require_contiguous_main=True,
):
    """
    Compute Rt and Rs.

    Rt_Resistance = T1 / Loss_abs.
    Rs_Resilience_observed = Loss_abs / T2, only for recovered samples.
    Rs_Resilience_for_state = Loss_abs / T2_for_state, where T2_for_state is
                              actual T2 if recovered, otherwise censored lower-bound.
    The latter keeps unrecovered samples in stability-state classification.
    """
    df = df.copy()

    for c in ["Loss_abs", "T1_Months", "T2_Months", "T2_censored_lowerbound", "Loss_raw"]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")

    df["Rt_Resistance"] = np.where(
        (df["Loss_abs"].notna()) & (df["Loss_abs"] > 0) & (df["T1_Months"].notna()),
        df["T1_Months"] / df["Loss_abs"],
        np.nan,
    )

    df["Rs_Resilience_observed"] = np.where(
        (df["Is_Recovered"] == True) &
        (df["Loss_abs"].notna()) & (df["Loss_abs"] > 0) &
        (df["T2_Months"].notna()) & (df["T2_Months"] > 0),
        df["Loss_abs"] / df["T2_Months"],
        np.nan,
    )

    df["T2_for_state"] = np.where(
        df["Is_Recovered"] == True,
        df["T2_Months"],
        df["T2_censored_lowerbound"],
    )

    df["Rs_Resilience_for_state"] = np.where(
        (df["Loss_abs"].notna()) & (df["Loss_abs"] > 0) &
        (pd.to_numeric(df["T2_for_state"], errors="coerce").notna()) &
        (pd.to_numeric(df["T2_for_state"], errors="coerce") > 0),
        df["Loss_abs"] / df["T2_for_state"],
        np.nan,
    )

    metric_cols = [
        "Loss_raw",
        "Loss_abs",
        "T1_Months",
        "T2_Months",
        "T2_censored_lowerbound",
        "T2_for_state",
        "Rt_Resistance",
        "Rs_Resilience_observed",
        "Rs_Resilience_for_state",
    ]

    for col in metric_cols:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    num_cols = df.select_dtypes(include=[np.number]).columns
    df.loc[:, num_cols] = df.loc[:, num_cols].replace([np.inf, -np.inf], np.nan)

    # Analysis flags
    qc_ok = df["QC_Flag"].astype(str).eq("ok")
    has_ecological_damage = df["Loss_raw"] <= float(eco_threshold_main)
    long_enough = df["Drought_Duration_Months"] >= int(min_duration_main)

    if require_contiguous_main and "Is_Contiguous_In_Event" in df.columns:
        contiguous_ok = df["Is_Contiguous_In_Event"].astype(bool)
    else:
        contiguous_ok = pd.Series(True, index=df.index)

    df["For_Rt_Analysis"] = (
        qc_ok & has_ecological_damage & long_enough & contiguous_ok &
        df["Rt_Resistance"].notna()
    )

    df["For_Rs_ObservedAnalysis"] = (
        df["For_Rt_Analysis"] &
        (df["Is_Recovered"] == True) &
        df["Rs_Resilience_observed"].notna()
    )

    df["For_State_Analysis"] = (
        df["For_Rt_Analysis"] &
        df["Rs_Resilience_for_state"].notna()
    )

    df["Is_Unrecovered_ForState"] = df["For_State_Analysis"] & (df["Is_Recovered"] == False)

    # Log versions for robust plotting/modeling, not used by default in quadrant classification
    df["log_Rt_Resistance"] = np.log1p(df["Rt_Resistance"])
    df["log_Rs_Resilience_for_state"] = np.log1p(df["Rs_Resilience_for_state"])

    return df


def summarize_pixel_table(df, scheme_name):
    """Create one-row QC summary for one parameter scheme."""
    out = {"scheme": scheme_name}
    out["n_total"] = len(df)
    out["n_events_total"] = df["Event_ID"].nunique() if "Event_ID" in df.columns else np.nan
    out["qc_ok_ratio"] = float(np.mean(df["QC_Flag"].astype(str).eq("ok"))) if len(df) else np.nan
    out["n_for_state"] = int(df["For_State_Analysis"].sum()) if "For_State_Analysis" in df.columns else 0
    out["n_events_for_state"] = df.loc[df["For_State_Analysis"], "Event_ID"].nunique() if "Event_ID" in df.columns else np.nan
    out["for_state_ratio"] = out["n_for_state"] / len(df) if len(df) else np.nan

    sub = df[df["For_State_Analysis"]].copy()
    if len(sub) == 0:
        for k in [
            "loss_median", "T1_median", "T2_observed_median", "T2_for_state_median",
            "Rt_median", "Rs_for_state_median", "recovered_ratio", "unrecovered_ratio",
            "loss_after_event_ratio",
        ]:
            out[k] = np.nan
        return pd.Series(out)

    out["loss_median"] = sub["Loss_abs"].median()
    out["loss_mean"] = sub["Loss_abs"].mean()
    out["T1_median"] = sub["T1_Months"].median()
    out["T2_observed_median"] = sub.loc[sub["Is_Recovered"] == True, "T2_Months"].median()
    out["T2_for_state_median"] = sub["T2_for_state"].median()
    out["Rt_median"] = sub["Rt_Resistance"].median()
    out["Rs_observed_median"] = sub["Rs_Resilience_observed"].median()
    out["Rs_for_state_median"] = sub["Rs_Resilience_for_state"].median()
    out["recovered_ratio"] = float(np.mean(sub["Is_Recovered"] == True))
    out["unrecovered_ratio"] = float(np.mean(sub["Is_Recovered"] == False))
    if "Drought_Duration_Months" in sub.columns:
        out["loss_after_event_ratio"] = float(np.mean(sub["t_loss_index"] >= sub["Drought_Duration_Months"]))
    else:
        out["loss_after_event_ratio"] = np.nan
    out["median_available_postmonths"] = sub["Available_PostMonths"].median()
    return pd.Series(out)


def _process_scheme_chunk(args):
    """
    Worker for one chunk of Event_ID x Pixel_ID samples.
    Must be top-level for multiprocessing.
    """
    (
        df_chunk,
        lag_months,
        recovery_threshold,
        stable_months,
        min_valid_ratio,
        eco_threshold_main,
        min_duration_main,
        require_contiguous_main,
    ) = args

    params = df_chunk.apply(
        extract_resilience_parameters,
        axis=1,
        lag_months=lag_months,
        recovery_threshold=recovery_threshold,
        stable_months=stable_months,
        min_valid_ratio=min_valid_ratio,
    )

    # 不保留大数组列，降低内存
    drop_cols = [c for c in ["Drought_Series", "Recovery_Series"] if c in df_chunk.columns]
    base = df_chunk.drop(columns=drop_cols).reset_index(drop=True)

    df_out = pd.concat([base, params.reset_index(drop=True)], axis=1)

    df_out = compute_stability_metrics(
        df_out,
        eco_threshold_main=eco_threshold_main,
        min_duration_main=min_duration_main,
        require_contiguous_main=require_contiguous_main,
    )

    return df_out


def run_one_scheme(
    df_input,
    out_dir,
    scheme_name,
    lag_months=18,
    recovery_threshold=0.0,
    stable_months=3,
    min_valid_ratio=0.8,
    eco_threshold_main=-0.10,
    min_duration_main=12,
    require_contiguous_main=True,
    save_detail=True,
    n_jobs=1,
    chunk_size=20000,
    return_df=True,
    pbar=None,
):
    ensure_dir(out_dir)
    print(f"\n===== Running scheme: {scheme_name} =====")

    df = df_input
    print(f"Input samples: {len(df):,}")

    args_common = (
        lag_months,
        recovery_threshold,
        stable_months,
        min_valid_ratio,
        eco_threshold_main,
        min_duration_main,
        require_contiguous_main,
    )

    chunks_out = []

    if n_jobs is None or int(n_jobs) <= 1:
        # 串行分块
        for start in range(0, len(df), chunk_size):
            df_chunk = df.iloc[start:start + chunk_size].copy()
            out_chunk = _process_scheme_chunk((df_chunk, *args_common))
            chunks_out.append(out_chunk)

            del df_chunk, out_chunk
            gc.collect()

            if pbar is not None:
                pbar.update(1)

    else:
        # 并行分块
        n_jobs = int(n_jobs)
        tasks = []

        for start in range(0, len(df), chunk_size):
            df_chunk = df.iloc[start:start + chunk_size].copy()
            tasks.append((df_chunk, *args_common))

        with ProcessPoolExecutor(max_workers=n_jobs) as executor:
            futures = [executor.submit(_process_scheme_chunk, task) for task in tasks]

            for fut in as_completed(futures):
                chunks_out.append(fut.result())

                if pbar is not None:
                    pbar.update(1)

        del tasks, futures
        gc.collect()

    df_out = pd.concat(chunks_out, ignore_index=True)
    del chunks_out
    gc.collect()

    # 记录 scheme 参数
    df_out["Scheme"] = scheme_name
    df_out["Param_lag_months"] = lag_months
    df_out["Param_recovery_threshold"] = recovery_threshold
    df_out["Param_stable_months"] = stable_months
    df_out["Param_min_valid_ratio"] = min_valid_ratio
    df_out["Param_eco_threshold_main"] = eco_threshold_main
    df_out["Param_min_duration_main"] = min_duration_main
    df_out["Param_require_contiguous_main"] = require_contiguous_main

    summary = summarize_pixel_table(df_out, scheme_name)

    for k, v in {
        "lag_months": lag_months,
        "recovery_threshold": recovery_threshold,
        "stable_months": stable_months,
        "min_valid_ratio": min_valid_ratio,
        "eco_threshold_main": eco_threshold_main,
        "min_duration_main": min_duration_main,
        "require_contiguous_main": require_contiguous_main,
    }.items():
        summary[k] = v

    detail_csv = os.path.join(out_dir, f"{scheme_name}_pixel_stability.csv")

    if save_detail:
        df_out.to_csv(detail_csv, index=False, encoding="utf-8-sig")
        print(f"Saved detail table: {detail_csv}")

    summary["detail_csv"] = detail_csv

    if not return_df:
        del df_out
        gc.collect()
        return None, summary

    return df_out, summary


def build_scheme_grid(
    lag_months_list=(12, 18, 24, 30, 36),
    recovery_threshold_list=(-0.5, -0.25, 0.0),
    stable_months_list=(2, 3),
    eco_threshold_main_list=(-0.10,),
    min_duration_main_list=(12,),
    min_valid_ratio=0.8,
    require_contiguous_main=True,
):
    schemes = {}
    for lag, rec_thr, stable, eco_thr, min_dur in product(
        lag_months_list,
        recovery_threshold_list,
        stable_months_list,
        eco_threshold_main_list,
        min_duration_main_list
    ):
        name = f"lag{lag}_rec{str(rec_thr).replace('-', 'm').replace('.', 'p')}_stable{stable}_eco{str(eco_thr).replace('-', 'm').replace('.', 'p')}_mindur{min_dur}"
        schemes[name] = {
            "lag_months": lag,
            "recovery_threshold": rec_thr,
            "stable_months": stable,
            "min_valid_ratio": min_valid_ratio,
            "eco_threshold_main": eco_thr,
            "min_duration_main": min_dur,
            "require_contiguous_main": require_contiguous_main,
        }
    return schemes


def run_scheme_screening(
    input_pkl,
    out_dir,
    schemes,
    save_all_details=False,
    n_jobs=1,
    chunk_size=20000,
):
    ensure_dir(out_dir)

    print(f"Loading input pickle once: {input_pkl}")
    df_input = pd.read_pickle(input_pkl)
    n_samples = len(df_input)
    print(f"Loaded samples: {n_samples:,}")

    n_chunks_per_scheme = int(np.ceil(n_samples / chunk_size))
    total_chunks = n_chunks_per_scheme * len(schemes)

    print(f"Number of schemes: {len(schemes)}")
    print(f"Chunks per scheme: {n_chunks_per_scheme}")
    print(f"Total chunks: {total_chunks}")

    summaries = []

    with tqdm(total=total_chunks, desc="All schemes", unit="chunk") as pbar:
        for name, pars in schemes.items():
            df_tmp, summary = run_one_scheme(
                df_input=df_input,
                out_dir=out_dir,
                scheme_name=name,
                save_detail=save_all_details,
                n_jobs=n_jobs,
                chunk_size=chunk_size,
                return_df=save_all_details,
                pbar=pbar,
                **pars,
            )

            summaries.append(summary)

            if df_tmp is not None:
                del df_tmp

            gc.collect()

    df_summary = pd.DataFrame(summaries)

    summary_csv = os.path.join(out_dir, "scheme_screening_summary.csv")
    df_summary.to_csv(summary_csv, index=False, encoding="utf-8-sig")

    print(f"\nSaved scheme screening summary: {summary_csv}")

    del df_input
    gc.collect()

    return df_summary


def classify_stability_quadrants_global(
    df,
    rt_col="Rt_Resistance",
    rs_col="Rs_Resilience_for_state",
    use_only_state_ready=True,
):
    """
    Global-median quadrant classification. No AI-zone grouping.
    Uses Rs_for_state by default, so unrecovered samples can enter low-resilience state.
    """
    df = df.copy()
    if use_only_state_ready and "For_State_Analysis" in df.columns:
        ref = df[df["For_State_Analysis"]].copy()
    else:
        ref = df.copy()

    rt_thr = ref[rt_col].median(skipna=True)
    rs_thr = ref[rs_col].median(skipna=True)

    df["Rt_GlobalThreshold"] = rt_thr
    df["Rs_GlobalThreshold"] = rs_thr
    df["Stability_Quadrant"] = np.nan

    valid = df[rt_col].notna() & df[rs_col].notna()
    hh = valid & (df[rt_col] >= rt_thr) & (df[rs_col] >= rs_thr)
    hl = valid & (df[rt_col] >= rt_thr) & (df[rs_col] < rs_thr)
    lh = valid & (df[rt_col] < rt_thr) & (df[rs_col] >= rs_thr)
    ll = valid & (df[rt_col] < rt_thr) & (df[rs_col] < rs_thr)

    df.loc[hh, "Stability_Quadrant"] = "HH"
    df.loc[hl, "Stability_Quadrant"] = "HL"
    df.loc[lh, "Stability_Quadrant"] = "LH"
    df.loc[ll, "Stability_Quadrant"] = "LL"

    df["LowLow"] = df["Stability_Quadrant"].eq("LL").astype(int)
    return df, rt_thr, rs_thr


def weighted_mean(x, w):
    x = pd.to_numeric(x, errors="coerce")
    w = pd.to_numeric(w, errors="coerce")
    mask = x.notna() & w.notna() & (w > 0)
    if mask.sum() == 0:
        return np.nan
    return float(np.average(x[mask], weights=w[mask]))


def aggregate_to_event_level_global(
    pixel_df_or_csv,
    output_event_csv,
    output_event_with_dose_csv=None,
    dose_csv=None,
    use_only_state_ready=True,
    rt_col="Rt_Resistance",
    rs_col="Rs_Resilience_for_state",
):
    """
    Aggregate Event_ID x Pixel_ID table to Event_ID table.
    Quadrants are classified using global medians.
    Weighted ratios use cos(latitude) as pixel-area proxy.
    """
    if isinstance(pixel_df_or_csv, (str, Path)):
        df = pd.read_csv(pixel_df_or_csv)
    else:
        df = pixel_df_or_csv.copy()

    if use_only_state_ready:
        df_use = df[df["For_State_Analysis"]].copy()
    else:
        df_use = df.copy()

    if len(df_use) == 0:
        raise ValueError("No samples available for event-level aggregation.")

    df_quad, rt_thr, rs_thr = classify_stability_quadrants_global(
        df_use,
        rt_col=rt_col,
        rs_col=rs_col,
        use_only_state_ready=False,
    )

    if "Lat" not in df_quad.columns:
        df_quad["Area_Weight"] = 1.0
    else:
        df_quad["Area_Weight"] = np.cos(np.deg2rad(pd.to_numeric(df_quad["Lat"], errors="coerce")))
        df_quad.loc[~np.isfinite(df_quad["Area_Weight"]) | (df_quad["Area_Weight"] <= 0), "Area_Weight"] = np.nan

    rows = []
    for eid, g in tqdm(df_quad.groupby("Event_ID"), desc="aggregate events"):
        w = g["Area_Weight"]
        total_w = w.sum(skipna=True)
        if pd.isna(total_w) or total_w <= 0:
            total_w = len(g)
            w = pd.Series(np.ones(len(g)), index=g.index)

        row = {
            "Event_ID": eid,
            "Pixel_Count": int(len(g)),
            "AreaWeight_Sum": float(total_w),
            "Rt_GlobalThreshold": rt_thr,
            "Rs_GlobalThreshold": rs_thr,
        }

        for c in ["Event_Start_Date_Global", "Event_End_Date_Global", "Event_Duration_Months_Global"]:
            if c in g.columns:
                row[c] = g[c].iloc[0]

        row["Recovered_Pixel_Count"] = int((g["Is_Recovered"] == True).sum())
        row["Unrecovered_Pixel_Count"] = int((g["Is_Recovered"] == False).sum())
        row["Recovered_Ratio"] = row["Recovered_Pixel_Count"] / row["Pixel_Count"]
        row["Unrecovered_Ratio"] = row["Unrecovered_Pixel_Count"] / row["Pixel_Count"]

        row["Recovered_Ratio_w"] = float(w[g["Is_Recovered"] == True].sum() / total_w)
        row["Unrecovered_Ratio_w"] = float(w[g["Is_Recovered"] == False].sum() / total_w)

        for var in ["Loss_abs", "T1_Months", "T2_Months", "T2_for_state", rt_col, "Rs_Resilience_observed", rs_col]:
            if var in g.columns:
                row[f"{var}_mean"] = pd.to_numeric(g[var], errors="coerce").mean()
                row[f"{var}_median"] = pd.to_numeric(g[var], errors="coerce").median()
                row[f"{var}_wmean"] = weighted_mean(g[var], w)

        # Quadrant counts and ratios
        for q in ["HH", "HL", "LH", "LL"]:
            mask_q = g["Stability_Quadrant"].eq(q)
            row[f"{q}_Count"] = int(mask_q.sum())
            row[f"{q}_Ratio"] = row[f"{q}_Count"] / row["Pixel_Count"]
            row[f"{q}_Ratio_w"] = float(w[mask_q].sum() / total_w)

        ratio_cols = ["HH_Ratio_w", "HL_Ratio_w", "LH_Ratio_w", "LL_Ratio_w"]
        row["Dominant_Stability_Type_w"] = max(ratio_cols, key=lambda c: row[c]).replace("_Ratio_w", "")
        rows.append(row)

    df_event = pd.DataFrame(rows)
    ensure_dir(os.path.dirname(output_event_csv))
    df_event.to_csv(output_event_csv, index=False, encoding="utf-8-sig")
    print(f"Saved event-level stability table: {output_event_csv}")

    if dose_csv is not None and output_event_with_dose_csv is not None:
        df_dose = pd.read_csv(dose_csv)
        if "Event_ID" not in df_dose.columns:
            raise ValueError("dose_csv must contain Event_ID")
        df_merge = df_event.merge(df_dose, on="Event_ID", how="left")
        df_merge.to_csv(output_event_with_dose_csv, index=False, encoding="utf-8-sig")
        print(f"Saved event-level stability + dose table: {output_event_with_dose_csv}")
        return df_event, df_merge

    return df_event, None

if __name__ == '__main__':
    schemes = build_scheme_grid(
        lag_months_list=(12, 18, 24, 30, 36),
        recovery_threshold_list=(-0.5, -0.25, 0.0),
        stable_months_list=(3, 6, 9, 12),
        eco_threshold_main_list=(-0.05, -0.10, -0.15),
        min_duration_main_list=(3, 6, 9, 12),
        min_valid_ratio=0.8,
        require_contiguous_main=True,
    )
    INPUT_PKL = r"E:\MYD_And_ES\res\valid_eco_drought_pixels.pkl"
    OUT_DIR = r"E:\MYD_And_ES\res\scheme_runs_from_step35"

    # Set save_all_details=False for fast screening.
    df_screen = run_scheme_screening(INPUT_PKL, OUT_DIR, schemes, save_all_details=False, n_jobs=10, chunk_size=10000,)