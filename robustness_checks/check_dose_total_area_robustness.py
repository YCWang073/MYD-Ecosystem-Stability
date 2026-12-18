from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
import xarray as xr


ROOT = Path(__file__).resolve().parents[1]

EVENT_NC = ROOT / "res" / "MYD_Event.nc"
SPEI_NC = ROOT / "res" / "SPEI_MERGED.nc"
EVENT_ATTR_CSV = ROOT / "res" / "MYD_Event_Attr.csv"
EVENT_LEVEL_CSV = (
    ROOT
    / "res"
    / "selected_scheme_runs"
    / "B_lag18_rec0p0_stable3_ecom0p05_mindur6_event_level_global_quadrant_with_dose.csv"
)
EVENT_ZONE_CSV = ROOT / "res" / "threshold_detection_diagnostics" / "B_event_zone_level_with_dose.csv"
OUT_DIR = ROOT / "res" / "threshold_detection_diagnostics"

MIN_PIXEL_COUNT = 5
EPS = 1.0e-4


RATIO_COLS = [
    "LL_Ratio_w",
    "Unrecovered_Ratio_w",
    "HH_Ratio_w",
    "HL_Ratio_w",
    "LH_Ratio_w",
    "Recovered_Ratio_w",
]

MULTI_RESPONSE_CONFIG = [
    ("LL_Ratio_w", "logit"),
    ("Unrecovered_Ratio_w", "logit"),
    ("HH_Ratio_w", "logit"),
    ("Loss_abs_wmean", "none"),
    ("T2_for_state_wmean", "none"),
    ("Rt_Resistance_wmean", "none"),
    ("Rs_Resilience_for_state_wmean", "none"),
]

ZONE_RESPONSE_CONFIG = [
    ("LL_Ratio_w", "logit"),
    ("LH_Ratio_w", "logit"),
    ("HH_Ratio_w", "logit"),
    ("HL_Ratio_w", "logit"),
    ("Loss_abs_wmean", "none"),
    ("Rt_Resistance_wmean", "none"),
    ("Rs_Resilience_for_state_wmean", "none"),
    ("T2_for_state_wmean", "none"),
    ("Unrecovered_Ratio_w", "logit"),
]


def require_columns(df: pd.DataFrame, columns: list[str], table_name: str) -> None:
    missing = [col for col in columns if col not in df.columns]
    if missing:
        raise ValueError(f"{table_name} missing required columns: {missing}")


def dataframe_to_markdown(df: pd.DataFrame, index: bool = False) -> str:
    """Small local markdown table writer to avoid depending on pandas[tabulate]."""
    table = df.copy()
    if index:
        table = table.reset_index()
    columns = [str(col) for col in table.columns]

    def fmt(value: object) -> str:
        if pd.isna(value):
            return ""
        if isinstance(value, (float, np.floating)):
            if np.isfinite(value):
                return f"{float(value):.6g}"
            return str(value)
        return str(value)

    lines = [
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join(["---"] * len(columns)) + " |",
    ]
    for _, row in table.iterrows():
        lines.append("| " + " | ".join(fmt(row[col]) for col in table.columns) + " |")
    return "\n".join(lines)


def cell_area_by_lat(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    """Return 2-D lon-lat cell areas in km2 for a regular geographic grid."""
    radius_km = 6371.0
    lat = np.asarray(lat, dtype=float)
    lon = np.asarray(lon, dtype=float)
    dlat = abs(float(np.nanmedian(np.diff(lat)))) if len(lat) > 1 else 0.5
    dlon = abs(float(np.nanmedian(np.diff(lon)))) if len(lon) > 1 else 0.5
    area_lat = (
        radius_km**2
        * np.deg2rad(dlat)
        * np.deg2rad(dlon)
        * np.cos(np.deg2rad(lat))
    )
    return np.repeat(area_lat[:, None], len(lon), axis=1)


def compute_area_weighted_event_dose(force: bool = False) -> pd.DataFrame:
    out_csv = OUT_DIR / "C1_area_weighted_event_dose.csv"
    if out_csv.exists() and not force:
        return pd.read_csv(out_csv)

    attr = pd.read_csv(EVENT_ATTR_CSV)
    require_columns(attr, ["Event_ID", "I_sum_abs"], "event attribute table")
    max_id = int(pd.to_numeric(attr["Event_ID"], errors="coerce").max())

    sum_abs = np.zeros(max_id + 1, dtype=np.float64)
    sum_area_abs = np.zeros(max_id + 1, dtype=np.float64)
    voxel_count = np.zeros(max_id + 1, dtype=np.int64)
    area_time_km2_month = np.zeros(max_id + 1, dtype=np.float64)

    with xr.open_dataset(EVENT_NC) as event_ds, xr.open_dataset(SPEI_NC) as spei_ds:
        event_da = event_ds["event_id"]
        spei_da = spei_ds["spei"]
        event_da, spei_da = xr.align(event_da, spei_da, join="exact")

        lat = event_da["lat"].to_numpy()
        lon = event_da["lon"].to_numpy()
        area = cell_area_by_lat(lat, lon)

        n_time = int(event_da.sizes["time"])
        for t in range(n_time):
            event = event_da.isel(time=t).to_numpy()
            spei = spei_da.isel(time=t).to_numpy()
            valid = (event > 0) & np.isfinite(event) & np.isfinite(spei)
            if not np.any(valid):
                continue

            ids = event[valid].astype(np.int64)
            abs_spei = np.abs(spei[valid].astype(np.float64))
            area_valid = area[valid]

            sum_abs += np.bincount(ids, weights=abs_spei, minlength=max_id + 1)[: max_id + 1]
            sum_area_abs += np.bincount(ids, weights=abs_spei * area_valid, minlength=max_id + 1)[: max_id + 1]
            voxel_count += np.bincount(ids, minlength=max_id + 1)[: max_id + 1].astype(np.int64)
            area_time_km2_month += np.bincount(ids, weights=area_valid, minlength=max_id + 1)[: max_id + 1]

            if (t + 1) % 50 == 0 or (t + 1) == n_time:
                print(f"Processed {t + 1}/{n_time} monthly event slices")

    out = pd.DataFrame(
        {
            "Event_ID": np.arange(max_id + 1, dtype=int),
            "I_sum_abs_recomputed": sum_abs,
            "I_sum_area_abs": sum_area_abs,
            "Volume_Voxels_recomputed": voxel_count,
            "AreaTime_km2_month": area_time_km2_month,
        }
    )
    out = out[out["Event_ID"] > 0].copy()
    out["Dose_Total_recomputed"] = np.log1p(out["I_sum_abs_recomputed"])
    out["Dose_Total_area"] = np.log1p(out["I_sum_area_abs"])

    out = attr[["Event_ID", "I_sum_abs", "Volume_Voxels"]].merge(out, on="Event_ID", how="left")
    out["I_sum_abs_diff_recomputed_minus_original"] = out["I_sum_abs_recomputed"] - out["I_sum_abs"]
    out["I_sum_abs_relative_diff"] = out["I_sum_abs_diff_recomputed_minus_original"] / out["I_sum_abs"].replace(0, np.nan)
    out["Volume_Voxels_diff_recomputed_minus_original"] = out["Volume_Voxels_recomputed"] - out["Volume_Voxels"]

    out.to_csv(out_csv, index=False, encoding="utf-8-sig")
    return out


def add_dose_columns(df: pd.DataFrame) -> pd.DataFrame:
    out = df.replace([np.inf, -np.inf], np.nan).copy()
    require_columns(
        out,
        ["I_sum_abs", "I_mean_abs", "I_max_abs", "Duration_Months", "Volume_Voxels", "Max_Area_km2"],
        "event-level table",
    )

    for col in [
        "I_sum_abs",
        "I_mean_abs",
        "I_max_abs",
        "Duration_Months",
        "Volume_Voxels",
        "Max_Area_km2",
        "I_sum_area_abs",
    ]:
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce")

    out["Dose_Total"] = np.log1p(out["I_sum_abs"])
    out["Dose_Total_area"] = np.log1p(out["I_sum_area_abs"])
    out["Dose_ID"] = out["I_mean_abs"] * out["Duration_Months"]
    out["Dose_VolumeIntensity"] = np.log1p(out["I_mean_abs"] * out["Volume_Voxels"])
    out["Dose_AreaTimeIntensity"] = np.log1p(
        out["I_mean_abs"] * out["Duration_Months"] * out["Max_Area_km2"]
    )
    out["log_I_sum_abs"] = np.log1p(out["I_sum_abs"])
    out["log_Volume"] = np.log1p(out["Volume_Voxels"])
    out["log_Max_Area"] = np.log1p(out["Max_Area_km2"])

    for col in RATIO_COLS:
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce").clip(0, 1)
    return out


def prepare_global_threshold_df(df: pd.DataFrame, min_pixel_count: int = MIN_PIXEL_COUNT) -> pd.DataFrame:
    out = add_dose_columns(df)
    require_columns(out, ["Pixel_Count"], "event-level table")
    out["Pixel_Count"] = pd.to_numeric(out["Pixel_Count"], errors="coerce")
    return out[out["Pixel_Count"] >= min_pixel_count].copy()


def safe_logit(values: np.ndarray, eps: float = EPS) -> np.ndarray:
    y = np.asarray(values, dtype=float)
    y = np.clip(y, eps, 1.0 - eps)
    return np.log(y / (1.0 - y))


def fit_linear_model(
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    weight_col: str | None = None,
    transform_y: str = "logit",
) -> dict[str, object]:
    cols = [x_col, y_col] + ([weight_col] if weight_col else [])
    data = df[cols].replace([np.inf, -np.inf], np.nan).dropna().copy()
    x = data[x_col].to_numpy(dtype=float)
    y_raw = data[y_col].to_numpy(dtype=float)
    y = safe_logit(y_raw) if transform_y == "logit" else y_raw
    x_design = sm.add_constant(x)

    if weight_col:
        weights = data[weight_col].to_numpy(dtype=float)
        model = sm.WLS(y, x_design, weights=weights)
    else:
        model = sm.OLS(y, x_design)
    result = model.fit()
    return {
        "model": result,
        "n": len(data),
        "aic": float(result.aic),
        "bic": float(result.bic),
        "slope": float(result.params[1]),
        "p_slope": float(result.pvalues[1]),
    }


def fit_piecewise_model(
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    weight_col: str | None = None,
    transform_y: str = "logit",
    q_low: float = 0.10,
    q_high: float = 0.90,
    n_grid: int = 80,
) -> dict[str, object]:
    cols = [x_col, y_col] + ([weight_col] if weight_col else [])
    data = df[cols].replace([np.inf, -np.inf], np.nan).dropna().copy()
    x = data[x_col].to_numpy(dtype=float)
    y_raw = data[y_col].to_numpy(dtype=float)
    y = safe_logit(y_raw) if transform_y == "logit" else y_raw
    weights = data[weight_col].to_numpy(dtype=float) if weight_col else None

    candidates = np.unique(np.quantile(x, np.linspace(q_low, q_high, n_grid)))
    best: dict[str, object] | None = None

    for threshold in candidates:
        hinge = np.maximum(0.0, x - threshold)
        x_design = np.column_stack([np.ones_like(x), x, hinge])
        model = sm.WLS(y, x_design, weights=weights) if weights is not None else sm.OLS(y, x_design)
        result = model.fit()
        out = {
            "threshold": float(threshold),
            "model": result,
            "aic": float(result.aic),
            "bic": float(result.bic),
            "slope_before": float(result.params[1]),
            "slope_change": float(result.params[2]),
            "slope_after": float(result.params[1] + result.params[2]),
            "p_slope_change": float(result.pvalues[2]),
            "n": len(data),
        }
        if best is None or float(out["aic"]) < float(best["aic"]):
            best = out

    if best is None:
        raise RuntimeError(f"No threshold candidates for {x_col} -> {y_col}")
    return best


def compare_linear_vs_piecewise(
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    weight_col: str | None = None,
    transform_y: str = "logit",
) -> dict[str, object]:
    linear = fit_linear_model(df, x_col, y_col, weight_col, transform_y)
    piecewise = fit_piecewise_model(df, x_col, y_col, weight_col, transform_y)
    return {
        "x_col": x_col,
        "y_col": y_col,
        "weight_col": weight_col,
        "transform_y": transform_y,
        "n": linear["n"],
        "linear_aic": linear["aic"],
        "piecewise_aic": piecewise["aic"],
        "delta_aic_linear_minus_piecewise": float(linear["aic"] - piecewise["aic"]),
        "linear_bic": linear["bic"],
        "piecewise_bic": piecewise["bic"],
        "delta_bic_linear_minus_piecewise": float(linear["bic"] - piecewise["bic"]),
        "threshold": piecewise["threshold"],
        "linear_slope": linear["slope"],
        "linear_p_slope": linear["p_slope"],
        "slope_before": piecewise["slope_before"],
        "slope_after": piecewise["slope_after"],
        "slope_change": piecewise["slope_change"],
        "p_slope_change": piecewise["p_slope_change"],
    }


def bootstrap_threshold(
    df: pd.DataFrame,
    x_col: str,
    y_col: str,
    weight_col: str | None = None,
    transform_y: str = "logit",
    n_boot: int = 500,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(random_state)
    cols = [x_col, y_col] + ([weight_col] if weight_col else [])
    data = df[cols].replace([np.inf, -np.inf], np.nan).dropna().copy()
    n = len(data)
    rows = []
    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        boot = data.iloc[idx].copy()
        try:
            result = compare_linear_vs_piecewise(boot, x_col, y_col, weight_col, transform_y)
            rows.append(
                {
                    "threshold": result["threshold"],
                    "delta_aic": result["delta_aic_linear_minus_piecewise"],
                    "slope_change": result["slope_change"],
                }
            )
        except Exception as exc:
            rows.append({"threshold": np.nan, "delta_aic": np.nan, "slope_change": np.nan, "error": str(exc)})
        if (i + 1) % 100 == 0 or (i + 1) == n_boot:
            print(f"Bootstrap {x_col}: {i + 1}/{n_boot}")

    raw = pd.DataFrame(rows)
    ok = raw.dropna(subset=["threshold", "delta_aic", "slope_change"])
    summary = pd.DataFrame(
        [
            {
                "x_col": x_col,
                "y_col": y_col,
                "n_boot_requested": n_boot,
                "n_boot_success": int(len(ok)),
                "threshold_median": ok["threshold"].median(),
                "threshold_q025": ok["threshold"].quantile(0.025),
                "threshold_q975": ok["threshold"].quantile(0.975),
                "delta_aic_median": ok["delta_aic"].median(),
                "delta_aic_q025": ok["delta_aic"].quantile(0.025),
                "delta_aic_q975": ok["delta_aic"].quantile(0.975),
                "share_delta_aic_gt_2": float((ok["delta_aic"] > 2).mean()),
                "share_delta_aic_gt_10": float((ok["delta_aic"] > 10).mean()),
                "slope_change_median": ok["slope_change"].median(),
            }
        ]
    )
    return raw, summary


def weighted_mean(values: pd.Series, weights: pd.Series) -> float:
    x = pd.to_numeric(values, errors="coerce").to_numpy(dtype=float)
    w = pd.to_numeric(weights, errors="coerce").to_numpy(dtype=float)
    valid = np.isfinite(x) & np.isfinite(w) & (w > 0)
    if valid.sum() == 0:
        return np.nan
    return float(np.average(x[valid], weights=w[valid]))


def compare_before_after_threshold(df: pd.DataFrame, x_col: str, threshold: float) -> pd.DataFrame:
    work = df.copy()
    work["Threshold_Group"] = np.where(work[x_col] <= threshold, "Below", "Above")
    metrics = [
        "LL_Ratio_w",
        "Unrecovered_Ratio_w",
        "HH_Ratio_w",
        "LH_Ratio_w",
        "HL_Ratio_w",
        "Loss_abs_wmean",
        "T2_for_state_wmean",
        "Rt_Resistance_wmean",
        "Rs_Resilience_for_state_wmean",
    ]
    rows = []
    for metric in metrics:
        if metric not in work.columns:
            continue
        below = work.loc[work["Threshold_Group"] == "Below"]
        above = work.loc[work["Threshold_Group"] == "Above"]
        rows.append(
            {
                "x_col": x_col,
                "threshold": threshold,
                "metric": metric,
                "below_n": int(below[metric].notna().sum()),
                "above_n": int(above[metric].notna().sum()),
                "below_mean": pd.to_numeric(below[metric], errors="coerce").mean(),
                "above_mean": pd.to_numeric(above[metric], errors="coerce").mean(),
                "above_minus_below_mean": pd.to_numeric(above[metric], errors="coerce").mean()
                - pd.to_numeric(below[metric], errors="coerce").mean(),
                "below_weighted_mean": weighted_mean(below[metric], below["AreaWeight_Sum"]),
                "above_weighted_mean": weighted_mean(above[metric], above["AreaWeight_Sum"]),
                "above_minus_below_weighted_mean": weighted_mean(above[metric], above["AreaWeight_Sum"])
                - weighted_mean(below[metric], below["AreaWeight_Sum"]),
            }
        )
    return pd.DataFrame(rows)


def dose_diagnostics(event: pd.DataFrame, area_dose: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    full = event.merge(
        area_dose[
            [
                "Event_ID",
                "I_sum_abs_recomputed",
                "I_sum_area_abs",
                "Dose_Total_recomputed",
                "Dose_Total_area",
                "I_sum_abs_relative_diff",
                "Volume_Voxels_diff_recomputed_minus_original",
            ]
        ],
        on="Event_ID",
        how="left",
    )
    full = add_dose_columns(full)

    sample = full[
        (pd.to_numeric(full["Pixel_Count"], errors="coerce") >= MIN_PIXEL_COUNT)
        & full["Dose_Total"].notna()
        & full["Dose_Total_area"].notna()
        & full["LL_Ratio_w"].notna()
        & full["AreaWeight_Sum"].notna()
    ].copy()

    corr_rows = []
    for label, df in [("all_event_level_with_ecostability", full), ("threshold_sample", sample)]:
        corr_rows.append(
            {
                "scope": label,
                "n": int(df[["Dose_Total", "Dose_Total_area"]].dropna().shape[0]),
                "pearson_Dose_Total_vs_area": df["Dose_Total"].corr(df["Dose_Total_area"], method="pearson"),
                "spearman_Dose_Total_vs_area": df["Dose_Total"].corr(df["Dose_Total_area"], method="spearman"),
                "max_abs_I_sum_relative_recompute_diff": float(
                    np.nanmax(np.abs(pd.to_numeric(df["I_sum_abs_relative_diff"], errors="coerce")))
                ),
                "max_abs_volume_recompute_diff": float(
                    np.nanmax(np.abs(pd.to_numeric(df["Volume_Voxels_diff_recomputed_minus_original"], errors="coerce")))
                ),
            }
        )
    correlations = pd.DataFrame(corr_rows)

    rank = full[["Event_ID", "Dose_Total", "Dose_Total_area", "I_sum_abs", "I_sum_area_abs"]].dropna().copy()
    rank["rank_Dose_Total"] = rank["Dose_Total"].rank(ascending=False, method="min")
    rank["rank_Dose_Total_area"] = rank["Dose_Total_area"].rank(ascending=False, method="min")
    top_unweighted = set(rank.nsmallest(10, "rank_Dose_Total")["Event_ID"])
    top_area = set(rank.nsmallest(10, "rank_Dose_Total_area")["Event_ID"])
    rank["in_top10_Dose_Total"] = rank["Event_ID"].isin(top_unweighted)
    rank["in_top10_Dose_Total_area"] = rank["Event_ID"].isin(top_area)
    rank["rank_shift_area_minus_unweighted"] = rank["rank_Dose_Total_area"] - rank["rank_Dose_Total"]
    top = rank[rank["in_top10_Dose_Total"] | rank["in_top10_Dose_Total_area"]].sort_values(
        ["rank_Dose_Total", "rank_Dose_Total_area"]
    )

    q = 0.75
    high_unweighted = sample["Dose_Total"] >= sample["Dose_Total"].quantile(q)
    high_area = sample["Dose_Total_area"] >= sample["Dose_Total_area"].quantile(q)
    overlap = pd.DataFrame(
        [
            {
                "scope": "threshold_sample",
                "definition": f"top_{int((1 - q) * 100)}pct",
                "n": int(len(sample)),
                "n_high_Dose_Total": int(high_unweighted.sum()),
                "n_high_Dose_Total_area": int(high_area.sum()),
                "n_overlap": int((high_unweighted & high_area).sum()),
                "jaccard": float((high_unweighted & high_area).sum() / (high_unweighted | high_area).sum()),
                "agreement_fraction": float((high_unweighted == high_area).mean()),
            }
        ]
    )
    return correlations, top, overlap


def main(force_recompute_dose: bool = False, n_boot: int = 500) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    area_dose = compute_area_weighted_event_dose(force=force_recompute_dose)

    event_raw = pd.read_csv(EVENT_LEVEL_CSV)
    event = event_raw.merge(
        area_dose[
            [
                "Event_ID",
                "I_sum_abs_recomputed",
                "I_sum_area_abs",
                "AreaTime_km2_month",
                "Dose_Total_recomputed",
                "Dose_Total_area",
                "I_sum_abs_relative_diff",
                "Volume_Voxels_diff_recomputed_minus_original",
            ]
        ],
        on="Event_ID",
        how="left",
    )
    event = add_dose_columns(event)
    event.to_csv(OUT_DIR / "C1_event_level_with_area_dose.csv", index=False, encoding="utf-8-sig")

    zone_raw = pd.read_csv(EVENT_ZONE_CSV)
    zone = zone_raw.merge(
        area_dose[["Event_ID", "I_sum_area_abs", "AreaTime_km2_month", "Dose_Total_area"]],
        on="Event_ID",
        how="left",
    )
    zone.to_csv(OUT_DIR / "C1_event_zone_level_with_area_dose.csv", index=False, encoding="utf-8-sig")

    correlations, top, overlap = dose_diagnostics(event_raw, area_dose)
    correlations.to_csv(OUT_DIR / "C1_dose_total_area_correlations.csv", index=False, encoding="utf-8-sig")
    top.to_csv(OUT_DIR / "C1_top10_dose_ranking_comparison.csv", index=False, encoding="utf-8-sig")
    overlap.to_csv(OUT_DIR / "C1_high_dose_group_overlap.csv", index=False, encoding="utf-8-sig")

    global_df = prepare_global_threshold_df(event)
    main_results = []
    for x_col in ["Dose_Total", "Dose_Total_area"]:
        main_results.append(
            compare_linear_vs_piecewise(
                global_df,
                x_col=x_col,
                y_col="LL_Ratio_w",
                weight_col="AreaWeight_Sum",
                transform_y="logit",
            )
        )
    global_results = pd.DataFrame(main_results)
    global_results.to_csv(OUT_DIR / "C1_global_LL_threshold_DoseTotal_vs_area.csv", index=False, encoding="utf-8-sig")

    boot_raw, boot_summary = bootstrap_threshold(
        global_df,
        x_col="Dose_Total_area",
        y_col="LL_Ratio_w",
        weight_col="AreaWeight_Sum",
        transform_y="logit",
        n_boot=n_boot,
        random_state=42,
    )
    boot_raw.to_csv(OUT_DIR / "C1_Dose_Total_area_bootstrap_raw.csv", index=False, encoding="utf-8-sig")
    boot_summary.to_csv(OUT_DIR / "C1_Dose_Total_area_bootstrap_summary.csv", index=False, encoding="utf-8-sig")

    dose_index_rows = []
    for x_col in [
        "Dose_Total",
        "Dose_Total_area",
        "Dose_ID",
        "Duration_Months",
        "I_max_abs",
        "I_mean_abs",
        "log_Volume",
        "Dose_VolumeIntensity",
        "Dose_AreaTimeIntensity",
        "log_Max_Area",
    ]:
        try:
            dose_index_rows.append(
                compare_linear_vs_piecewise(
                    global_df,
                    x_col=x_col,
                    y_col="LL_Ratio_w",
                    weight_col="AreaWeight_Sum",
                    transform_y="logit",
                )
            )
        except Exception as exc:
            dose_index_rows.append({"x_col": x_col, "error": str(exc)})
    pd.DataFrame(dose_index_rows).to_csv(
        OUT_DIR / "C1_dose_index_with_area_threshold_comparison.csv",
        index=False,
        encoding="utf-8-sig",
    )

    multi_rows = []
    for y_col, transform_y in MULTI_RESPONSE_CONFIG:
        if y_col not in global_df.columns:
            continue
        multi_rows.append(
            compare_linear_vs_piecewise(
                global_df,
                x_col="Dose_Total_area",
                y_col=y_col,
                weight_col="AreaWeight_Sum",
                transform_y=transform_y,
            )
        )
    pd.DataFrame(multi_rows).to_csv(
        OUT_DIR / "C1_multi_response_Dose_Total_area_threshold_results.csv",
        index=False,
        encoding="utf-8-sig",
    )

    threshold_area = float(global_results.loc[global_results["x_col"] == "Dose_Total_area", "threshold"].iloc[0])
    before_after = compare_before_after_threshold(global_df, "Dose_Total_area", threshold_area)
    before_after.to_csv(
        OUT_DIR / "C1_before_after_Dose_Total_area_threshold_compare.csv",
        index=False,
        encoding="utf-8-sig",
    )

    zone_work = zone.replace([np.inf, -np.inf], np.nan).copy()
    for col in ["Event_ID", "Pixel_Count", "AreaWeight_Sum", "Dose_Total", "Dose_Total_area"]:
        if col in zone_work.columns:
            zone_work[col] = pd.to_numeric(zone_work[col], errors="coerce")
    for col in RATIO_COLS:
        if col in zone_work.columns:
            zone_work[col] = pd.to_numeric(zone_work[col], errors="coerce").clip(0, 1)

    zone_rows = []
    for zone_name in ["humid_mask", "semi_arid_mask"]:
        sub = zone_work[
            (zone_work["AI_Zone"] == zone_name)
            & zone_work["Dose_Total_area"].notna()
            & zone_work["AreaWeight_Sum"].notna()
        ].copy()
        for y_col, transform_y in ZONE_RESPONSE_CONFIG:
            if y_col not in sub.columns:
                continue
            try:
                res = compare_linear_vs_piecewise(
                    sub,
                    x_col="Dose_Total_area",
                    y_col=y_col,
                    weight_col="AreaWeight_Sum",
                    transform_y=transform_y,
                )
                res["AI_Zone"] = zone_name
                zone_rows.append(res)
            except Exception as exc:
                zone_rows.append({"AI_Zone": zone_name, "x_col": "Dose_Total_area", "y_col": y_col, "error": str(exc)})
    pd.DataFrame(zone_rows).to_csv(
        OUT_DIR / "C1_zone_Dose_Total_area_threshold_results.csv",
        index=False,
        encoding="utf-8-sig",
    )

    report = [
        "# C1 Dose_Total_area robustness check",
        "",
        "This diagnostic keeps the original unweighted `Dose_Total` unchanged and adds",
        "`Dose_Total_area = log1p(sum(|SPEI12| * cell_area_km2))` as a robustness predictor.",
        "",
        "## Dose concordance",
        dataframe_to_markdown(correlations, index=False),
        "",
        "## High-dose group overlap",
        dataframe_to_markdown(overlap, index=False),
        "",
        "## Global LL threshold",
        dataframe_to_markdown(global_results, index=False),
        "",
        "## Dose_Total_area bootstrap summary",
        dataframe_to_markdown(boot_summary, index=False),
        "",
        "## Top-10 ranking comparison",
        dataframe_to_markdown(
            top[
                [
                    "Event_ID",
                    "Dose_Total",
                    "Dose_Total_area",
                    "rank_Dose_Total",
                    "rank_Dose_Total_area",
                    "rank_shift_area_minus_unweighted",
                    "in_top10_Dose_Total",
                    "in_top10_Dose_Total_area",
                ]
            ],
            index=False,
        ),
        "",
    ]
    (OUT_DIR / "C1_Dose_Total_area_check_result.md").write_text("\n".join(report), encoding="utf-8")

    print("Saved C1 area-weighted dose diagnostics to:")
    print(f"  {OUT_DIR / 'C1_Dose_Total_area_check_result.md'}")
    print(global_results.to_string(index=False))
    print(boot_summary.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run C1 area-weighted Dose_Total robustness diagnostics.")
    parser.add_argument("--force-recompute-dose", action="store_true", help="Recompute area-weighted event dose from NetCDF.")
    parser.add_argument("--n-boot", type=int, default=500, help="Number of bootstrap resamples for Dose_Total_area.")
    args = parser.parse_args()
    main(force_recompute_dose=args.force_recompute_dose, n_boot=args.n_boot)
