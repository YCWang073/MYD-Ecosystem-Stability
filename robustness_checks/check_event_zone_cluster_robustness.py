from __future__ import annotations

import argparse
import warnings
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
import statsmodels.api as sm


ROOT = Path(__file__).resolve().parents[1]
EVENT_ZONE_CSV = ROOT / "res" / "threshold_detection_diagnostics" / "B_event_zone_level_with_dose.csv"
OUT_DIR = ROOT / "res" / "threshold_detection_diagnostics"

EPS = 1.0e-4
MIN_PIXEL_COUNT = 5
ZONES = ["humid_mask", "semi_arid_mask"]
ZONE_LABELS = {"humid_mask": "Humid", "semi_arid_mask": "Semi-arid"}
PAIR_METRICS = ["LL_Ratio_w", "LH_Ratio_w", "HH_Ratio_w", "Unrecovered_Ratio_w"]


def require_columns(df: pd.DataFrame, columns: list[str], table_name: str) -> None:
    missing = [col for col in columns if col not in df.columns]
    if missing:
        raise ValueError(f"{table_name} missing required columns: {missing}")


def dataframe_to_markdown(df: pd.DataFrame, index: bool = False) -> str:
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


def safe_logit(values: np.ndarray, eps: float = EPS) -> np.ndarray:
    y = np.asarray(values, dtype=float)
    y = np.clip(y, eps, 1.0 - eps)
    return np.log(y / (1.0 - y))


def normal_ci(estimate: float, se: float) -> tuple[float, float]:
    if not np.isfinite(estimate) or not np.isfinite(se):
        return np.nan, np.nan
    return float(estimate - 1.96 * se), float(estimate + 1.96 * se)


def load_zone_table(min_pixel_count: int = MIN_PIXEL_COUNT) -> pd.DataFrame:
    df = pd.read_csv(EVENT_ZONE_CSV).replace([np.inf, -np.inf], np.nan)
    require_columns(
        df,
        ["Event_ID", "AI_Zone", "Pixel_Count", "AreaWeight_Sum", "Dose_Total", "LL_Count", "LL_Ratio_w"],
        "event-zone table",
    )
    numeric = [
        "Event_ID",
        "Pixel_Count",
        "AreaWeight_Sum",
        "Dose_Total",
        "LL_Count",
        "LL_Ratio_w",
        "LH_Ratio_w",
        "HH_Ratio_w",
        "Unrecovered_Ratio_w",
    ]
    for col in numeric:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df[df["AI_Zone"].isin(ZONES)].copy()
    df = df[df["Pixel_Count"] >= min_pixel_count].copy()
    df["LL_Ratio_count"] = (df["LL_Count"] / df["Pixel_Count"].replace(0, np.nan)).clip(0, 1)
    for col in ["LL_Ratio_w", "LH_Ratio_w", "HH_Ratio_w", "Unrecovered_Ratio_w"]:
        if col in df.columns:
            df[col] = df[col].clip(0, 1)
    return df.dropna(subset=["Event_ID", "AI_Zone", "Dose_Total", "LL_Ratio_w", "AreaWeight_Sum"])


def fit_linear(df: pd.DataFrame, y_col: str = "LL_Ratio_w") -> dict[str, object]:
    data = df[["Dose_Total", y_col, "AreaWeight_Sum"]].replace([np.inf, -np.inf], np.nan).dropna()
    x = data["Dose_Total"].to_numpy(dtype=float)
    y = safe_logit(data[y_col].to_numpy(dtype=float))
    weights = data["AreaWeight_Sum"].to_numpy(dtype=float)
    result = sm.WLS(y, sm.add_constant(x, has_constant="add"), weights=weights).fit()
    return {
        "model": result,
        "n": int(len(data)),
        "aic": float(result.aic),
        "bic": float(result.bic),
        "slope": float(result.params[1]),
        "p_slope": float(result.pvalues[1]),
    }


def fit_piecewise(df: pd.DataFrame, y_col: str = "LL_Ratio_w", n_grid: int = 80) -> dict[str, object]:
    data = df[["Dose_Total", y_col, "AreaWeight_Sum"]].replace([np.inf, -np.inf], np.nan).dropna()
    if len(data) < 20:
        raise RuntimeError("Not enough observations for threshold scan")
    x = data["Dose_Total"].to_numpy(dtype=float)
    y = safe_logit(data[y_col].to_numpy(dtype=float))
    weights = data["AreaWeight_Sum"].to_numpy(dtype=float)
    candidates = np.unique(np.quantile(x, np.linspace(0.10, 0.90, n_grid)))
    best = None
    for threshold in candidates:
        hinge = np.maximum(0.0, x - threshold)
        exog = np.column_stack([np.ones_like(x), x, hinge])
        result = sm.WLS(y, exog, weights=weights).fit()
        out = {
            "model": result,
            "n": int(len(data)),
            "threshold": float(threshold),
            "aic": float(result.aic),
            "bic": float(result.bic),
            "slope_before": float(result.params[1]),
            "slope_change": float(result.params[2]),
            "slope_after": float(result.params[1] + result.params[2]),
            "p_slope_change": float(result.pvalues[2]),
        }
        if best is None or out["aic"] < best["aic"]:
            best = out
    if best is None:
        raise RuntimeError("No piecewise fit succeeded")
    return best


def compare_threshold(df: pd.DataFrame, group: str, y_col: str = "LL_Ratio_w") -> dict[str, object]:
    linear = fit_linear(df, y_col=y_col)
    piece = fit_piecewise(df, y_col=y_col)
    return {
        "group": group,
        "zone_label": ZONE_LABELS.get(group, group),
        "y_col": y_col,
        "n": linear["n"],
        "n_events": int(df["Event_ID"].nunique()),
        "linear_aic": linear["aic"],
        "piecewise_aic": piece["aic"],
        "delta_aic_linear_minus_piecewise": float(linear["aic"] - piece["aic"]),
        "linear_bic": linear["bic"],
        "piecewise_bic": piece["bic"],
        "delta_bic_linear_minus_piecewise": float(linear["bic"] - piece["bic"]),
        "threshold": piece["threshold"],
        "linear_slope": linear["slope"],
        "linear_p_slope": linear["p_slope"],
        "slope_before": piece["slope_before"],
        "slope_after": piece["slope_after"],
        "slope_change": piece["slope_change"],
        "p_slope_change": piece["p_slope_change"],
    }


def reference_zone_thresholds(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for zone in ZONES:
        sub = df[df["AI_Zone"] == zone].copy()
        try:
            rows.append(compare_threshold(sub, group=zone))
        except Exception as exc:
            rows.append({"group": zone, "zone_label": ZONE_LABELS[zone], "error": str(exc)})
    return pd.DataFrame(rows)


def cluster_bootstrap_thresholds(df: pd.DataFrame, n_boot: int = 300, random_state: int = 42) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(random_state)
    event_ids = np.array(sorted(df["Event_ID"].dropna().unique()))
    rows = []
    for i in range(n_boot):
        sampled = rng.choice(event_ids, size=len(event_ids), replace=True)
        parts = []
        for draw_id, event_id in enumerate(sampled):
            part = df[df["Event_ID"] == event_id].copy()
            part["Bootstrap_Draw_ID"] = draw_id
            parts.append(part)
        boot = pd.concat(parts, ignore_index=True)
        for zone in ZONES:
            sub = boot[boot["AI_Zone"] == zone].copy()
            try:
                result = compare_threshold(sub, group=zone)
                result["boot_id"] = i + 1
                rows.append(result)
            except Exception as exc:
                rows.append({"boot_id": i + 1, "group": zone, "zone_label": ZONE_LABELS[zone], "error": str(exc)})
        if (i + 1) % 50 == 0 or (i + 1) == n_boot:
            print(f"C5 cluster bootstrap: {i + 1}/{n_boot}")

    raw = pd.DataFrame(rows)
    summary_rows = []
    for zone in ZONES:
        ok = raw[(raw["group"] == zone) & raw["threshold"].notna()].copy()
        summary_rows.append(
            {
                "group": zone,
                "zone_label": ZONE_LABELS[zone],
                "n_boot_requested": n_boot,
                "n_boot_success": int(len(ok)),
                "threshold_median": ok["threshold"].median(),
                "threshold_q025": ok["threshold"].quantile(0.025),
                "threshold_q975": ok["threshold"].quantile(0.975),
                "delta_aic_median": ok["delta_aic_linear_minus_piecewise"].median(),
                "delta_aic_q025": ok["delta_aic_linear_minus_piecewise"].quantile(0.025),
                "delta_aic_q975": ok["delta_aic_linear_minus_piecewise"].quantile(0.975),
                "share_delta_aic_gt_0": float((ok["delta_aic_linear_minus_piecewise"] > 0).mean()),
                "share_delta_aic_gt_2": float((ok["delta_aic_linear_minus_piecewise"] > 2).mean()),
                "share_delta_bic_gt_0": float((ok["delta_bic_linear_minus_piecewise"] > 0).mean()),
                "slope_change_median": ok["slope_change"].median(),
                "share_slope_change_negative": float((ok["slope_change"] < 0).mean()),
            }
        )
    return raw, pd.DataFrame(summary_rows)


def pooled_gee_cluster_model(df: pd.DataFrame, ref_thresholds: pd.DataFrame) -> pd.DataFrame:
    thresholds = {
        row["group"]: row["threshold"]
        for _, row in ref_thresholds.dropna(subset=["threshold"]).iterrows()
        if row["group"] in ZONES
    }
    data = df.copy().reset_index(drop=True)
    data["semi_arid"] = (data["AI_Zone"] == "semi_arid_mask").astype(float)
    data["dose_x_semi_arid"] = data["Dose_Total"] * data["semi_arid"]
    data["hinge_humid"] = 0.0
    data["hinge_semi_arid"] = 0.0
    if "humid_mask" in thresholds:
        data.loc[data["AI_Zone"] == "humid_mask", "hinge_humid"] = np.maximum(
            0.0, data.loc[data["AI_Zone"] == "humid_mask", "Dose_Total"] - thresholds["humid_mask"]
        )
    if "semi_arid_mask" in thresholds:
        data.loc[data["AI_Zone"] == "semi_arid_mask", "hinge_semi_arid"] = np.maximum(
            0.0, data.loc[data["AI_Zone"] == "semi_arid_mask", "Dose_Total"] - thresholds["semi_arid_mask"]
        )

    exog_cols = ["Dose_Total", "semi_arid", "dose_x_semi_arid", "hinge_humid", "hinge_semi_arid"]
    exog = sm.add_constant(data[exog_cols].to_numpy(dtype=float), has_constant="add")
    labels = ["const"] + exog_cols
    rows = []
    for response, weight_col, response_note in [
        ("LL_Ratio_w", "AreaWeight_Sum", "area-weighted LL fraction"),
        ("LL_Ratio_count", "Pixel_Count", "count LL fraction"),
    ]:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = sm.GEE(
                data[response].to_numpy(dtype=float),
                exog,
                groups=data["Event_ID"].to_numpy(dtype=float),
                family=sm.families.Binomial(),
                weights=data[weight_col].to_numpy(dtype=float),
            )
            result = model.fit()
        params = np.asarray(result.params, dtype=float)
        bse = np.asarray(result.bse, dtype=float)
        pvals = np.asarray(result.pvalues, dtype=float)
        for idx, label in enumerate(labels):
            ci_low, ci_high = normal_ci(params[idx], bse[idx])
            rows.append(
                {
                    "response": response,
                    "response_note": response_note,
                    "weight_col": weight_col,
                    "term": label,
                    "coef": params[idx],
                    "se_cluster_robust": bse[idx],
                    "ci_low": ci_low,
                    "ci_high": ci_high,
                    "p_value": pvals[idx],
                    "n_rows": int(result.nobs),
                    "n_event_clusters": int(data["Event_ID"].nunique()),
                    "humid_threshold_used": thresholds.get("humid_mask", np.nan),
                    "semi_arid_threshold_used": thresholds.get("semi_arid_mask", np.nan),
                }
            )
    return pd.DataFrame(rows)


def paired_zone_differences(df: pd.DataFrame, n_boot: int = 300, random_state: int = 123) -> tuple[pd.DataFrame, pd.DataFrame]:
    pivots = {}
    for metric in PAIR_METRICS:
        piv = df.pivot_table(index="Event_ID", columns="AI_Zone", values=metric, aggfunc="first")
        piv = piv.dropna(subset=ZONES).copy()
        dose = df.groupby("Event_ID")["Dose_Total"].first()
        piv["Dose_Total"] = dose.reindex(piv.index)
        pivots[metric] = piv

    main_threshold = 7.880533
    groups: dict[str, Callable[[pd.DataFrame], pd.Series]] = {
        "all": lambda x: pd.Series(True, index=x.index),
        "below_global_main_threshold": lambda x: x["Dose_Total"] <= main_threshold,
        "above_global_main_threshold": lambda x: x["Dose_Total"] > main_threshold,
    }

    observed_rows = []
    rng = np.random.default_rng(random_state)
    boot_rows = []
    for metric, piv in pivots.items():
        event_ids = np.array(piv.index)
        for group_name, mask_fn in groups.items():
            sub = piv[mask_fn(piv)].copy()
            if sub.empty:
                continue
            diff = sub["semi_arid_mask"] - sub["humid_mask"]
            observed_rows.append(
                {
                    "metric": metric,
                    "dose_group": group_name,
                    "n_paired_events": int(len(sub)),
                    "mean_semi_minus_humid": float(diff.mean()),
                    "median_semi_minus_humid": float(diff.median()),
                    "share_semi_gt_humid": float((diff > 0).mean()),
                }
            )
            sub_event_ids = np.array(sub.index)
            if len(sub_event_ids) == 0:
                continue
            for i in range(n_boot):
                sampled = rng.choice(sub_event_ids, size=len(sub_event_ids), replace=True)
                bdiff = piv.loc[sampled, "semi_arid_mask"].to_numpy() - piv.loc[sampled, "humid_mask"].to_numpy()
                boot_rows.append(
                    {
                        "metric": metric,
                        "dose_group": group_name,
                        "boot_id": i + 1,
                        "mean_semi_minus_humid": float(np.mean(bdiff)),
                        "median_semi_minus_humid": float(np.median(bdiff)),
                    }
                )

    observed = pd.DataFrame(observed_rows)
    boot = pd.DataFrame(boot_rows)
    summary_rows = []
    for (metric, group_name), sub in boot.groupby(["metric", "dose_group"]):
        obs = observed[(observed["metric"] == metric) & (observed["dose_group"] == group_name)].iloc[0]
        summary_rows.append(
            {
                "metric": metric,
                "dose_group": group_name,
                "n_paired_events": int(obs["n_paired_events"]),
                "observed_mean_semi_minus_humid": obs["mean_semi_minus_humid"],
                "mean_diff_q025": sub["mean_semi_minus_humid"].quantile(0.025),
                "mean_diff_q975": sub["mean_semi_minus_humid"].quantile(0.975),
                "observed_median_semi_minus_humid": obs["median_semi_minus_humid"],
                "share_boot_mean_gt_0": float((sub["mean_semi_minus_humid"] > 0).mean()),
                "share_semi_gt_humid": obs["share_semi_gt_humid"],
            }
        )
    return observed, pd.DataFrame(summary_rows)


def sample_summary(df: pd.DataFrame) -> pd.DataFrame:
    total_events = int(df["Event_ID"].nunique())
    rows = [
        {
            "scope": "all_min_pixel_event_zones",
            "n_event_zone_rows": int(len(df)),
            "n_unique_events": total_events,
            "n_split_events_with_both_zones": int((df.groupby("Event_ID")["AI_Zone"].nunique() == 2).sum()),
        }
    ]
    for zone in ZONES:
        sub = df[df["AI_Zone"] == zone]
        rows.append(
            {
                "scope": zone,
                "n_event_zone_rows": int(len(sub)),
                "n_unique_events": int(sub["Event_ID"].nunique()),
                "median_pixel_count": float(sub["Pixel_Count"].median()),
                "median_area_weight": float(sub["AreaWeight_Sum"].median()),
            }
        )
    return pd.DataFrame(rows)


def main(n_boot: int = 300) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    zone = load_zone_table(min_pixel_count=MIN_PIXEL_COUNT)

    summary = sample_summary(zone)
    summary.to_csv(OUT_DIR / "C5_event_zone_cluster_sample_summary.csv", index=False, encoding="utf-8-sig")

    ref = reference_zone_thresholds(zone)
    ref.to_csv(OUT_DIR / "C5_zone_threshold_reference_minpix5.csv", index=False, encoding="utf-8-sig")

    boot_raw, boot_summary = cluster_bootstrap_thresholds(zone, n_boot=n_boot)
    boot_raw.to_csv(OUT_DIR / "C5_zone_threshold_cluster_bootstrap_raw.csv", index=False, encoding="utf-8-sig")
    boot_summary.to_csv(OUT_DIR / "C5_zone_threshold_cluster_bootstrap_summary.csv", index=False, encoding="utf-8-sig")

    gee = pooled_gee_cluster_model(zone, ref)
    gee.to_csv(OUT_DIR / "C5_pooled_GEE_event_cluster_results.csv", index=False, encoding="utf-8-sig")

    paired_observed, paired_summary = paired_zone_differences(zone, n_boot=n_boot)
    paired_observed.to_csv(OUT_DIR / "C5_paired_zone_differences_observed.csv", index=False, encoding="utf-8-sig")
    paired_summary.to_csv(OUT_DIR / "C5_paired_zone_differences_cluster_bootstrap_summary.csv", index=False, encoding="utf-8-sig")

    report = [
        "# C5 event-zone cluster-dependence robustness check",
        "",
        "This check treats `Event_ID` as the resampling/cluster unit because the same MYD event can contribute",
        "both humid and semi-arid event-zone rows.",
        "",
        "## Sample",
        dataframe_to_markdown(summary, index=False),
        "",
        "## Zone-specific WLS-logit threshold reference",
        dataframe_to_markdown(ref, index=False),
        "",
        "## Cluster bootstrap by Event_ID",
        dataframe_to_markdown(boot_summary, index=False),
        "",
        "## Pooled GEE with Event_ID clusters",
        dataframe_to_markdown(gee, index=False),
        "",
        "## Paired split-event zone differences",
        dataframe_to_markdown(paired_summary, index=False),
        "",
        "## Interpretation",
        "",
        "The bootstrap rows resample whole events and keep all event-zone rows from a sampled event together.",
        "The pooled GEE is a denominator-aware cluster-robust check, not a replacement for the plotted",
        "zone-specific threshold scans. If the cluster bootstrap retains the humid threshold support while",
        "semi-arid LL remains weak, the moisture-zone contrast is not solely an artifact of treating split",
        "event-zone rows as independent observations.",
        "",
    ]
    (OUT_DIR / "C5_event_zone_cluster_check_result.md").write_text("\n".join(report), encoding="utf-8")

    print("Saved C5 event-zone cluster diagnostics to:")
    print(f"  {OUT_DIR / 'C5_event_zone_cluster_check_result.md'}")
    print(boot_summary.to_string(index=False))
    print(gee.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run C5 event-zone cluster-dependence robustness checks.")
    parser.add_argument("--n-boot", type=int, default=300, help="Number of Event_ID cluster bootstrap resamples.")
    args = parser.parse_args()
    main(n_boot=args.n_boot)
