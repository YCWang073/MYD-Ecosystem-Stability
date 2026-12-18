from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats


ROOT = Path(__file__).resolve().parents[1]
PIXEL_CSV = (
    ROOT
    / "res"
    / "selected_scheme_runs"
    / "B_lag18_rec0p0_stable3_ecom0p05_mindur6_pixel_stability.csv"
)
EVENT_LEVEL_CSV = (
    ROOT
    / "res"
    / "selected_scheme_runs"
    / "B_lag18_rec0p0_stable3_ecom0p05_mindur6_event_level_global_quadrant_with_dose.csv"
)
MAIN_THRESHOLD_CSV = ROOT / "res" / "threshold_detection" / "B_main_threshold_result.csv"
OUT_DIR = ROOT / "res" / "threshold_detection_diagnostics"

EPS = 1.0e-4
MIN_PIXEL_COUNT = 5
STATE_ORDER = ["HH", "HL", "LH", "LL"]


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


def fit_threshold(df: pd.DataFrame, y_col: str = "LL_Ratio_w") -> dict[str, object]:
    data = df[["Dose_Total", y_col, "AreaWeight_Sum"]].replace([np.inf, -np.inf], np.nan).dropna()
    data = data[pd.to_numeric(data["AreaWeight_Sum"], errors="coerce") > 0].copy()
    if len(data) < 20:
        raise RuntimeError("Not enough events for threshold detection")
    x = data["Dose_Total"].to_numpy(dtype=float)
    y = safe_logit(data[y_col].to_numpy(dtype=float))
    w = data["AreaWeight_Sum"].to_numpy(dtype=float)
    linear = sm.WLS(y, sm.add_constant(x, has_constant="add"), weights=w).fit()

    candidates = np.unique(np.quantile(x, np.linspace(0.10, 0.90, 80)))
    best = None
    for threshold in candidates:
        hinge = np.maximum(0.0, x - threshold)
        exog = np.column_stack([np.ones_like(x), x, hinge])
        piece = sm.WLS(y, exog, weights=w).fit()
        out = {
            "threshold": float(threshold),
            "piecewise_aic": float(piece.aic),
            "piecewise_bic": float(piece.bic),
            "slope_before": float(piece.params[1]),
            "slope_change": float(piece.params[2]),
            "slope_after": float(piece.params[1] + piece.params[2]),
            "p_slope_change": float(piece.pvalues[2]),
        }
        if best is None or out["piecewise_aic"] < best["piecewise_aic"]:
            best = out
    if best is None:
        raise RuntimeError("No piecewise fit succeeded")
    return {
        "n": int(len(data)),
        "linear_aic": float(linear.aic),
        "piecewise_aic": best["piecewise_aic"],
        "delta_aic_linear_minus_piecewise": float(linear.aic - best["piecewise_aic"]),
        "linear_bic": float(linear.bic),
        "piecewise_bic": best["piecewise_bic"],
        "delta_bic_linear_minus_piecewise": float(linear.bic - best["piecewise_bic"]),
        "threshold": best["threshold"],
        "linear_slope": float(linear.params[1]),
        "linear_p_slope": float(linear.pvalues[1]),
        "slope_before": best["slope_before"],
        "slope_after": best["slope_after"],
        "slope_change": best["slope_change"],
        "p_slope_change": best["p_slope_change"],
    }


def load_state_pixels() -> pd.DataFrame:
    pixels = pd.read_csv(PIXEL_CSV).replace([np.inf, -np.inf], np.nan)
    require_columns(
        pixels,
        [
            "Event_ID",
            "Lat",
            "For_State_Analysis",
            "Loss_abs",
            "Rt_Resistance",
            "Rs_Resilience_for_state",
            "T2_Months",
            "T2_for_state",
            "T2_censored_lowerbound",
            "Available_PostMonths",
            "Is_Recovered",
            "Is_Unrecovered_ForState",
        ],
        "pixel stability table",
    )
    pixels = pixels[pixels["For_State_Analysis"] == True].copy()
    numeric = [
        "Event_ID",
        "Lat",
        "Loss_abs",
        "Rt_Resistance",
        "Rs_Resilience_for_state",
        "T2_Months",
        "T2_for_state",
        "T2_censored_lowerbound",
        "Available_PostMonths",
    ]
    for col in numeric:
        pixels[col] = pd.to_numeric(pixels[col], errors="coerce")
    for col in ["Is_Recovered", "Is_Unrecovered_ForState"]:
        pixels[col] = pixels[col].astype(bool)
    pixels = pixels.dropna(subset=["Event_ID", "Lat", "Loss_abs", "Rt_Resistance", "T2_for_state"])
    pixels["AreaWeight"] = np.cos(np.deg2rad(pixels["Lat"].to_numpy(dtype=float)))
    return pixels


def load_event_dose() -> pd.DataFrame:
    event = pd.read_csv(EVENT_LEVEL_CSV).replace([np.inf, -np.inf], np.nan)
    event["Event_ID"] = pd.to_numeric(event["Event_ID"], errors="coerce")
    event["I_sum_abs"] = pd.to_numeric(event["I_sum_abs"], errors="coerce")
    event["Dose_Total"] = np.log1p(event["I_sum_abs"])
    return event[["Event_ID", "Dose_Total", "I_sum_abs"]].copy()


def main_threshold() -> float:
    if MAIN_THRESHOLD_CSV.exists():
        df = pd.read_csv(MAIN_THRESHOLD_CSV)
        if "threshold" in df.columns and not df.empty:
            return float(df["threshold"].iloc[0])
    return 7.880533


def scenario_definitions() -> pd.DataFrame:
    rows = [
        {
            "scenario": "current_lowerbound_recompute_median",
            "extension_months_for_unrecovered": 0,
            "threshold_mode": "recompute_median",
            "include_unrecovered": True,
            "force_unrecovered_low_resilience": False,
            "description": "Current treatment: unrecovered T2 is observable lower bound.",
        },
        {
            "scenario": "unrecovered_plus_6m_recompute_median",
            "extension_months_for_unrecovered": 6,
            "threshold_mode": "recompute_median",
            "include_unrecovered": True,
            "force_unrecovered_low_resilience": False,
            "description": "Unrecovered T2 lower bound extended by 6 months.",
        },
        {
            "scenario": "unrecovered_plus_12m_recompute_median",
            "extension_months_for_unrecovered": 12,
            "threshold_mode": "recompute_median",
            "include_unrecovered": True,
            "force_unrecovered_low_resilience": False,
            "description": "Unrecovered T2 lower bound extended by 12 months.",
        },
        {
            "scenario": "unrecovered_plus_24m_recompute_median",
            "extension_months_for_unrecovered": 24,
            "threshold_mode": "recompute_median",
            "include_unrecovered": True,
            "force_unrecovered_low_resilience": False,
            "description": "Unrecovered T2 lower bound extended by 24 months.",
        },
        {
            "scenario": "unrecovered_plus_24m_fixed_main_median",
            "extension_months_for_unrecovered": 24,
            "threshold_mode": "fixed_main_median",
            "include_unrecovered": True,
            "force_unrecovered_low_resilience": False,
            "description": "Unrecovered T2 lower bound extended by 24 months; original Rs median retained.",
        },
        {
            "scenario": "unrecovered_forced_low_resilience",
            "extension_months_for_unrecovered": 0,
            "threshold_mode": "fixed_main_median",
            "include_unrecovered": True,
            "force_unrecovered_low_resilience": True,
            "description": "Worst-case state classification: all unrecovered samples are low-resilience.",
        },
        {
            "scenario": "recovered_only_state_classification",
            "extension_months_for_unrecovered": 0,
            "threshold_mode": "recompute_median",
            "include_unrecovered": False,
            "force_unrecovered_low_resilience": False,
            "description": "Treat unrecovered samples as a censored class outside HH/HL/LH/LL classification.",
        },
    ]
    return pd.DataFrame(rows)


def classify_scenario(pixels: pd.DataFrame, scenario_row: pd.Series, main_rt: float, main_rs: float) -> tuple[pd.DataFrame, dict[str, object]]:
    work = pixels.copy()
    if not bool(scenario_row["include_unrecovered"]):
        work = work[~work["Is_Unrecovered_ForState"]].copy()

    extension = float(scenario_row["extension_months_for_unrecovered"])
    t2 = work["T2_for_state"].copy()
    unrecovered = work["Is_Unrecovered_ForState"].astype(bool)
    t2.loc[unrecovered] = t2.loc[unrecovered] + extension
    work["T2_for_state_scenario"] = t2
    work["Rs_scenario"] = work["Loss_abs"] / work["T2_for_state_scenario"].replace(0, np.nan)

    if scenario_row["threshold_mode"] == "fixed_main_median":
        rt_threshold = main_rt
        rs_threshold = main_rs
    else:
        rt_threshold = float(work["Rt_Resistance"].median())
        rs_threshold = float(work["Rs_scenario"].median())

    work["Rt_High"] = work["Rt_Resistance"] >= rt_threshold
    if bool(scenario_row["force_unrecovered_low_resilience"]):
        work["Rs_High"] = (work["Rs_scenario"] >= rs_threshold) & ~work["Is_Unrecovered_ForState"]
    else:
        work["Rs_High"] = work["Rs_scenario"] >= rs_threshold

    work["State"] = np.select(
        [
            work["Rt_High"] & work["Rs_High"],
            work["Rt_High"] & ~work["Rs_High"],
            ~work["Rt_High"] & work["Rs_High"],
            ~work["Rt_High"] & ~work["Rs_High"],
        ],
        STATE_ORDER,
        default="NA",
    )
    meta = {
        "scenario": scenario_row["scenario"],
        "n_state_pixels": int(len(work)),
        "n_unrecovered_included": int(work["Is_Unrecovered_ForState"].sum()),
        "rt_threshold": rt_threshold,
        "rs_threshold": rs_threshold,
        "rs_median_unrecovered": float(work.loc[work["Is_Unrecovered_ForState"], "Rs_scenario"].median())
        if work["Is_Unrecovered_ForState"].any()
        else np.nan,
        "rs_median_recovered": float(work.loc[~work["Is_Unrecovered_ForState"], "Rs_scenario"].median())
        if (~work["Is_Unrecovered_ForState"]).any()
        else np.nan,
    }
    return work, meta


def aggregate_event_states(classified: pd.DataFrame, event_dose: pd.DataFrame) -> pd.DataFrame:
    grouped = classified.groupby("Event_ID")
    out = grouped.agg(Pixel_Count=("Event_ID", "size"), AreaWeight_Sum=("AreaWeight", "sum")).reset_index()
    counts = classified.pivot_table(index="Event_ID", columns="State", values="AreaWeight", aggfunc="size", fill_value=0)
    weights = classified.pivot_table(index="Event_ID", columns="State", values="AreaWeight", aggfunc="sum", fill_value=0.0)
    for state in STATE_ORDER:
        if state not in counts.columns:
            counts[state] = 0
        if state not in weights.columns:
            weights[state] = 0.0
        out[f"{state}_Count"] = counts[state].reindex(out["Event_ID"]).to_numpy(dtype=float).astype(int)
        out[f"{state}_Ratio_w"] = weights[state].reindex(out["Event_ID"]).to_numpy(dtype=float) / out["AreaWeight_Sum"]
    out = out.merge(event_dose, on="Event_ID", how="left")
    return out


def run_censoring_scenarios(pixels: pd.DataFrame, event_dose: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    scenarios = scenario_definitions()
    main_rt = float(pixels["Rt_Resistance"].median())
    main_rs = float(pixels["Rs_Resilience_for_state"].median())

    event_tables = []
    threshold_rows = []
    threshold_meta_rows = []
    baseline_event = None

    for _, row in scenarios.iterrows():
        classified, meta = classify_scenario(pixels, row, main_rt=main_rt, main_rs=main_rs)
        threshold_meta_rows.append({**row.to_dict(), **meta})
        event_table = aggregate_event_states(classified, event_dose)
        event_table["Scenario"] = row["scenario"]
        event_tables.append(event_table)
        if row["scenario"] == "current_lowerbound_recompute_median":
            baseline_event = event_table.copy()

        sample = event_table[event_table["Pixel_Count"] >= MIN_PIXEL_COUNT].copy()
        try:
            result = fit_threshold(sample, y_col="LL_Ratio_w")
            result["scenario"] = row["scenario"]
            result["n_events_total"] = int(len(event_table))
            result["ll_zero_events"] = int((sample["LL_Ratio_w"] <= 0).sum())
            result["ll_zero_share"] = float((sample["LL_Ratio_w"] <= 0).mean())
            threshold_rows.append(result)
        except Exception as exc:
            threshold_rows.append({"scenario": row["scenario"], "error": str(exc)})

    all_events = pd.concat(event_tables, ignore_index=True)
    threshold_results = pd.DataFrame(threshold_rows)
    meta = pd.DataFrame(threshold_meta_rows)

    agreement_rows = []
    if baseline_event is not None:
        baseline_ll = baseline_event.set_index("Event_ID")["LL_Ratio_w"]
        for scenario, sub in all_events.groupby("Scenario"):
            scenario_ll = sub.set_index("Event_ID")["LL_Ratio_w"]
            common = baseline_ll.index.intersection(scenario_ll.index)
            agreement_rows.append(
                {
                    "scenario": scenario,
                    "n_common_events": int(len(common)),
                    "event_LL_Ratio_w_pearson_with_current": baseline_ll.loc[common].corr(scenario_ll.loc[common], method="pearson"),
                    "event_LL_Ratio_w_spearman_with_current": baseline_ll.loc[common].corr(scenario_ll.loc[common], method="spearman"),
                    "event_LL_Ratio_w_mean_abs_diff_from_current": float((scenario_ll.loc[common] - baseline_ll.loc[common]).abs().mean()),
                }
            )
    return all_events, threshold_results, meta, pd.DataFrame(agreement_rows)


def unrecovered_state_distribution(pixels: pd.DataFrame) -> pd.DataFrame:
    scenarios = scenario_definitions()
    current = scenarios[scenarios["scenario"] == "current_lowerbound_recompute_median"].iloc[0]
    classified, _ = classify_scenario(
        pixels,
        current,
        main_rt=float(pixels["Rt_Resistance"].median()),
        main_rs=float(pixels["Rs_Resilience_for_state"].median()),
    )
    rows = []
    for label, sub in [
        ("all_state_pixels", classified),
        ("recovered", classified[~classified["Is_Unrecovered_ForState"]]),
        ("unrecovered", classified[classified["Is_Unrecovered_ForState"]]),
    ]:
        total_w = sub["AreaWeight"].sum()
        for state in STATE_ORDER:
            hit = sub[sub["State"] == state]
            rows.append(
                {
                    "group": label,
                    "state": state,
                    "n_pixels": int(len(hit)),
                    "pixel_share": float(len(hit) / len(sub)) if len(sub) else np.nan,
                    "area_weight": float(hit["AreaWeight"].sum()),
                    "area_weight_share": float(hit["AreaWeight"].sum() / total_w) if total_w > 0 else np.nan,
                }
            )
    return pd.DataFrame(rows)


def km_curve(time: np.ndarray, event: np.ndarray) -> pd.DataFrame:
    time = np.asarray(time, dtype=float)
    event = np.asarray(event, dtype=bool)
    valid = np.isfinite(time) & (time > 0)
    time = time[valid]
    event = event[valid]
    event_times = np.sort(np.unique(time[event]))
    survival = 1.0
    rows = []
    for t in event_times:
        at_risk = int((time >= t).sum())
        events = int(((time == t) & event).sum())
        censored = int(((time == t) & ~event).sum())
        if at_risk > 0:
            survival *= 1.0 - events / at_risk
        rows.append(
            {
                "time_months": float(t),
                "n_at_risk": at_risk,
                "n_recovered_at_time": events,
                "n_censored_at_time": censored,
                "km_unrecovered_probability": survival,
            }
        )
    return pd.DataFrame(rows)


def survival_at(curve: pd.DataFrame, times: list[int]) -> dict[str, float]:
    out: dict[str, float] = {}
    for t in times:
        sub = curve[curve["time_months"] <= t]
        out[f"km_unrecovered_prob_at_{t}m"] = float(sub["km_unrecovered_probability"].iloc[-1]) if not sub.empty else 1.0
    if not curve.empty and (curve["km_unrecovered_probability"] <= 0.5).any():
        out["km_median_recovery_months"] = float(curve.loc[curve["km_unrecovered_probability"] <= 0.5, "time_months"].iloc[0])
    else:
        out["km_median_recovery_months"] = np.nan
    return out


def logrank_two_groups(time: np.ndarray, event: np.ndarray, group: np.ndarray) -> dict[str, float]:
    time = np.asarray(time, dtype=float)
    event = np.asarray(event, dtype=bool)
    group = np.asarray(group, dtype=bool)
    valid = np.isfinite(time) & (time > 0)
    time = time[valid]
    event = event[valid]
    group = group[valid]
    event_times = np.sort(np.unique(time[event]))
    observed_1 = 0.0
    expected_1 = 0.0
    variance_1 = 0.0
    for t in event_times:
        at_risk = time >= t
        n = float(at_risk.sum())
        n1 = float((at_risk & group).sum())
        n0 = n - n1
        d = float(((time == t) & event).sum())
        d1 = float(((time == t) & event & group).sum())
        if n <= 1 or d == 0:
            continue
        expected = d * n1 / n
        var = n1 * n0 * d * (n - d) / (n**2 * (n - 1))
        observed_1 += d1
        expected_1 += expected
        variance_1 += var
    chi2 = (observed_1 - expected_1) ** 2 / variance_1 if variance_1 > 0 else np.nan
    p = stats.chi2.sf(chi2, df=1) if np.isfinite(chi2) else np.nan
    return {
        "observed_recoveries_above": observed_1,
        "expected_recoveries_above": expected_1,
        "logrank_chi2": chi2,
        "logrank_p": p,
    }


def prepare_survival_work(pixels: pd.DataFrame, event_dose: pd.DataFrame, threshold: float) -> pd.DataFrame:
    work = pixels.merge(event_dose[["Event_ID", "Dose_Total"]], on="Event_ID", how="left")
    work["Recovery_Time"] = np.where(work["Is_Recovered"], work["T2_Months"], work["T2_for_state"])
    work["Recovery_Event"] = work["Is_Recovered"].astype(bool)
    work["Dose_Group"] = np.where(work["Dose_Total"] > threshold, "above_main_threshold", "below_or_equal_main_threshold")
    return work


def censoring_survival_analysis(pixels: pd.DataFrame, event_dose: pd.DataFrame, threshold: float) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    work = prepare_survival_work(pixels, event_dose, threshold)

    curve_rows = []
    summary_rows = []
    for group_name, sub in work.dropna(subset=["Recovery_Time", "Dose_Total"]).groupby("Dose_Group"):
        curve = km_curve(sub["Recovery_Time"].to_numpy(), sub["Recovery_Event"].to_numpy())
        curve["Dose_Group"] = group_name
        curve_rows.append(curve)
        summary = {
            "Dose_Group": group_name,
            "n_pixels": int(len(sub)),
            "n_recovered": int(sub["Recovery_Event"].sum()),
            "n_censored_unrecovered": int((~sub["Recovery_Event"]).sum()),
            "censored_share": float((~sub["Recovery_Event"]).mean()),
            "observed_time_median": float(sub["Recovery_Time"].median()),
        }
        summary.update(survival_at(curve, [6, 12, 24, 36, 60]))
        summary_rows.append(summary)

    above = work["Dose_Total"] > threshold
    logrank = pd.DataFrame([{"threshold": threshold, **logrank_two_groups(work["Recovery_Time"], work["Recovery_Event"], above)}])
    curves = pd.concat(curve_rows, ignore_index=True) if curve_rows else pd.DataFrame()
    return curves, pd.DataFrame(summary_rows), logrank


def survival_cluster_bootstrap(
    pixels: pd.DataFrame,
    event_dose: pd.DataFrame,
    threshold: float,
    n_boot: int = 300,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    work = prepare_survival_work(pixels, event_dose, threshold)
    work = work.dropna(subset=["Recovery_Time", "Dose_Total"]).copy()
    event_ids = np.array(sorted(work["Event_ID"].dropna().unique()))
    rng = np.random.default_rng(random_state)
    rows = []
    times = [6, 12, 24, 36, 60]
    for i in range(n_boot):
        sampled = rng.choice(event_ids, size=len(event_ids), replace=True)
        parts = []
        for draw_id, event_id in enumerate(sampled):
            part = work[work["Event_ID"] == event_id].copy()
            part["Bootstrap_Draw_ID"] = draw_id
            parts.append(part)
        boot = pd.concat(parts, ignore_index=True)
        group_summaries = {}
        for group_name, sub in boot.groupby("Dose_Group"):
            curve = km_curve(sub["Recovery_Time"].to_numpy(), sub["Recovery_Event"].to_numpy())
            group_summaries[group_name] = survival_at(curve, times)
        row = {"boot_id": i + 1}
        above = group_summaries.get("above_main_threshold", {})
        below = group_summaries.get("below_or_equal_main_threshold", {})
        for t in times:
            key = f"km_unrecovered_prob_at_{t}m"
            row[f"above_minus_below_unrecovered_prob_at_{t}m"] = above.get(key, np.nan) - below.get(key, np.nan)
        row["above_median_recovery_months"] = above.get("km_median_recovery_months", np.nan)
        row["below_median_recovery_months"] = below.get("km_median_recovery_months", np.nan)
        rows.append(row)
        if (i + 1) % 50 == 0 or (i + 1) == n_boot:
            print(f"C7 survival cluster bootstrap: {i + 1}/{n_boot}")

    raw = pd.DataFrame(rows)
    summary_rows = []
    for col in raw.columns:
        if col == "boot_id":
            continue
        vals = raw[col].dropna()
        summary_rows.append(
            {
                "metric": col,
                "n_boot_requested": n_boot,
                "n_boot_success": int(len(vals)),
                "median": vals.median(),
                "q025": vals.quantile(0.025),
                "q975": vals.quantile(0.975),
                "share_gt_0": float((vals > 0).mean()) if len(vals) else np.nan,
            }
        )
    return raw, pd.DataFrame(summary_rows)


def main(n_boot: int = 300) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pixels = load_state_pixels()
    event_dose = load_event_dose()
    threshold = main_threshold()

    event_tables, threshold_results, scenario_meta, agreement = run_censoring_scenarios(pixels, event_dose)
    unrec_dist = unrecovered_state_distribution(pixels)
    survival_curve, survival_summary, logrank = censoring_survival_analysis(pixels, event_dose, threshold)
    survival_boot_raw, survival_boot_summary = survival_cluster_bootstrap(
        pixels,
        event_dose,
        threshold,
        n_boot=n_boot,
    )

    event_tables.to_csv(OUT_DIR / "C7_event_level_censoring_sensitivity.csv", index=False, encoding="utf-8-sig")
    threshold_results.to_csv(OUT_DIR / "C7_censoring_sensitivity_threshold_results.csv", index=False, encoding="utf-8-sig")
    scenario_meta.to_csv(OUT_DIR / "C7_censoring_scenario_threshold_values.csv", index=False, encoding="utf-8-sig")
    agreement.to_csv(OUT_DIR / "C7_censoring_LL_ratio_agreement.csv", index=False, encoding="utf-8-sig")
    unrec_dist.to_csv(OUT_DIR / "C7_unrecovered_state_distribution.csv", index=False, encoding="utf-8-sig")
    survival_curve.to_csv(OUT_DIR / "C7_recovery_km_curves_by_dose_group.csv", index=False, encoding="utf-8-sig")
    survival_summary.to_csv(OUT_DIR / "C7_recovery_km_summary_by_dose_group.csv", index=False, encoding="utf-8-sig")
    logrank.to_csv(OUT_DIR / "C7_recovery_logrank_by_main_threshold.csv", index=False, encoding="utf-8-sig")
    survival_boot_raw.to_csv(OUT_DIR / "C7_recovery_survival_event_cluster_bootstrap_raw.csv", index=False, encoding="utf-8-sig")
    survival_boot_summary.to_csv(
        OUT_DIR / "C7_recovery_survival_event_cluster_bootstrap_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )

    report = [
        "# C7 censored-recovery sensitivity check",
        "",
        "This check treats unrecovered samples as right-censored recovery observations and tests whether",
        "using their observable lower-bound T2 in `Rs_Resilience_for_state` drives the LL threshold.",
        "",
        "## Censoring scenarios",
        dataframe_to_markdown(scenario_meta, index=False),
        "",
        "## Dose-threshold results",
        dataframe_to_markdown(
            threshold_results[
                [
                    "scenario",
                    "n",
                    "threshold",
                    "delta_aic_linear_minus_piecewise",
                    "delta_bic_linear_minus_piecewise",
                    "slope_before",
                    "slope_after",
                    "slope_change",
                    "p_slope_change",
                    "ll_zero_share",
                ]
            ],
            index=False,
        ),
        "",
        "## Agreement with current lower-bound treatment",
        dataframe_to_markdown(agreement, index=False),
        "",
        "## State distribution of unrecovered samples under current treatment",
        dataframe_to_markdown(unrec_dist, index=False),
        "",
        "## Censoring-aware recovery curves",
        dataframe_to_markdown(survival_summary, index=False),
        "",
        "## Log-rank test by main dose threshold",
        dataframe_to_markdown(logrank, index=False),
        "",
        f"## Event-level bootstrap for recovery curves ({n_boot} resamples)",
        dataframe_to_markdown(survival_boot_summary, index=False),
        "",
        "## Interpretation",
        "",
        "The `+6/+12/+24 months` scenarios test how much the LL threshold changes if unrecovered samples",
        "recover later than the observable follow-up window. The forced-low-resilience scenario is a worst-case",
        "state-classification check. The recovered-only scenario treats unrecovered samples as a separate censored",
        "class and removes them from HH/HL/LH/LL classification. The log-rank test is censoring-aware but",
        "pixel-level, so the event-cluster bootstrap is the safer uncertainty check for dose-group differences",
        "in recovery curves.",
        "",
    ]
    (OUT_DIR / "C7_censored_recovery_check_result.md").write_text("\n".join(report), encoding="utf-8")

    print("Saved C7 censored-recovery diagnostics to:")
    print(f"  {OUT_DIR / 'C7_censored_recovery_check_result.md'}")
    print(threshold_results.to_string(index=False))
    print(survival_summary.to_string(index=False))
    print(logrank.to_string(index=False))
    print(survival_boot_summary.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run C7 censored-recovery sensitivity checks.")
    parser.add_argument("--n-boot", type=int, default=300, help="Number of Event_ID cluster bootstrap resamples.")
    args = parser.parse_args()
    main(n_boot=args.n_boot)
