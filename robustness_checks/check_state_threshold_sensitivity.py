from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
import xarray as xr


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
ARIDITY_NC = ROOT / "res" / "aridity_masks.nc"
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
            "piecewise_model": piece,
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


def cell_ai_zone_lookup(pixels: pd.DataFrame) -> pd.Series:
    with xr.open_dataset(ARIDITY_NC) as ds:
        lat_values = ds["lat"].to_numpy()
        lon_values = ds["lon"].to_numpy()
        humid = ds["humid_mask"].to_numpy()
        semi = ds["semi_arid_mask"].to_numpy()

    dlat = float(np.nanmedian(np.diff(lat_values)))
    dlon = float(np.nanmedian(np.diff(lon_values)))
    lat_idx = np.rint((pixels["Lat"].to_numpy(dtype=float) - lat_values[0]) / dlat).astype(int)
    lon_idx = np.rint((pixels["Lon"].to_numpy(dtype=float) - lon_values[0]) / dlon).astype(int)
    valid = (
        (lat_idx >= 0)
        & (lat_idx < len(lat_values))
        & (lon_idx >= 0)
        & (lon_idx < len(lon_values))
    )
    zone = np.full(len(pixels), "unknown", dtype=object)
    humid_hit = np.zeros(len(pixels), dtype=bool)
    semi_hit = np.zeros(len(pixels), dtype=bool)
    humid_hit[valid] = np.isfinite(humid[lat_idx[valid], lon_idx[valid]])
    semi_hit[valid] = np.isfinite(semi[lat_idx[valid], lon_idx[valid]])
    zone[humid_hit] = "humid_mask"
    zone[semi_hit] = "semi_arid_mask"
    return pd.Series(zone, index=pixels.index, name="AI_Zone")


def load_state_pixels() -> pd.DataFrame:
    pixels = pd.read_csv(PIXEL_CSV).replace([np.inf, -np.inf], np.nan)
    require_columns(
        pixels,
        [
            "Event_ID",
            "Lat",
            "Lon",
            "For_State_Analysis",
            "Rt_Resistance",
            "Rs_Resilience_for_state",
            "T2_for_state",
        ],
        "pixel stability table",
    )
    pixels = pixels[pixels["For_State_Analysis"] == True].copy()
    for col in ["Event_ID", "Lat", "Lon", "Rt_Resistance", "Rs_Resilience_for_state", "T2_for_state"]:
        pixels[col] = pd.to_numeric(pixels[col], errors="coerce")
    pixels = pixels.dropna(subset=["Event_ID", "Lat", "Lon", "Rt_Resistance", "Rs_Resilience_for_state"])
    pixels["AreaWeight"] = np.cos(np.deg2rad(pixels["Lat"].to_numpy(dtype=float)))
    pixels["AI_Zone"] = cell_ai_zone_lookup(pixels)
    return pixels


def load_event_dose() -> pd.DataFrame:
    event = pd.read_csv(EVENT_LEVEL_CSV).replace([np.inf, -np.inf], np.nan)
    require_columns(event, ["Event_ID", "I_sum_abs"], "event-level table")
    event["Event_ID"] = pd.to_numeric(event["Event_ID"], errors="coerce")
    event["I_sum_abs"] = pd.to_numeric(event["I_sum_abs"], errors="coerce")
    event["Dose_Total"] = np.log1p(event["I_sum_abs"])
    return event[
        [
            "Event_ID",
            "Dose_Total",
            "I_sum_abs",
            "Duration_Months",
            "Volume_Voxels",
            "Max_Area_km2",
        ]
    ].copy()


def scenario_thresholds(pixels: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for q, name in [
        (0.25, "global_quartile_q25"),
        (1.0 / 3.0, "global_tertile_q33"),
        (0.50, "global_median_q50"),
        (2.0 / 3.0, "global_tertile_q67"),
        (0.75, "global_quartile_q75"),
    ]:
        rows.append(
            {
                "scenario": name,
                "threshold_scope": "global",
                "AI_Zone": "all",
                "Rt_threshold": pixels["Rt_Resistance"].quantile(q),
                "Rs_threshold": pixels["Rs_Resilience_for_state"].quantile(q),
                "Rs_definition": "Rs_Resilience_for_state",
                "quantile": q,
            }
        )

    for zone, sub in pixels[pixels["AI_Zone"].isin(["humid_mask", "semi_arid_mask"])].groupby("AI_Zone"):
        rows.append(
            {
                "scenario": "aridity_zone_median_q50",
                "threshold_scope": "AI_Zone",
                "AI_Zone": zone,
                "Rt_threshold": sub["Rt_Resistance"].median(),
                "Rs_threshold": sub["Rs_Resilience_for_state"].median(),
                "Rs_definition": "Rs_Resilience_for_state",
                "quantile": 0.50,
            }
        )

    rt_median = pixels["Rt_Resistance"].median()
    rows.extend(
        [
            {
                "scenario": "absolute_T2_le_12m",
                "threshold_scope": "global_absolute_T2",
                "AI_Zone": "all",
                "Rt_threshold": rt_median,
                "Rs_threshold": np.nan,
                "T2_high_resilience_max_months": 12,
                "Rs_definition": "T2_for_state <= 12 months",
                "quantile": np.nan,
            },
            {
                "scenario": "absolute_T2_le_24m",
                "threshold_scope": "global_absolute_T2",
                "AI_Zone": "all",
                "Rt_threshold": rt_median,
                "Rs_threshold": np.nan,
                "T2_high_resilience_max_months": 24,
                "Rs_definition": "T2_for_state <= 24 months",
                "quantile": np.nan,
            },
        ]
    )
    return pd.DataFrame(rows)


def classify_states(pixels: pd.DataFrame, thresholds: pd.DataFrame, scenario: str) -> pd.DataFrame:
    work = pixels.copy()
    rows = thresholds[thresholds["scenario"] == scenario].copy()
    if rows.empty:
        raise ValueError(f"Unknown scenario: {scenario}")

    if scenario == "aridity_zone_median_q50":
        global_rt = pixels["Rt_Resistance"].median()
        global_rs = pixels["Rs_Resilience_for_state"].median()
        rt_map = rows.set_index("AI_Zone")["Rt_threshold"].to_dict()
        rs_map = rows.set_index("AI_Zone")["Rs_threshold"].to_dict()
        rt_threshold = work["AI_Zone"].map(rt_map).fillna(global_rt)
        rs_threshold = work["AI_Zone"].map(rs_map).fillna(global_rs)
        rt_high = work["Rt_Resistance"] >= rt_threshold
        rs_high = work["Rs_Resilience_for_state"] >= rs_threshold
    elif scenario.startswith("absolute_T2_le_"):
        row = rows.iloc[0]
        rt_high = work["Rt_Resistance"] >= float(row["Rt_threshold"])
        rs_high = work["T2_for_state"] <= float(row["T2_high_resilience_max_months"])
    else:
        row = rows.iloc[0]
        rt_high = work["Rt_Resistance"] >= float(row["Rt_threshold"])
        rs_high = work["Rs_Resilience_for_state"] >= float(row["Rs_threshold"])

    work["Rt_High"] = rt_high.to_numpy(dtype=bool)
    work["Rs_High"] = rs_high.to_numpy(dtype=bool)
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
    work["Scenario"] = scenario
    return work


def aggregate_event_states(classified: pd.DataFrame, event_dose: pd.DataFrame) -> pd.DataFrame:
    grouped = classified.groupby("Event_ID")
    base = grouped.agg(Pixel_Count=("Event_ID", "size"), AreaWeight_Sum=("AreaWeight", "sum")).reset_index()
    counts = classified.pivot_table(index="Event_ID", columns="State", values="AreaWeight", aggfunc="size", fill_value=0)
    weights = classified.pivot_table(index="Event_ID", columns="State", values="AreaWeight", aggfunc="sum", fill_value=0.0)
    out = base.copy()
    for state in STATE_ORDER:
        if state not in counts.columns:
            counts[state] = 0
        if state not in weights.columns:
            weights[state] = 0.0
        out[f"{state}_Count"] = counts[state].reindex(out["Event_ID"]).to_numpy(dtype=float).astype(int)
        out[f"{state}_Ratio"] = out[f"{state}_Count"] / out["Pixel_Count"]
        out[f"{state}_Ratio_w"] = weights[state].reindex(out["Event_ID"]).to_numpy(dtype=float) / out["AreaWeight_Sum"]
    out["Dominant_Stability_Type_w"] = out[[f"{state}_Ratio_w" for state in STATE_ORDER]].idxmax(axis=1).str.replace(
        "_Ratio_w", "", regex=False
    )
    out = out.merge(event_dose, on="Event_ID", how="left")
    return out


def scenario_results(pixels: pd.DataFrame, event_dose: pd.DataFrame, thresholds: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    event_tables = []
    threshold_rows = []
    composition_rows = []
    agreement_rows = []

    baseline_classified = classify_states(pixels, thresholds, "global_median_q50")
    baseline_states = baseline_classified[["Event_ID", "Lat", "Lon", "State"]].copy()
    baseline_states = baseline_states.rename(columns={"State": "Baseline_State"})
    baseline_event = aggregate_event_states(baseline_classified, event_dose)
    baseline_ll = baseline_event.set_index("Event_ID")["LL_Ratio_w"]

    for scenario in thresholds["scenario"].drop_duplicates():
        classified = classify_states(pixels, thresholds, scenario)
        event_table = aggregate_event_states(classified, event_dose)
        event_table["Scenario"] = scenario
        event_tables.append(event_table)

        sample = event_table[event_table["Pixel_Count"] >= MIN_PIXEL_COUNT].copy()
        try:
            res = fit_threshold(sample, y_col="LL_Ratio_w")
            res["scenario"] = scenario
            res["n_events_total"] = int(len(event_table))
            res["ll_zero_events"] = int((sample["LL_Ratio_w"] <= 0).sum())
            res["ll_zero_share"] = float((sample["LL_Ratio_w"] <= 0).mean())
            threshold_rows.append(res)
        except Exception as exc:
            threshold_rows.append({"scenario": scenario, "error": str(exc)})

        total_weight = classified["AreaWeight"].sum()
        comp = classified.groupby("State").agg(n_pixels=("State", "size"), area_weight=("AreaWeight", "sum")).reset_index()
        comp["scenario"] = scenario
        comp["pixel_share"] = comp["n_pixels"] / len(classified)
        comp["area_weight_share"] = comp["area_weight"] / total_weight
        composition_rows.append(comp)

        merged_states = classified[["Event_ID", "Lat", "Lon", "State"]].merge(
            baseline_states,
            on=["Event_ID", "Lat", "Lon"],
            how="left",
        )
        exact_agree = (merged_states["State"] == merged_states["Baseline_State"]).mean()
        ll_agree = ((merged_states["State"] == "LL") == (merged_states["Baseline_State"] == "LL")).mean()
        scenario_ll = event_table.set_index("Event_ID")["LL_Ratio_w"]
        common = baseline_ll.index.intersection(scenario_ll.index)
        agreement_rows.append(
            {
                "scenario": scenario,
                "pixel_exact_state_agreement_with_global_median": float(exact_agree),
                "pixel_LL_binary_agreement_with_global_median": float(ll_agree),
                "event_LL_Ratio_w_pearson_with_global_median": baseline_ll.loc[common].corr(scenario_ll.loc[common], method="pearson"),
                "event_LL_Ratio_w_spearman_with_global_median": baseline_ll.loc[common].corr(scenario_ll.loc[common], method="spearman"),
                "event_LL_Ratio_w_mean_abs_diff_from_global_median": float((scenario_ll.loc[common] - baseline_ll.loc[common]).abs().mean()),
                "dominant_state_agreement_with_global_median": float(
                    (
                        event_table.set_index("Event_ID").loc[common, "Dominant_Stability_Type_w"]
                        == baseline_event.set_index("Event_ID").loc[common, "Dominant_Stability_Type_w"]
                    ).mean()
                ),
            }
        )

    return (
        pd.concat(event_tables, ignore_index=True),
        pd.DataFrame(threshold_rows),
        pd.concat(composition_rows, ignore_index=True),
        pd.DataFrame(agreement_rows),
    )


def validate_baseline(event_tables: pd.DataFrame) -> pd.DataFrame:
    baseline = event_tables[event_tables["Scenario"] == "global_median_q50"].copy()
    existing = pd.read_csv(EVENT_LEVEL_CSV)
    cols = ["Event_ID", "Pixel_Count", "AreaWeight_Sum", "HH_Count", "HL_Count", "LH_Count", "LL_Count", "LL_Ratio_w"]
    merged = baseline[cols].merge(existing[cols], on="Event_ID", suffixes=("_recomputed", "_existing"))
    rows = []
    for col in cols:
        if col == "Event_ID":
            continue
        diff = pd.to_numeric(merged[f"{col}_recomputed"], errors="coerce") - pd.to_numeric(
            merged[f"{col}_existing"], errors="coerce"
        )
        rows.append(
            {
                "column": col,
                "max_abs_diff": float(np.nanmax(np.abs(diff))),
                "mean_abs_diff": float(np.nanmean(np.abs(diff))),
            }
        )
    return pd.DataFrame(rows)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pixels = load_state_pixels()
    event_dose = load_event_dose()
    thresholds = scenario_thresholds(pixels)

    event_tables, threshold_results, composition, agreement = scenario_results(pixels, event_dose, thresholds)
    validation = validate_baseline(event_tables)

    thresholds.to_csv(OUT_DIR / "C6_state_threshold_values.csv", index=False, encoding="utf-8-sig")
    event_tables.to_csv(OUT_DIR / "C6_event_level_state_threshold_sensitivity.csv", index=False, encoding="utf-8-sig")
    threshold_results.to_csv(OUT_DIR / "C6_state_threshold_sensitivity_results.csv", index=False, encoding="utf-8-sig")
    composition.to_csv(OUT_DIR / "C6_state_composition_by_threshold_scenario.csv", index=False, encoding="utf-8-sig")
    agreement.to_csv(OUT_DIR / "C6_state_assignment_agreement.csv", index=False, encoding="utf-8-sig")
    validation.to_csv(OUT_DIR / "C6_global_median_reaggregation_validation.csv", index=False, encoding="utf-8-sig")

    report = [
        "# C6 state-threshold classification sensitivity check",
        "",
        "This check reclassifies state-ready event-pixel samples under alternative Rt/Rs boundaries,",
        "then reaggregates event-level state fractions and reruns the global `Dose_Total -> LL_Ratio_w` threshold scan.",
        "",
        "## Baseline reaggregation validation",
        dataframe_to_markdown(validation, index=False),
        "",
        "## Threshold definitions",
        dataframe_to_markdown(thresholds, index=False),
        "",
        "## Dose-threshold results under alternative state boundaries",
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
        "## Agreement with global median classification",
        dataframe_to_markdown(agreement, index=False),
        "",
        "## State composition",
        dataframe_to_markdown(composition, index=False),
        "",
        "## Interpretation",
        "",
        "The percentile scenarios should be read as classification-boundary sensitivity, not as new ecological",
        "absolute thresholds. Aridity-zone medians test whether using local relative Rt/Rs baselines changes the",
        "global dose-response pattern. The absolute T2 scenarios test a simpler recovery-time definition of the",
        "resilience axis.",
        "",
    ]
    (OUT_DIR / "C6_state_threshold_sensitivity_check_result.md").write_text("\n".join(report), encoding="utf-8")

    print("Saved C6 state-threshold sensitivity diagnostics to:")
    print(f"  {OUT_DIR / 'C6_state_threshold_sensitivity_check_result.md'}")
    print(threshold_results.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run C6 state-threshold classification sensitivity checks.")
    parser.parse_args()
    main()
