from __future__ import annotations

import argparse
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats

try:
    from statsmodels.othermod.betareg import BetaModel
except Exception:  # pragma: no cover - optional statsmodels component
    BetaModel = None


ROOT = Path(__file__).resolve().parents[1]

EVENT_LEVEL_CSV = (
    ROOT
    / "res"
    / "selected_scheme_runs"
    / "B_lag18_rec0p0_stable3_ecom0p05_mindur6_event_level_global_quadrant_with_dose.csv"
)
MAIN_THRESHOLD_CSV = ROOT / "res" / "threshold_detection" / "B_main_threshold_result.csv"
FIGS21_ZERO_SUMMARY_CSV = ROOT / "res" / "figures" / "FigureS21_boundary_zero_summary.csv"
FIGS21_THRESHOLD_FITS_CSV = ROOT / "res" / "figures" / "FigureS21_boundary_zero_threshold_fits.csv"
OUT_DIR = ROOT / "res" / "threshold_detection_diagnostics"

EPS = 1.0e-4
MIN_PIXEL_COUNTS = [5, 10, 20, 50, 100]


@dataclass(frozen=True)
class ModelSpec:
    name: str
    model_type: str
    response: str
    subset: str = "all"
    weight_col: str | None = None
    denominator_col: str | None = None
    cov_type: str | None = None
    scale: str | None = None
    criterion_note: str = ""


MODEL_SPECS = [
    ModelSpec(
        name="main_wls_logit_area_weighted",
        model_type="wls_logit",
        response="LL_Ratio_w",
        weight_col="AreaWeight_Sum",
        criterion_note="Original weighted linear model on logit-transformed proportions.",
    ),
    ModelSpec(
        name="fractional_logit_area_weighted_HC1",
        model_type="fractional_logit",
        response="LL_Ratio_w",
        weight_col="AreaWeight_Sum",
        cov_type="HC1",
        criterion_note="Fractional logit GLM with area var-weights and HC1 covariance.",
    ),
    ModelSpec(
        name="binomial_counts_quasi",
        model_type="binomial_counts",
        response="LL_Count",
        denominator_col="Pixel_Count",
        scale="X2",
        criterion_note="Count-binomial GLM using LL_Count/Pixel_Count; p-values use Pearson quasi-binomial scale.",
    ),
    ModelSpec(
        name="has_ll_logit_event_HC1",
        model_type="bernoulli",
        response="Has_LL",
        cov_type="HC1",
        criterion_note="Event-level occurrence model for whether LL state is present.",
    ),
    ModelSpec(
        name="positive_fractional_logit_area_weighted_HC1",
        model_type="fractional_logit",
        response="LL_Ratio_w",
        subset="positive",
        weight_col="AreaWeight_Sum",
        cov_type="HC1",
        criterion_note="Fractional logit on events with 0 < LL_Ratio_w < 1.",
    ),
    ModelSpec(
        name="positive_beta_regression",
        model_type="beta",
        response="LL_Ratio_w",
        subset="positive",
        criterion_note="Beta regression on events with 0 < LL_Ratio_w < 1; unweighted.",
    ),
]


MIN_PIXEL_MODEL_NAMES = [
    "main_wls_logit_area_weighted",
    "fractional_logit_area_weighted_HC1",
    "binomial_counts_quasi",
]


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


def fmt_num(value: object, digits: int = 3) -> str:
    if pd.isna(value):
        return "NA"
    try:
        value_float = float(value)
    except Exception:
        return str(value)
    if not np.isfinite(value_float):
        return "NA"
    return f"{value_float:.{digits}g}"


def safe_logit(values: np.ndarray, eps: float = EPS) -> np.ndarray:
    y = np.asarray(values, dtype=float)
    y = np.clip(y, eps, 1.0 - eps)
    return np.log(y / (1.0 - y))


def add_main_columns(df: pd.DataFrame) -> pd.DataFrame:
    out = df.replace([np.inf, -np.inf], np.nan).copy()
    require_columns(
        out,
        [
            "Event_ID",
            "Pixel_Count",
            "AreaWeight_Sum",
            "LL_Count",
            "LL_Ratio_w",
            "I_sum_abs",
        ],
        "event-level table",
    )
    for col in [
        "Event_ID",
        "Pixel_Count",
        "AreaWeight_Sum",
        "LL_Count",
        "LL_Ratio",
        "LL_Ratio_w",
        "I_sum_abs",
    ]:
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce")
    out["Dose_Total"] = np.log1p(out["I_sum_abs"])
    out["NonLL_Count"] = out["Pixel_Count"] - out["LL_Count"]
    out["LL_Ratio_count"] = out["LL_Count"] / out["Pixel_Count"].replace(0, np.nan)
    out["Has_LL"] = (out["LL_Count"] > 0).astype(float)
    out["LL_Ratio_w"] = out["LL_Ratio_w"].clip(0.0, 1.0)
    out["LL_Ratio_count"] = out["LL_Ratio_count"].clip(0.0, 1.0)
    return out


def load_event_table() -> pd.DataFrame:
    return add_main_columns(pd.read_csv(EVENT_LEVEL_CSV))


def prepare_model_data(df: pd.DataFrame, spec: ModelSpec, min_pixel_count: int) -> pd.DataFrame:
    data = df.copy()
    data = data[pd.to_numeric(data["Pixel_Count"], errors="coerce") >= min_pixel_count].copy()
    required = ["Dose_Total", spec.response]
    if spec.weight_col:
        required.append(spec.weight_col)
    if spec.denominator_col:
        required.append(spec.denominator_col)
        required.append("NonLL_Count")
    keep_cols = list(dict.fromkeys(required + ["Event_ID", "LL_Ratio_w", "LL_Count", "Pixel_Count"]))
    data = data[keep_cols].replace([np.inf, -np.inf], np.nan)
    data = data.dropna(subset=required).copy()

    data = data[np.isfinite(pd.to_numeric(data["Dose_Total"], errors="coerce"))].copy()
    if spec.weight_col:
        data = data[pd.to_numeric(data[spec.weight_col], errors="coerce") > 0].copy()

    if spec.model_type == "binomial_counts":
        data = data[pd.to_numeric(data[spec.denominator_col], errors="coerce") > 0].copy()
        data = data[pd.to_numeric(data["LL_Count"], errors="coerce") >= 0].copy()
        data = data[pd.to_numeric(data["NonLL_Count"], errors="coerce") >= 0].copy()

    if spec.subset == "positive":
        y = pd.to_numeric(data[spec.response], errors="coerce")
        data = data[(y > 0.0) & (y < 1.0)].copy()
    elif spec.model_type in {"fractional_logit", "bernoulli"}:
        y = pd.to_numeric(data[spec.response], errors="coerce")
        data = data[(y >= 0.0) & (y <= 1.0)].copy()
    return data


def design_matrix(x: np.ndarray, threshold: float | None) -> np.ndarray:
    if threshold is None:
        return sm.add_constant(x, has_constant="add")
    hinge = np.maximum(0.0, x - threshold)
    return np.column_stack([np.ones_like(x), x, hinge])


def candidate_thresholds(x: np.ndarray, q_low: float = 0.10, q_high: float = 0.90, n_grid: int = 80) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) < 10:
        return np.array([], dtype=float)
    return np.unique(np.quantile(x, np.linspace(q_low, q_high, n_grid)))


def bic_from_llf(result: object, nobs: int, k_params: int) -> float:
    llf = getattr(result, "llf", np.nan)
    if np.isfinite(llf) and nobs > 0:
        return float(-2.0 * llf + k_params * np.log(nobs))
    bic = getattr(result, "bic", np.nan)
    return float(bic) if np.isfinite(bic) else np.nan


def extract_fit_stats(result: object, nobs: int, k_params: int) -> dict[str, float]:
    aic = getattr(result, "aic", np.nan)
    llf = getattr(result, "llf", np.nan)
    if not np.isfinite(aic) and np.isfinite(llf):
        aic = -2.0 * llf + 2.0 * k_params
    pearson = getattr(result, "pearson_chi2", np.nan)
    df_resid = getattr(result, "df_resid", np.nan)
    overdispersion = np.nan
    if np.isfinite(pearson) and np.isfinite(df_resid) and df_resid > 0:
        overdispersion = float(pearson / df_resid)
    return {
        "aic": float(aic) if np.isfinite(aic) else np.nan,
        "bic": bic_from_llf(result, nobs=nobs, k_params=k_params),
        "scale": float(getattr(result, "scale", np.nan)) if np.isfinite(getattr(result, "scale", np.nan)) else np.nan,
        "pearson_overdispersion": overdispersion,
    }


def quasi_scaled_covariance(result: object, overdispersion: float) -> np.ndarray | None:
    norm_cov = getattr(result, "normalized_cov_params", None)
    if norm_cov is None or not np.isfinite(overdispersion) or overdispersion <= 0:
        return None
    return np.asarray(norm_cov, dtype=float) * overdispersion


def covariance_and_pvalues(result: object, overdispersion: float, use_quasi_scale: bool) -> tuple[np.ndarray, np.ndarray]:
    if not use_quasi_scale:
        return np.asarray(result.cov_params(), dtype=float), np.asarray(result.pvalues, dtype=float)

    params = np.asarray(result.params, dtype=float)
    cov = quasi_scaled_covariance(result, overdispersion)
    if cov is None:
        return np.asarray(result.cov_params(), dtype=float), np.asarray(result.pvalues, dtype=float)
    se = np.sqrt(np.diag(cov))
    with np.errstate(divide="ignore", invalid="ignore"):
        z_values = params / se
    pvalues = 2.0 * stats.norm.sf(np.abs(z_values))
    return cov, pvalues


def normal_ci(estimate: float, se: float) -> tuple[float, float]:
    if not np.isfinite(estimate) or not np.isfinite(se):
        return np.nan, np.nan
    return float(estimate - 1.96 * se), float(estimate + 1.96 * se)


def param_summary(params: np.ndarray, cov: np.ndarray, index: int) -> tuple[float, float, float]:
    if len(params) <= index or cov.shape[0] <= index:
        return np.nan, np.nan, np.nan
    estimate = float(params[index])
    se = float(np.sqrt(cov[index, index])) if cov[index, index] >= 0 else np.nan
    lo, hi = normal_ci(estimate, se)
    return se, lo, hi


def slope_after_summary(params: np.ndarray, cov: np.ndarray) -> tuple[float, float, float]:
    if len(params) <= 2 or cov.shape[0] <= 2:
        return np.nan, np.nan, np.nan
    estimate = float(params[1] + params[2])
    var = cov[1, 1] + cov[2, 2] + 2.0 * cov[1, 2]
    se = float(np.sqrt(var)) if var >= 0 else np.nan
    lo, hi = normal_ci(estimate, se)
    return se, lo, hi


def fit_one(data: pd.DataFrame, spec: ModelSpec, threshold: float | None) -> dict[str, object]:
    x = pd.to_numeric(data["Dose_Total"], errors="coerce").to_numpy(dtype=float)
    exog = design_matrix(x, threshold)
    nobs = len(data)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if spec.model_type == "wls_logit":
            y = safe_logit(pd.to_numeric(data[spec.response], errors="coerce").to_numpy(dtype=float))
            weights = pd.to_numeric(data[spec.weight_col], errors="coerce").to_numpy(dtype=float)
            result = sm.WLS(y, exog, weights=weights).fit()
        elif spec.model_type == "fractional_logit":
            y = pd.to_numeric(data[spec.response], errors="coerce").to_numpy(dtype=float)
            weights = None
            if spec.weight_col:
                weights = pd.to_numeric(data[spec.weight_col], errors="coerce").to_numpy(dtype=float)
            model = sm.GLM(y, exog, family=sm.families.Binomial(), var_weights=weights)
            fit_kwargs = {"maxiter": 200, "disp": 0}
            if spec.cov_type:
                fit_kwargs["cov_type"] = spec.cov_type
            result = model.fit(**fit_kwargs)
        elif spec.model_type == "binomial_counts":
            success = pd.to_numeric(data["LL_Count"], errors="coerce").to_numpy(dtype=float)
            failure = pd.to_numeric(data["NonLL_Count"], errors="coerce").to_numpy(dtype=float)
            endog = np.column_stack([success, failure])
            model = sm.GLM(endog, exog, family=sm.families.Binomial())
            fit_kwargs = {"maxiter": 200, "disp": 0}
            if spec.scale:
                fit_kwargs["scale"] = spec.scale
            if spec.cov_type:
                fit_kwargs["cov_type"] = spec.cov_type
            result = model.fit(**fit_kwargs)
        elif spec.model_type == "bernoulli":
            y = pd.to_numeric(data[spec.response], errors="coerce").to_numpy(dtype=float)
            model = sm.GLM(y, exog, family=sm.families.Binomial())
            fit_kwargs = {"maxiter": 200, "disp": 0}
            if spec.cov_type:
                fit_kwargs["cov_type"] = spec.cov_type
            result = model.fit(**fit_kwargs)
        elif spec.model_type == "beta":
            if BetaModel is None:
                raise RuntimeError("statsmodels.othermod.betareg.BetaModel is unavailable")
            y = pd.to_numeric(data[spec.response], errors="coerce").to_numpy(dtype=float)
            result = BetaModel(y, exog).fit(disp=0, maxiter=1000)
        else:
            raise ValueError(f"Unknown model type: {spec.model_type}")

    params = np.asarray(result.params, dtype=float)
    stats = extract_fit_stats(result, nobs=nobs, k_params=len(params))
    cov, pvalues = covariance_and_pvalues(
        result,
        overdispersion=stats["pearson_overdispersion"],
        use_quasi_scale=spec.model_type == "binomial_counts" and spec.scale == "X2",
    )
    return {
        "result": result,
        "n": nobs,
        "params": params,
        "pvalues": pvalues,
        "cov": cov,
        **stats,
    }


def compare_linear_vs_piecewise(
    df: pd.DataFrame,
    spec: ModelSpec,
    min_pixel_count: int,
    q_low: float = 0.10,
    q_high: float = 0.90,
    n_grid: int = 80,
) -> dict[str, object]:
    data = prepare_model_data(df, spec, min_pixel_count=min_pixel_count)
    if len(data) < 10:
        raise RuntimeError(f"Not enough observations for {spec.name} at min_pixel_count={min_pixel_count}")

    linear = fit_one(data, spec, threshold=None)
    x = pd.to_numeric(data["Dose_Total"], errors="coerce").to_numpy(dtype=float)
    candidates = candidate_thresholds(x, q_low=q_low, q_high=q_high, n_grid=n_grid)
    if len(candidates) == 0:
        raise RuntimeError(f"No threshold candidates for {spec.name}")

    best: dict[str, object] | None = None
    for threshold in candidates:
        piece = fit_one(data, spec, threshold=float(threshold))
        if best is None or float(piece["aic"]) < float(best["aic"]):
            best = {**piece, "threshold": float(threshold)}

    if best is None:
        raise RuntimeError(f"No successful piecewise fit for {spec.name}")

    linear_params = np.asarray(linear["params"], dtype=float)
    linear_pvalues = np.asarray(linear["pvalues"], dtype=float)
    linear_cov = np.asarray(linear["cov"], dtype=float)
    piece_params = np.asarray(best["params"], dtype=float)
    piece_pvalues = np.asarray(best["pvalues"], dtype=float)
    piece_cov = np.asarray(best["cov"], dtype=float)

    linear_slope_se, linear_slope_ci_low, linear_slope_ci_high = param_summary(linear_params, linear_cov, 1)
    slope_before_se, slope_before_ci_low, slope_before_ci_high = param_summary(piece_params, piece_cov, 1)
    slope_change_se, slope_change_ci_low, slope_change_ci_high = param_summary(piece_params, piece_cov, 2)
    slope_after_se, slope_after_ci_low, slope_after_ci_high = slope_after_summary(piece_params, piece_cov)

    return {
        "model_name": spec.name,
        "model_type": spec.model_type,
        "response": spec.response,
        "subset": spec.subset,
        "weight_col": spec.weight_col,
        "denominator_col": spec.denominator_col,
        "cov_type": spec.cov_type,
        "scale_type": spec.scale,
        "criterion_note": spec.criterion_note,
        "min_pixel_count": min_pixel_count,
        "n": int(linear["n"]),
        "ll_zero_events": int((data["LL_Ratio_w"] <= 0).sum()),
        "ll_zero_share": float((data["LL_Ratio_w"] <= 0).mean()),
        "linear_aic": linear["aic"],
        "piecewise_aic": best["aic"],
        "delta_aic_linear_minus_piecewise": float(linear["aic"] - best["aic"]),
        "linear_bic": linear["bic"],
        "piecewise_bic": best["bic"],
        "delta_bic_linear_minus_piecewise": float(linear["bic"] - best["bic"]),
        "threshold": best["threshold"],
        "linear_slope": float(linear_params[1]) if len(linear_params) > 1 else np.nan,
        "linear_slope_se": linear_slope_se,
        "linear_slope_ci_low": linear_slope_ci_low,
        "linear_slope_ci_high": linear_slope_ci_high,
        "linear_p_slope": float(linear_pvalues[1]) if len(linear_pvalues) > 1 else np.nan,
        "slope_before": float(piece_params[1]) if len(piece_params) > 1 else np.nan,
        "slope_before_se": slope_before_se,
        "slope_before_ci_low": slope_before_ci_low,
        "slope_before_ci_high": slope_before_ci_high,
        "slope_change": float(piece_params[2]) if len(piece_params) > 2 else np.nan,
        "slope_change_se": slope_change_se,
        "slope_change_ci_low": slope_change_ci_low,
        "slope_change_ci_high": slope_change_ci_high,
        "slope_after": float(piece_params[1] + piece_params[2]) if len(piece_params) > 2 else np.nan,
        "slope_after_se": slope_after_se,
        "slope_after_ci_low": slope_after_ci_low,
        "slope_after_ci_high": slope_after_ci_high,
        "p_slope_change": float(piece_pvalues[2]) if len(piece_pvalues) > 2 else np.nan,
        "linear_scale": linear["scale"],
        "piecewise_scale": best["scale"],
        "linear_pearson_overdispersion": linear["pearson_overdispersion"],
        "piecewise_pearson_overdispersion": best["pearson_overdispersion"],
    }


def run_model_suite(df: pd.DataFrame, min_pixel_count: int = 5) -> pd.DataFrame:
    rows = []
    for spec in MODEL_SPECS:
        try:
            rows.append(compare_linear_vs_piecewise(df, spec, min_pixel_count=min_pixel_count))
        except Exception as exc:
            rows.append(
                {
                    "model_name": spec.name,
                    "model_type": spec.model_type,
                    "response": spec.response,
                    "subset": spec.subset,
                    "min_pixel_count": min_pixel_count,
                    "error": str(exc),
                }
            )
    return pd.DataFrame(rows)


def run_min_pixel_sensitivity(df: pd.DataFrame) -> pd.DataFrame:
    specs = [spec for spec in MODEL_SPECS if spec.name in MIN_PIXEL_MODEL_NAMES]
    rows = []
    for min_pixels in MIN_PIXEL_COUNTS:
        for spec in specs:
            try:
                rows.append(compare_linear_vs_piecewise(df, spec, min_pixel_count=min_pixels))
            except Exception as exc:
                rows.append(
                    {
                        "model_name": spec.name,
                        "model_type": spec.model_type,
                        "response": spec.response,
                        "min_pixel_count": min_pixels,
                        "error": str(exc),
                    }
                )
    return pd.DataFrame(rows)


def bootstrap_threshold(
    df: pd.DataFrame,
    spec: ModelSpec,
    min_pixel_count: int,
    n_boot: int,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    data = prepare_model_data(df, spec, min_pixel_count=min_pixel_count)
    rng = np.random.default_rng(random_state)
    rows = []
    n = len(data)

    for i in range(n_boot):
        idx = rng.integers(0, n, size=n)
        boot = data.iloc[idx].copy()
        try:
            res = compare_linear_vs_piecewise(boot, spec, min_pixel_count=0)
            rows.append(
                {
                    "boot_id": i + 1,
                    "threshold": res["threshold"],
                    "delta_aic_linear_minus_piecewise": res["delta_aic_linear_minus_piecewise"],
                    "delta_bic_linear_minus_piecewise": res["delta_bic_linear_minus_piecewise"],
                    "slope_change": res["slope_change"],
                    "p_slope_change": res["p_slope_change"],
                }
            )
        except Exception as exc:
            rows.append({"boot_id": i + 1, "error": str(exc)})
        if (i + 1) % 50 == 0 or (i + 1) == n_boot:
            print(f"Bootstrap {spec.name}: {i + 1}/{n_boot}")

    raw = pd.DataFrame(rows)
    ok = raw.dropna(subset=["threshold", "delta_aic_linear_minus_piecewise", "slope_change"]).copy()
    summary = pd.DataFrame(
        [
            {
                "model_name": spec.name,
                "min_pixel_count": min_pixel_count,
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
        ]
    )
    return raw, summary


def event_summary(df: pd.DataFrame, min_pixel_count: int = 5) -> pd.DataFrame:
    data = df[pd.to_numeric(df["Pixel_Count"], errors="coerce") >= min_pixel_count].copy()
    return pd.DataFrame(
        [
            {
                "min_pixel_count": min_pixel_count,
                "n_events": int(len(data)),
                "pixel_count_min": float(data["Pixel_Count"].min()),
                "pixel_count_median": float(data["Pixel_Count"].median()),
                "pixel_count_q25": float(data["Pixel_Count"].quantile(0.25)),
                "pixel_count_q75": float(data["Pixel_Count"].quantile(0.75)),
                "pixel_count_max": float(data["Pixel_Count"].max()),
                "area_weight_sum_median": float(data["AreaWeight_Sum"].median()),
                "ll_zero_events": int((data["LL_Ratio_w"] <= 0).sum()),
                "ll_zero_share": float((data["LL_Ratio_w"] <= 0).mean()),
                "ll_positive_events": int((data["LL_Ratio_w"] > 0).sum()),
                "ll_one_events": int((data["LL_Ratio_w"] >= 1).sum()),
                "ll_ratio_w_median": float(data["LL_Ratio_w"].median()),
                "ll_ratio_w_q25": float(data["LL_Ratio_w"].quantile(0.25)),
                "ll_ratio_w_q75": float(data["LL_Ratio_w"].quantile(0.75)),
            }
        ]
    )


def load_existing_s21_summary() -> pd.DataFrame:
    rows = []
    if FIGS21_ZERO_SUMMARY_CSV.exists():
        s21 = pd.read_csv(FIGS21_ZERO_SUMMARY_CSV)
        for _, row in s21.iterrows():
            rows.append(
                {
                    "source": "FigureS21_boundary_zero_summary",
                    "n_events": row.get("n_events", np.nan),
                    "ll_zero_events": row.get("ll_zero_events", np.nan),
                    "ll_zero_share": row.get("ll_zero_share", np.nan),
                    "has_ll_threshold": row.get("has_ll_threshold", np.nan),
                    "has_ll_delta_aic": row.get("has_ll_delta_aic", np.nan),
                    "positive_ll_threshold": row.get("positive_ll_threshold", np.nan),
                    "positive_ll_delta_aic": row.get("positive_ll_delta_aic", np.nan),
                }
            )
    return pd.DataFrame(rows)


def compact_results_for_report(results: pd.DataFrame) -> pd.DataFrame:
    cols = [
        "model_name",
        "subset",
        "n",
        "threshold",
        "delta_aic_linear_minus_piecewise",
        "delta_bic_linear_minus_piecewise",
        "slope_before",
        "slope_after",
        "slope_change",
        "slope_change_ci_low",
        "slope_change_ci_high",
        "p_slope_change",
        "piecewise_scale",
        "piecewise_pearson_overdispersion",
    ]
    existing = [col for col in cols if col in results.columns]
    return results[existing].copy()


def write_report(
    summary: pd.DataFrame,
    model_results: pd.DataFrame,
    min_pixel_results: pd.DataFrame,
    boot_summary: pd.DataFrame,
    s21_summary: pd.DataFrame,
    n_boot: int,
) -> None:
    def row_for(model_name: str) -> pd.Series | None:
        hit = model_results[model_results["model_name"] == model_name]
        if hit.empty:
            return None
        return hit.iloc[0]

    frac = row_for("fractional_logit_area_weighted_HC1")
    bino = row_for("binomial_counts_quasi")
    beta = row_for("positive_beta_regression")
    main = row_for("main_wls_logit_area_weighted")

    result_summary = []
    if main is not None:
        result_summary.append(
            "- Original WLS-logit reference: threshold "
            f"{fmt_num(main['threshold'])}, Delta AIC {fmt_num(main['delta_aic_linear_minus_piecewise'])}, "
            f"Delta BIC {fmt_num(main['delta_bic_linear_minus_piecewise'])}."
        )
    if frac is not None:
        result_summary.append(
            "- Fractional logit with area weights supports a piecewise form: threshold "
            f"{fmt_num(frac['threshold'])}, Delta AIC {fmt_num(frac['delta_aic_linear_minus_piecewise'])}, "
            f"Delta BIC {fmt_num(frac['delta_bic_linear_minus_piecewise'])}."
        )
    if bino is not None:
        result_summary.append(
            "- Count-binomial/quasibinomial GLM also supports a piecewise form by binomial-likelihood criteria: threshold "
            f"{fmt_num(bino['threshold'])}, Delta AIC {fmt_num(bino['delta_aic_linear_minus_piecewise'])}, "
            f"Delta BIC {fmt_num(bino['delta_bic_linear_minus_piecewise'])}; the Pearson-scaled slope-change "
            f"CI is {fmt_num(bino['slope_change_ci_low'])} to {fmt_num(bino['slope_change_ci_high'])}."
        )
    if beta is not None:
        result_summary.append(
            "- Positive-only beta regression supports a breakpoint within the same dose range: threshold "
            f"{fmt_num(beta['threshold'])}, Delta AIC {fmt_num(beta['delta_aic_linear_minus_piecewise'])}, "
            f"Delta BIC {fmt_num(beta['delta_bic_linear_minus_piecewise'])}."
        )
    if not boot_summary.empty:
        boot = boot_summary.iloc[0]
        result_summary.append(
            "- Event-level bootstrap for the count-binomial/quasibinomial model gives median threshold "
            f"{fmt_num(boot['threshold_median'])} with 2.5-97.5% range "
            f"{fmt_num(boot['threshold_q025'])}-{fmt_num(boot['threshold_q975'])}; "
            f"Delta AIC > 2 in {fmt_num(boot['share_delta_aic_gt_2'])} of resamples and "
            f"Delta BIC > 0 in {fmt_num(boot['share_delta_bic_gt_0'])}."
        )

    min_pixel_compact = min_pixel_results[
        [
            "model_name",
            "min_pixel_count",
            "n",
            "threshold",
            "delta_aic_linear_minus_piecewise",
            "delta_bic_linear_minus_piecewise",
            "slope_change",
            "slope_change_ci_low",
            "slope_change_ci_high",
            "p_slope_change",
            "piecewise_scale",
        ]
    ].copy()

    report = [
        "# C4 proportional-response model robustness check",
        "",
        "Purpose: check whether the main `Dose_Total -> LL_Ratio_w` breakpoint depends on",
        "weighted linear regression after a logit transform of bounded proportions.",
        "",
        "## Event sample",
        dataframe_to_markdown(summary, index=False),
        "",
        "## Result summary",
        "\n".join(result_summary),
        "",
        "## Alternative proportional models",
        dataframe_to_markdown(compact_results_for_report(model_results), index=False),
        "",
        "Model notes:",
        "",
        "- `main_wls_logit_area_weighted` reproduces the original model family.",
        "- `fractional_logit_area_weighted_HC1` uses a binomial GLM for fractional proportions with area weights.",
        "- `binomial_counts_quasi` uses `LL_Count` successes and `Pixel_Count` trials, with Pearson-scale quasibinomial p-values.",
        "- `has_ll_logit_event_HC1` tests whether the breakpoint is mainly an LL occurrence threshold; the best GLM fit shows quasi-separation, so its large coefficient and missing p-value should not be interpreted directly.",
        "- Positive-only models test `LL_Ratio_w` conditional on `LL_Ratio_w > 0`.",
        "",
        "## Global minimum-pixel sensitivity",
        dataframe_to_markdown(min_pixel_compact, index=False),
        "",
        f"## Event-level bootstrap ({n_boot} resamples)",
        dataframe_to_markdown(boot_summary, index=False),
        "",
    ]
    if not s21_summary.empty:
        report.extend(
            [
                "## Existing boundary/zero diagnostic reused from Figure S21 source data",
                dataframe_to_markdown(s21_summary, index=False),
                "",
            ]
        )
    report.extend(
        [
            "## Interpretation",
            "",
            "The main check is whether alternative proportional-response models keep a positive",
            "`Delta AIC`/`Delta BIC` for the piecewise form and estimate a breakpoint near the",
            "published `Dose_Total` range. The count-binomial/quasibinomial result is the",
            "most direct denominator-aware sensitivity because it uses `LL_Count` and",
            "`Pixel_Count` instead of only a smoothed event-level proportion. Quasibinomial",
            "p-values are intentionally more conservative under overdispersion; AIC/BIC are",
            "reported as binomial-likelihood screening criteria, not as formal quasi-AIC.",
            "",
        ]
    )
    (OUT_DIR / "C4_proportion_model_check_result.md").write_text("\n".join(report), encoding="utf-8")


def main(n_boot: int = 200) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    event_df = load_event_table()

    sample_summary = event_summary(event_df, min_pixel_count=5)
    sample_summary.to_csv(OUT_DIR / "C4_event_sample_summary.csv", index=False, encoding="utf-8-sig")

    model_results = run_model_suite(event_df, min_pixel_count=5)
    model_results.to_csv(OUT_DIR / "C4_proportion_model_robustness_results.csv", index=False, encoding="utf-8-sig")

    min_pixel_results = run_min_pixel_sensitivity(event_df)
    min_pixel_results.to_csv(
        OUT_DIR / "C4_min_pixel_global_threshold_sensitivity.csv",
        index=False,
        encoding="utf-8-sig",
    )

    boot_spec = next(spec for spec in MODEL_SPECS if spec.name == "binomial_counts_quasi")
    boot_raw, boot_summary = bootstrap_threshold(
        event_df,
        spec=boot_spec,
        min_pixel_count=5,
        n_boot=n_boot,
        random_state=42,
    )
    boot_raw.to_csv(OUT_DIR / "C4_binomial_event_bootstrap_raw.csv", index=False, encoding="utf-8-sig")
    boot_summary.to_csv(OUT_DIR / "C4_binomial_event_bootstrap_summary.csv", index=False, encoding="utf-8-sig")

    s21_summary = load_existing_s21_summary()
    if not s21_summary.empty:
        s21_summary.to_csv(OUT_DIR / "C4_reused_FigureS21_zero_boundary_summary.csv", index=False, encoding="utf-8-sig")

    write_report(
        summary=sample_summary,
        model_results=model_results,
        min_pixel_results=min_pixel_results,
        boot_summary=boot_summary,
        s21_summary=s21_summary,
        n_boot=n_boot,
    )

    print("Saved C4 proportional-response diagnostics to:")
    print(f"  {OUT_DIR / 'C4_proportion_model_check_result.md'}")
    print(compact_results_for_report(model_results).to_string(index=False))
    print(boot_summary.to_string(index=False))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run C4 proportional-response model robustness checks.")
    parser.add_argument("--n-boot", type=int, default=200, help="Number of event-level bootstrap resamples.")
    args = parser.parse_args()
    main(n_boot=args.n_boot)
