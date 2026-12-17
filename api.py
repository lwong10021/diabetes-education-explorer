#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Wed Dec  6, 2026

@author: lewiswong
"""
"""
Diabetes Education Explorer - Explicit REST API (FastAPI) v2.2.0
Serves standardized BRFSS 2023 data, descriptive summaries, and three
survey-aware analyses as JSON.
"""

import math
import os
import traceback
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import JSONResponse
from scipy import stats
import statsmodels.api as sm
import statsmodels.formula.api as smf

app = FastAPI(
    title="Diabetes Education (DSMES) Informatics API",
    description="Programmatic REST API for CDC BRFSS 2023 DSMES pipeline.",
    version="2.2.0",
)

EDU_ORDER = [
    "Within past year",
    "Within past 2 years",
    "Within past 3 years",
    "Within past 5 years",
    "Within past 10 years",
    "10+ years ago",
    "Never attended",
]
DURATION_ORDER = ["0-4 years", "5-9 years", "10-19 years", "20+ years"]
INSURED_OPTIONS = ["Insured", "Uninsured"]
EDUCATION_OPTIONS = [
    "Less than High School",
    "High School Grad",
    "Some College",
    "College Grad",
]


@app.exception_handler(Exception)
async def unhandled_exception_handler(request: Request, exc: Exception):
    traceback.print_exc()
    return JSONResponse(
        status_code=500,
        content={"detail": f"{type(exc).__name__}: {exc}"},
    )


def _safe_float(val: Any, digits: Optional[int] = None) -> Optional[float]:
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(f):
        return None
    return round(f, digits) if digits is not None else f


def _load_dataset() -> pd.DataFrame:
    candidate_paths = [
        "data/processed/app_data.csv",
        "app_data.csv",
        "data/processed/analytic_data.csv",
        "analytic_data.csv",
    ]
    for path in candidate_paths:
        if os.path.exists(path):
            df = pd.read_csv(path)
            df["edu_recency"] = pd.Categorical(
                df["edu_recency"], categories=EDU_ORDER, ordered=True
            )
            df["duration_cat"] = pd.Categorical(
                df["duration_cat"], categories=DURATION_ORDER, ordered=True
            )
            for col in ("duration", "_LLCPWT", "_STSTR", "_PSU", "_AGE80", "DIABAGE4"):
                if col in df.columns:
                    df[col] = pd.to_numeric(df[col], errors="coerce")
            df["_LLCPWT"] = df["_LLCPWT"].fillna(0.0)
            return df
    raise FileNotFoundError("Could not locate app_data.csv or analytic_data.csv.")


DF = _load_dataset()
HAS_DESIGN_COLS = "_STSTR" in DF.columns and "_PSU" in DF.columns


def _filter_df(
    duration_cat: Optional[List[str]] = None,
    insured: Optional[List[str]] = None,
    education: Optional[List[str]] = None,
) -> pd.DataFrame:
    sub = DF

    if duration_cat:
        invalid = [x for x in duration_cat if x not in DURATION_ORDER]
        if invalid:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid duration_cat: {invalid}. Allowed: {DURATION_ORDER}",
            )
        sub = sub[sub["duration_cat"].isin(duration_cat)]

    if insured:
        invalid = [x for x in insured if x not in INSURED_OPTIONS]
        if invalid:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid insured: {invalid}. Allowed: {INSURED_OPTIONS}",
            )
        sub = sub[sub["insured"].isin(insured)]

    if education:
        invalid = [x for x in education if x not in EDUCATION_OPTIONS]
        if invalid:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid education: {invalid}. Allowed: {EDUCATION_OPTIONS}",
            )
        sub = sub[sub["education"].isin(education)]

    return sub.copy()


def _run_chi_square(df_in: pd.DataFrame) -> Dict[str, Any]:
    ct = pd.crosstab(df_in["duration_cat"], df_in["edu_recency"])
    ct = ct.loc[(ct.sum(axis=1) > 0), (ct.sum(axis=0) > 0)]
    if ct.shape[0] >= 2 and ct.shape[1] >= 2:
        obs = ct.to_numpy(dtype=float)
        chi2, p_val, dof, _ = stats.chi2_contingency(obs)
        n_chi = float(obs.sum())
        denom = n_chi * (min(obs.shape) - 1)
        cramers_v = float(np.sqrt(chi2 / denom)) if denom > 0 else 0.0
    else:
        chi2, p_val, dof, cramers_v = 0.0, 1.0, 0, 0.0
    return {
        "chi2_statistic": _safe_float(chi2, 2),
        "degrees_of_freedom": int(dof),
        "p_value": _safe_float(p_val),
        "cramers_v": _safe_float(cramers_v, 4),
        "significant_at_0_05": bool(p_val < 0.05),
    }


def _design_se(
    y: np.ndarray,
    w: np.ndarray,
    p_w: float,
    total_w: float,
    ststr: np.ndarray,
    psu: np.ndarray,
) -> Optional[float]:
    if total_w <= 0 or len(y) < 2:
        return None
    valid_meta = np.isfinite(ststr) & np.isfinite(psu)
    if not valid_meta.any():
        return None

    z_i = (w[valid_meta] * (y[valid_meta] - p_w)) / total_w
    tmp = pd.DataFrame(
        {"_STSTR": ststr[valid_meta], "_PSU": psu[valid_meta], "z": z_i}
    )
    psu_tot = tmp.groupby(["_STSTR", "_PSU"], sort=False)["z"].sum()
    grp = psu_tot.groupby(level=0, sort=False)
    n_h = grp.transform("count")
    mean_h = grp.transform("mean")
    multi = n_h >= 2
    if not multi.any():
        return None
    var_h = ((psu_tot - mean_h) ** 2) * (n_h / (n_h - 1)).where(multi, 0.0)
    var_design = float(var_h[multi].sum())
    if not math.isfinite(var_design) or var_design < 0:
        return None
    return float(np.sqrt(var_design))


def _compute_dist(sub: pd.DataFrame, label: str, z: float) -> List[Dict[str, Any]]:
    total_n = len(sub)
    w = sub["_LLCPWT"].to_numpy(dtype=float)
    total_w = float(w.sum())
    sum_w2 = float((w ** 2).sum())
    n_eff = float((total_w ** 2) / sum_w2) if total_w > 0 and sum_w2 > 0 else 0.0

    if HAS_DESIGN_COLS:
        ststr = sub["_STSTR"].to_numpy(dtype=float)
        psu = sub["_PSU"].to_numpy(dtype=float)
    else:
        ststr = np.array([])
        psu = np.array([])

    out = []
    for cat in EDU_ORDER:
        mask = (sub["edu_recency"] == cat).to_numpy(dtype=bool)
        count = int(mask.sum())
        y = mask.astype(float)

        p_unw = float(count / total_n) if total_n > 0 else 0.0
        se_unw = float(np.sqrt(p_unw * (1.0 - p_unw) / total_n)) if total_n > 0 else 0.0

        w_cat = float(w[mask].sum())
        p_w = float(w_cat / total_w) if total_w > 0 else 0.0
        se_kish = float(np.sqrt(p_w * (1.0 - p_w) / n_eff)) if n_eff > 0 else 0.0

        se_des = (
            _design_se(y, w, p_w, total_w, ststr, psu)
            if HAS_DESIGN_COLS
            else None
        )
        if se_des is None:
            se_des = se_kish

        var_srs_unw = (p_unw * (1.0 - p_unw) / total_n) if total_n > 0 else 0.0
        deff = (
            _safe_float((se_des ** 2) / var_srs_unw, 2)
            if var_srs_unw > 0
            else None
        )

        out.append(
            {
                "group": label,
                "edu_recency": cat,
                "n": int(total_n),
                "count": count,
                "unweighted_pct": _safe_float(p_unw * 100, 2),
                "unweighted_ci_low": _safe_float(max(0.0, p_unw - z * se_unw) * 100, 2),
                "unweighted_ci_high": _safe_float(min(1.0, p_unw + z * se_unw) * 100, 2),
                "weighted_pct": _safe_float(p_w * 100, 2),
                "kish_ci_low": _safe_float(max(0.0, p_w - z * se_kish) * 100, 2),
                "kish_ci_high": _safe_float(min(1.0, p_w + z * se_kish) * 100, 2),
                "design_ci_low": _safe_float(max(0.0, p_w - z * se_des) * 100, 2),
                "design_ci_high": _safe_float(min(1.0, p_w + z * se_des) * 100, 2),
                "design_effect": deff,
                "abs_diff_pct_pts": _safe_float(abs(p_w - p_unw) * 100, 2),
            }
        )
    return out


def _cat_summary(col: str, order: List[str]) -> List[Dict[str, Any]]:
    total_n = len(DF)
    w = DF["_LLCPWT"].to_numpy(dtype=float)
    total_w = float(w.sum())
    rows = []
    for lvl in order:
        mask = (DF[col] == lvl).to_numpy(dtype=bool)
        n = int(mask.sum())
        rows.append(
            {
                "category": lvl,
                "n": n,
                "unweighted_pct": _safe_float((n / total_n) * 100, 2) if total_n else 0.0,
                "weighted_pct": _safe_float((float(w[mask].sum()) / total_w) * 100, 2)
                if total_w > 0
                else 0.0,
            }
        )
    miss_mask = DF[col].isna().to_numpy(dtype=bool)
    n_miss = int(miss_mask.sum())
    if n_miss > 0:
        rows.append(
            {
                "category": "Missing",
                "n": n_miss,
                "unweighted_pct": _safe_float((n_miss / total_n) * 100, 2) if total_n else 0.0,
                "weighted_pct": _safe_float((float(w[miss_mask].sum()) / total_w) * 100, 2)
                if total_w > 0
                else 0.0,
            }
        )
    return rows


def _num_summary(col: str) -> Dict[str, Any]:
    s = DF[col].dropna()
    if s.empty:
        return {}
    return {
        "n": int(len(s)),
        "mean": _safe_float(s.mean(), 2),
        "sd": _safe_float(s.std(), 2),
        "median": _safe_float(s.median(), 2),
        "q25": _safe_float(s.quantile(0.25), 2),
        "q75": _safe_float(s.quantile(0.75), 2),
        "min": _safe_float(s.min(), 2),
        "max": _safe_float(s.max(), 2),
    }


def _clean_record(rec: Dict[str, Any]) -> Dict[str, Any]:
    cleaned = {}
    for k, v in rec.items():
        if pd.isna(v):
            cleaned[k] = None
        elif isinstance(v, (np.floating, float)):
            cleaned[k] = _safe_float(v)
        elif isinstance(v, np.integer):
            cleaned[k] = int(v)
        else:
            cleaned[k] = v
    return cleaned


@app.get("/health")
def health_check():
    return {"status": "ok", "records_loaded": int(len(DF))}


@app.get("/schema")
def get_schema():
    """Returns standardized dataset schema, missingness, and cleaning rules."""
    missing_counts = {col: int(DF[col].isna().sum()) for col in DF.columns}
    return {
        "dataset": "CDC BRFSS 2023 (Diagnosed Diabetes Analytic Sample)",
        "total_rows": int(len(DF)),
        "missing_value_counts": missing_counts,
        "cleaning_summary": {
            "inclusion": "DIABETE4 == 1, valid DIABEDU1 (1-6, 8), valid DIABAGE4 (1-97), non-null _AGE80.",
            "negative_duration_handling": "Dropped 237 negative durations caused by _AGE80 top-coding at age 80.",
            "design_variables": "Retained _LLCPWT, _STSTR, and _PSU for survey-weighted design-based inference.",
        },
        "columns": {
            "duration": {"type": "float", "description": "Estimated years since diagnosis (_AGE80 - DIABAGE4)"},
            "duration_cat": {"type": "category", "values": DURATION_ORDER},
            "edu_recency": {"type": "category", "values": EDU_ORDER},
            "insured": {"type": "string", "values": INSURED_OPTIONS},
            "education": {"type": "string", "values": EDUCATION_OPTIONS},
            "_LLCPWT": {"type": "float", "description": "CDC BRFSS final raking survey weight"},
            "_STSTR": {"type": "float", "description": "BRFSS sample design stratification variable"},
            "_PSU": {"type": "float", "description": "Primary Sampling Unit"},
            "_AGE80": {"type": "float", "description": "Imputed age top-coded at 80"},
            "DIABAGE4": {"type": "float", "description": "Age at diabetes diagnosis"},
        },
    }


@app.get("/summary")
def get_summary():
    """Descriptive statistics separated from inferential analyses."""
    return {
        "total_rows": int(len(DF)),
        "top_coded_at_80_n": int((DF["_AGE80"] == 80).sum()) if "_AGE80" in DF.columns else None,
        "categorical": {
            "duration_cat": _cat_summary("duration_cat", DURATION_ORDER),
            "insured": _cat_summary("insured", INSURED_OPTIONS),
            "education": _cat_summary("education", EDUCATION_OPTIONS),
            "edu_recency": _cat_summary("edu_recency", EDU_ORDER),
        },
        "numeric": {
            col: _num_summary(col)
            for col in ("duration", "_AGE80", "DIABAGE4", "_LLCPWT")
            if col in DF.columns
        },
    }


@app.get("/data")
def get_data(
    duration_cat: Optional[List[str]] = Query(default=None),
    insured: Optional[List[str]] = Query(default=None),
    education: Optional[List[str]] = Query(default=None),
    limit: int = Query(default=50, ge=1, le=500),
    offset: int = Query(default=0, ge=0),
):
    """Returns a paginated, multi-filtered JSON subset of standardized records."""
    sub = _filter_df(duration_cat, insured, education)
    page = sub.iloc[offset : offset + limit]
    records = [_clean_record(r) for r in page.to_dict(orient="records")]
    return {
        "total_matching_rows": int(len(sub)),
        "limit": limit,
        "offset": offset,
        "records": records,
    }


@app.get("/analysis/association")
def analysis_association(
    duration_cat: Optional[List[str]] = Query(default=None),
    insured: Optional[List[str]] = Query(default=None),
    education: Optional[List[str]] = Query(default=None),
    stratify_by: str = Query(default="none"),
    confidence_level: float = Query(default=0.95, ge=0.80, le=0.99),
):
    """Analysis 1: Chi-Square test + Unweighted vs. Design-Based Weighted DSMES recency."""
    valid_strata = ["none", "duration_cat", "insured", "education"]
    if stratify_by not in valid_strata:
        raise HTTPException(
            status_code=400, detail=f"Invalid stratify_by. Choose from {valid_strata}."
        )

    sub = _filter_df(duration_cat, insured, education)
    if len(sub) < 30:
        raise HTTPException(
            status_code=400,
            detail="Subgroup has fewer than 30 respondents; estimates are unstable.",
        )

    chi_df = _filter_df(None, insured, education)
    chi_res = _run_chi_square(chi_df)

    z = float(stats.norm.ppf(1.0 - (1.0 - confidence_level) / 2.0))
    distribution = _compute_dist(sub, "Selected Combined Group", z)

    stratified_distribution: List[Dict[str, Any]] = []
    if stratify_by != "none":
        levels = (
            DURATION_ORDER
            if stratify_by == "duration_cat"
            else INSURED_OPTIONS
            if stratify_by == "insured"
            else EDUCATION_OPTIONS
        )
        for lvl in levels:
            grp_df = sub[sub[stratify_by] == lvl]
            if len(grp_df) >= 10:
                stratified_distribution.extend(_compute_dist(grp_df, str(lvl), z))

    return {
        "analysis": "association_and_survey_weighting",
        "parameters": {
            "duration_cat": duration_cat or DURATION_ORDER,
            "insured": insured or INSURED_OPTIONS,
            "education": education or EDUCATION_OPTIONS,
            "stratify_by": stratify_by,
            "confidence_level": confidence_level,
        },
        "subgroup_n": int(len(sub)),
        "chi_square_test": chi_res,
        "distribution": distribution,
        "stratified_distribution": stratified_distribution,
    }


def _format_predictor_name(raw_term: str) -> str:
    if "[T." in raw_term:
        level = raw_term.split("[T.")[1].rstrip("]")
        if "duration_cat" in raw_term:
            return f"Duration: {level}"
        if "insured" in raw_term:
            return f"Insurance: {level}"
        if "education" in raw_term:
            return f"Education: {level}"
    return raw_term


@app.get("/analysis/regression")
def analysis_regression(
    outcome_target: str = Query(default="never_attended"),
    use_weights: bool = Query(default=True),
    confidence_level: float = Query(default=0.95, ge=0.80, le=0.99),
):
    """Analysis 2: Multivariable Logistic Regression predicting DSMES outcome."""
    valid_outcomes = ["never_attended", "recent_1yr"]
    if outcome_target not in valid_outcomes:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid outcome_target. Choose from {valid_outcomes}.",
        )

    cols = ["duration_cat", "edu_recency", "insured", "education", "_LLCPWT"]
    reg_df = DF[cols].dropna().copy()
    if outcome_target == "never_attended":
        reg_df["y"] = (reg_df["edu_recency"] == "Never attended").astype(int)
    else:
        reg_df["y"] = (reg_df["edu_recency"] == "Within past year").astype(int)

    # Convert to plain strings for maximum compatibility with pandas 3.x + statsmodels
    for col in ("duration_cat", "insured", "education"):
        reg_df[col] = reg_df[col].astype(str)

    f_dur = 'C(duration_cat, Treatment(reference="0-4 years"))'
    f_ins = 'C(insured, Treatment(reference="Insured"))'
    f_edu = 'C(education, Treatment(reference="College Grad"))'
    formula = f"y ~ {f_dur} + {f_ins} + {f_edu}"

    if use_weights:
        mean_w = float(reg_df["_LLCPWT"].mean())
        norm_weights = reg_df["_LLCPWT"] / mean_w
        model = smf.glm(
            formula=formula,
            data=reg_df,
            family=sm.families.Binomial(),
            freq_weights=norm_weights,
        ).fit()
    else:
        model = smf.glm(
            formula=formula,
            data=reg_df,
            family=sm.families.Binomial(),
        ).fit()

    alpha = 1.0 - confidence_level
    ci = model.conf_int(alpha=alpha)

    terms = []
    for term in model.params.index:
        if term == "Intercept":
            continue
        terms.append(
            {
                "predictor": _format_predictor_name(term),
                "odds_ratio": _safe_float(np.exp(model.params[term]), 3),
                "ci_low": _safe_float(np.exp(ci.loc[term, 0]), 3),
                "ci_high": _safe_float(np.exp(ci.loc[term, 1]), 3),
                "p_value": _safe_float(model.pvalues[term], 5),
            }
        )

    return {
        "analysis": "multivariable_logistic_regression",
        "parameters": {
            "outcome_target": outcome_target,
            "use_weights": use_weights,
            "confidence_level": confidence_level,
        },
        "n_observations": int(len(reg_df)),
        "reference_categories": {
            "duration_cat": "0-4 years",
            "insured": "Insured",
            "education": "College Grad",
        },
        "coefficients": terms,
    }


@app.get("/analysis/sensitivity")
def analysis_sensitivity(
    max_age_cutoff: int = Query(default=79, ge=50, le=80),
):
    """Analysis 3: Sensitivity Analysis evaluating BRFSS _AGE80 top-coding."""
    cutoffs = sorted(list({65, 70, 75, 79, 80, max_age_cutoff}))
    rows = []
    for cap in cutoffs:
        sub = DF[DF["_AGE80"] <= cap]
        d04 = sub[sub["duration_cat"] == "0-4 years"]
        d20 = sub[sub["duration_cat"] == "20+ years"]

        never_0_4 = float((d04["edu_recency"] == "Never attended").mean() * 100) if len(d04) else None
        never_20 = float((d20["edu_recency"] == "Never attended").mean() * 100) if len(d20) else None
        old_0_4 = float((d04["edu_recency"] == "10+ years ago").mean() * 100) if len(d04) else None
        old_20 = float((d20["edu_recency"] == "10+ years ago").mean() * 100) if len(d20) else None
        gap = (never_0_4 - never_20) if (never_0_4 is not None and never_20 is not None) else None
        chi_res = _run_chi_square(sub)

        rows.append(
            {
                "max_age_cutoff": int(cap),
                "sample_n": int(len(sub)),
                "n_20_plus": int(len(d20)),
                "never_0_4_pct": _safe_float(never_0_4, 2),
                "never_20_plus_pct": _safe_float(never_20, 2),
                "never_gap_pts": _safe_float(gap, 2),
                "old_0_4_pct": _safe_float(old_0_4, 2),
                "old_20_plus_pct": _safe_float(old_20, 2),
                "never_attended_pct": _safe_float((sub["edu_recency"] == "Never attended").mean() * 100, 2),
                "ten_plus_years_ago_pct": _safe_float((sub["edu_recency"] == "10+ years ago").mean() * 100, 2),
                "within_past_year_pct": _safe_float((sub["edu_recency"] == "Within past year").mean() * 100, 2),
                "chi2_statistic": chi_res["chi2_statistic"],
                "p_value": chi_res["p_value"],
                "is_selected_cutoff": bool(cap == max_age_cutoff),
            }
        )

    return {
        "analysis": "top_coding_sensitivity_analysis",
        "parameters": {"max_age_cutoff": max_age_cutoff},
        "note": "Evaluates whether BRFSS _AGE80 top-coding at age 80 distorts duration contrasts.",
        "sensitivity_curve": rows,
    }