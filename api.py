#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Fri Dec  4 05:09:29 2026

@author: lewiswong
"""

"""
Diabetes Education Explorer - Explicit REST API (FastAPI)
Supports multi-select filters and stratified subgroup overlays.
"""

import os
from typing import List, Optional
import numpy as np
import pandas as pd
from scipy import stats
import statsmodels.api as sm
import statsmodels.formula.api as smf
from fastapi import FastAPI, HTTPException, Query

app = FastAPI(
    title="Diabetes Education (DSMES) Informatics API",
    description="Programmatic REST API for CDC BRFSS 2023 DSMES pipeline.",
    version="2.1.0",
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
            return df
    raise FileNotFoundError("Could not locate app_data.csv or analytic_data.csv.")


DF = _load_dataset()


def _filter_df(
    duration_cat: Optional[List[str]] = None,
    insured: Optional[List[str]] = None,
    education: Optional[List[str]] = None,
) -> pd.DataFrame:
    sub = DF.copy()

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

    return sub


@app.get("/health")
def health_check():
    return {"status": "ok", "records_loaded": int(len(DF))}


@app.get("/schema")
def get_schema():
    """Returns standardized dataset schema, cleaning rules, and metadata."""
    return {
        "dataset": "CDC BRFSS 2023 (Diagnosed Diabetes Analytic Sample)",
        "total_rows": int(len(DF)),
        "cleaning_summary": {
            "inclusion": "DIABETE4 == 1, valid DIABEDU1 (1-6, 8), valid DIABAGE4 (1-97), non-null _AGE80.",
            "negative_duration_handling": "Dropped 237 negative durations caused by _AGE80 top-coding at age 80.",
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
    page = sub.iloc[offset : offset + limit].replace({np.nan: None})
    return {
        "total_matching_rows": int(len(sub)),
        "limit": limit,
        "offset": offset,
        "records": page.to_dict(orient="records"),
    }


def _compute_dist(sub: pd.DataFrame, label: str, z: float) -> list:
    total_n = len(sub)
    total_w = sub["_LLCPWT"].sum()
    n_eff = float((total_w ** 2) / (sub["_LLCPWT"] ** 2).sum()) if total_w > 0 else 0.0
    out = []
    for cat in EDU_ORDER:
        mask = sub["edu_recency"] == cat
        p_unw = float(mask.mean()) if total_n > 0 else 0.0
        se_unw = float(np.sqrt(p_unw * (1 - p_unw) / total_n)) if total_n > 0 else 0.0

        w_cat = sub.loc[mask, "_LLCPWT"].sum()
        p_w = float(w_cat / total_w) if total_w > 0 else 0.0
        se_w = float(np.sqrt(p_w * (1 - p_w) / n_eff)) if n_eff > 0 else 0.0

        out.append({
            "group": label,
            "edu_recency": cat,
            "unweighted_pct": round(p_unw * 100, 2),
            "unweighted_ci_low": round(max(0.0, p_unw - z * se_unw) * 100, 2),
            "unweighted_ci_high": round(min(1.0, p_unw + z * se_unw) * 100, 2),
            "weighted_pct": round(p_w * 100, 2),
            "weighted_ci_low": round(max(0.0, p_w - z * se_w) * 100, 2),
            "weighted_ci_high": round(min(1.0, p_w + z * se_w) * 100, 2),
            "abs_diff_pct_pts": round(abs(p_w - p_unw) * 100, 2),
        })
    return out


@app.get("/analysis/association")
def analysis_association(
    duration_cat: Optional[List[str]] = Query(default=None),
    insured: Optional[List[str]] = Query(default=None),
    education: Optional[List[str]] = Query(default=None),
    stratify_by: str = Query(default="none"),
    confidence_level: float = Query(default=0.95, ge=0.80, le=0.99),
):
    """Analysis 1: Chi-Square test + Unweighted vs. Survey-Weighted DSMES recency."""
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
    ct = pd.crosstab(chi_df["duration_cat"], chi_df["edu_recency"])
    ct = ct.loc[(ct.sum(axis=1) > 0), (ct.sum(axis=0) > 0)]
    if ct.shape[0] >= 2 and ct.shape[1] >= 2:
        chi2, p_val, dof, _ = stats.chi2_contingency(ct)
        n_chi = ct.values.sum()
        cramers_v = float(np.sqrt(chi2 / (n_chi * (min(ct.shape) - 1))))
    else:
        chi2, p_val, dof, cramers_v = 0.0, 1.0, 0, 0.0

    z = float(stats.norm.ppf(1 - (1 - confidence_level) / 2))
    distribution = _compute_dist(sub, "Selected Combined Group", z)

    stratified_distribution = []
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
        "chi_square_test": {
            "chi2_statistic": round(float(chi2), 2),
            "degrees_of_freedom": int(dof),
            "p_value": float(p_val),
            "cramers_v": round(cramers_v, 4),
            "significant_at_0_05": bool(p_val < 0.05),
        },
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

    f_dur = 'C(duration_cat, Treatment(reference="0-4 years"))'
    f_ins = 'C(insured, Treatment(reference="Insured"))'
    f_edu = 'C(education, Treatment(reference="College Grad"))'
    formula = f"y ~ {f_dur} + {f_ins} + {f_edu}"

    if use_weights:
        norm_weights = reg_df["_LLCPWT"] / reg_df["_LLCPWT"].mean()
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

    alpha = 1 - confidence_level
    ci = model.conf_int(alpha=alpha)

    terms = []
    for term in model.params.index:
        if term == "Intercept":
            continue
        terms.append({
            "predictor": _format_predictor_name(term),
            "odds_ratio": round(float(np.exp(model.params[term])), 3),
            "ci_low": round(float(np.exp(ci.loc[term, 0])), 3),
            "ci_high": round(float(np.exp(ci.loc[term, 1])), 3),
            "p_value": round(float(model.pvalues[term]), 5),
        })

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
    cutoffs = sorted(list(set([65, 70, 75, 79, 80, max_age_cutoff])))
    rows = []
    for cap in cutoffs:
        sub = DF[DF["_AGE80"] <= cap]
        never_pct = float((sub["edu_recency"] == "Never attended").mean() * 100)
        old_pct = float((sub["edu_recency"] == "10+ years ago").mean() * 100)
        recent_pct = float((sub["edu_recency"] == "Within past year").mean() * 100)
        rows.append({
            "max_age_cutoff": int(cap),
            "sample_n": int(len(sub)),
            "never_attended_pct": round(never_pct, 2),
            "ten_plus_years_ago_pct": round(old_pct, 2),
            "within_past_year_pct": round(recent_pct, 2),
            "is_selected_cutoff": bool(cap == max_age_cutoff),
        })

    return {
        "analysis": "top_coding_sensitivity_analysis",
        "parameters": {"max_age_cutoff": max_age_cutoff},
        "note": "Evaluates whether BRFSS _AGE80 top-coding at age 80 distorts DSMES estimates.",
        "sensitivity_curve": rows,
    }