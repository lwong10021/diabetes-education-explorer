#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Diabetes Education (DSMES) Explorer - Streamlit Dashboard
Draws every statistic and chart from live HTTP calls to api.py (v2.2.0).
"""

import os
import subprocess
import sys
import time
from typing import Any, Dict, List, Optional, Tuple

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import requests
import streamlit as st

st.set_page_config(
    page_title="Diabetes Education (DSMES) Explorer",
    page_icon="🩺",
    layout="wide",
)

API_BASE_URL = os.environ.get("API_BASE_URL", "http://127.0.0.1:8000").rstrip("/")

DURATION_OPTIONS = ["0-4 years", "5-9 years", "10-19 years", "20+ years"]
INSURED_OPTIONS = ["Insured", "Uninsured"]
EDUCATION_OPTIONS = [
    "Less than High School",
    "High School Grad",
    "Some College",
    "College Grad",
]
EDU_ORDER = [
    "Within past year",
    "Within past 2 years",
    "Within past 3 years",
    "Within past 5 years",
    "Within past 10 years",
    "10+ years ago",
    "Never attended",
]


@st.cache_resource
def ensure_api_server() -> None:
    """Start FastAPI automatically if not already listening (logs stay visible)."""
    try:
        r = requests.get(f"{API_BASE_URL}/health", timeout=1.5)
        if r.ok:
            return
    except requests.RequestException:
        pass

    if "127.0.0.1" not in API_BASE_URL and "localhost" not in API_BASE_URL:
        return

    subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "api:app", "--host", "127.0.0.1", "--port", "8000"],
    )
    for _ in range(40):
        try:
            r = requests.get(f"{API_BASE_URL}/health", timeout=1.0)
            if r.ok:
                return
        except requests.RequestException:
            time.sleep(0.5)


ensure_api_server()


def _freeze_params(params: Optional[Dict[str, Any]]) -> Tuple[Tuple[str, str], ...]:
    if not params:
        return ()
    pairs: List[Tuple[str, str]] = []
    for k, val in params.items():
        if val is None:
            continue
        if isinstance(val, (list, tuple)):
            for item in val:
                pairs.append((k, str(item)))
        elif isinstance(val, bool):
            pairs.append((k, "true" if val else "false"))
        else:
            pairs.append((k, str(val)))
    return tuple(sorted(pairs))


@st.cache_data(ttl=900, show_spinner=False)
def _cached_get(url: str, params_tuple: Tuple[Tuple[str, str], ...]) -> Tuple[Dict[str, Any], str]:
    resp = requests.get(url, params=list(params_tuple), timeout=30)
    if not resp.ok:
        try:
            detail = resp.json().get("detail", resp.text)
        except Exception:
            detail = resp.text
        raise RuntimeError(f"API Error ({resp.status_code}) at `{resp.url}`: {detail}")
    return resp.json(), resp.url


def safe_call(
    endpoint: str,
    params: Optional[Dict[str, Any]] = None,
) -> Tuple[Optional[Dict[str, Any]], str]:
    """Query the API with 15-minute caching; display errors inline without stopping other tabs."""
    url = f"{API_BASE_URL}{endpoint}"
    params_tuple = _freeze_params(params)
    try:
        return _cached_get(url, params_tuple)
    except requests.RequestException as exc:
        st.error(f"Could not connect to FastAPI server at `{url}`: {exc}")
        return None, url
    except RuntimeError as exc:
        st.error(str(exc))
        return None, url


# ---------------------------------------------------------------------------
# Sidebar Filters (omitting a filter includes all levels + missing rows)
# ---------------------------------------------------------------------------
st.sidebar.header("Filter Population (Multi-Select)")

selected_durations = st.sidebar.multiselect(
    "Diagnosis Duration",
    options=DURATION_OPTIONS,
    default=DURATION_OPTIONS,
)
selected_insured = st.sidebar.multiselect(
    "Health Insurance Status",
    options=INSURED_OPTIONS,
    default=INSURED_OPTIONS,
)
selected_education = st.sidebar.multiselect(
    "Educational Attainment",
    options=EDUCATION_OPTIONS,
    default=EDUCATION_OPTIONS,
)
confidence_level = st.sidebar.slider(
    "Confidence Level",
    min_value=0.80,
    max_value=0.99,
    value=0.95,
    step=0.01,
)

empty_filter = not selected_durations or not selected_insured or not selected_education
base_filter_params: Dict[str, Any] = {}
if set(selected_durations) != set(DURATION_OPTIONS):
    base_filter_params["duration_cat"] = selected_durations
if set(selected_insured) != set(INSURED_OPTIONS):
    base_filter_params["insured"] = selected_insured
if set(selected_education) != set(EDUCATION_OPTIONS):
    base_filter_params["education"] = selected_education

# ---------------------------------------------------------------------------
# Header & 5-Tab Navigation
# ---------------------------------------------------------------------------
st.title("Beyond the Diagnosis: Diabetes Education (DSMES) Pipeline")
st.caption("CDC BRFSS 2023 Pipeline | Powered by live HTTP calls to api.py (v2.2.0)")

if empty_filter:
    st.warning("Select at least one option in every sidebar filter to query filtered endpoints.")

tab1, tab2, tab3, tab4, tab5 = st.tabs(
    [
        "1. Pipeline and Data",
        "2. Association and Layered Comparison",
        "3. Logistic Regression",
        "4. Sensitivity Analysis",
        "5. API Docs, Validation and Scalability",
    ]
)

# ---------------------------------------------------------------------------
# TAB 1: Pipeline and Data
# ---------------------------------------------------------------------------
with tab1:
    st.subheader("End-to-End Pipeline Architecture")
    st.markdown(
        """
| Stage | Artifact | Role |
| :--- | :--- | :--- |
| 1. Acquire | `LLCP2023.XPT` (1.21 GB) | Public-use CDC BRFSS 2023 survey file |
| 2. Clean + Standardize | `FinalInformatics01.py` | Filters cohort, derives duration, drops 237 negatives |
| 3. Store | `analytic_data.csv` (25 MB), `app_data.csv` (2.2 MB) | Master archive and 10-column API table |
| 4. REST API | `api.py` (FastAPI v2.2.0) | Single statistical source of truth returning JSON |
| 5. Dashboard | `app.py` (Streamlit) | HTTP-only client; no local statistical logic |
        """
    )

    health_data, health_url = safe_call("/health")
    schema_data, _ = safe_call("/schema")
    summary_data, summary_url = safe_call("/summary")

    total_n = (health_data or {}).get("records_loaded") or (schema_data or {}).get("total_rows")
    top_coded_n = (summary_data or {}).get("top_coded_at_80_n")

    c1, c2, c3 = st.columns(3)
    c1.metric("Final Analytic Sample (N)", f"{int(total_n):,}" if total_n is not None else "—")
    c2.metric("Negative Durations Dropped", "237")
    c3.metric("Top-Coded at Age 80", f"{int(top_coded_n):,}" if top_coded_n is not None else "—")

    st.info(
        "**Cleaning Justification:** Dropped 237 negative durations caused by `_AGE80` top-coding at age 80. "
        "Using `abs()` would misclassify older adults diagnosed after age 80."
    )

    if summary_data:
        st.subheader("Descriptive Summary (via GET /summary)")
        cat_block = summary_data.get("categorical", {})
        rec_df = pd.DataFrame(cat_block.get("edu_recency", []))
        if not rec_df.empty:
            fig_rec = go.Figure()
            fig_rec.add_trace(
                go.Bar(
                    name="Unweighted %",
                    x=rec_df["category"],
                    y=rec_df["unweighted_pct"],
                    marker_color="#2b5c8f",
                )
            )
            fig_rec.add_trace(
                go.Bar(
                    name="Survey-Weighted % (_LLCPWT)",
                    x=rec_df["category"],
                    y=rec_df["weighted_pct"],
                    marker_color="#d95f02",
                )
            )
            fig_rec.update_layout(
                barmode="group",
                title="Overall DSMES Recency: Unweighted vs. Survey-Weighted",
                yaxis_title="% of Adults with Diagnosed Diabetes",
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            )
            st.plotly_chart(fig_rec, width="stretch")
            st.caption(f"Live API Call: `{summary_url}`")

        d_cols = st.columns(3)
        for col_widget, (key, title) in zip(
            d_cols,
            [
                ("duration_cat", "Diagnosis Duration"),
                ("insured", "Health Insurance"),
                ("education", "Education"),
            ],
        ):
            with col_widget:
                st.markdown(f"**{title}**")
                st.dataframe(pd.DataFrame(cat_block.get(key, [])), width="stretch", hide_index=True)

    st.subheader("Live Standardized Data Preview (via GET /data)")
    if not empty_filter:
        data_payload, data_url = safe_call("/data", {**base_filter_params, "limit": 10})
        if data_payload:
            records_list = data_payload.get("records", [])
            matching_n = data_payload.get("total_matching_rows", len(records_list))
            st.dataframe(pd.DataFrame(records_list), width="stretch", hide_index=True)
            st.caption(f"Live API Call: `{data_url}` | Total Matching Rows: **{int(matching_n):,}**")

# ---------------------------------------------------------------------------
# TAB 2: Association and Layered Comparison
# ---------------------------------------------------------------------------
with tab2:
    st.subheader("DSMES Recency by Diagnosis Duration and Subgroup Layering")
    if empty_filter:
        st.info("Adjust sidebar filters to run the association analysis.")
    else:
        c_cat, c_wt, c_lay = st.columns(3)
        selected_recency = c_cat.selectbox(
            "Recency Category to Track:",
            options=EDU_ORDER,
            index=EDU_ORDER.index("Never attended"),
        )
        weight_mode = c_wt.radio(
            "Estimate Mode:",
            options=["Survey-Weighted (Design CI)", "Unweighted (Naive CI)"],
            horizontal=False,
        )
        stratify_by = c_lay.selectbox(
            "Optional Layer Comparison:",
            options=["none", "insured", "education"],
            format_func=lambda x: {
                "none": "None",
                "insured": "Health Insurance Status",
                "education": "Educational Attainment",
            }[x],
        )

        use_weighted = weight_mode.startswith("Survey-Weighted")
        pct_col = "weighted_pct" if use_weighted else "unweighted_pct"
        lo_col = "design_ci_low" if use_weighted else "unweighted_ci_low"
        hi_col = "design_ci_high" if use_weighted else "unweighted_ci_high"

        dur_data, dur_url = safe_call(
            "/analysis/association",
            {
                **base_filter_params,
                "stratify_by": "duration_cat",
                "confidence_level": confidence_level,
            },
        )

        if dur_data:
            chi = dur_data.get("chi_square_test", {})
            p_val = chi.get("p_value")
            m1, m2, m3, m4, m5 = st.columns(5)
            m1.metric("Filtered Sample (N)", f"{int(dur_data.get('subgroup_n', 0)):,}")
            m2.metric("Chi-Square (Unweighted)", f"{chi.get('chi2_statistic', 0.0):.2f}")
            m3.metric("Degrees of Freedom", f"{chi.get('degrees_of_freedom', 0)}")
            m4.metric("Cramér's V", f"{chi.get('cramers_v', 0.0):.4f}")
            m5.metric(
                "p-value",
                "< 0.0001" if (p_val is not None and p_val < 0.0001) else (f"{p_val:.4f}" if p_val is not None else "—"),
            )

            strat_df = pd.DataFrame(dur_data.get("stratified_distribution", []))
            if not strat_df.empty:
                sel_df = strat_df[strat_df["edu_recency"] == selected_recency].copy()
                sel_df["group"] = pd.Categorical(sel_df["group"], categories=DURATION_OPTIONS, ordered=True)
                sel_df = sel_df.sort_values("group")

                hi_max = sel_df[hi_col].max() if not sel_df.empty else None
                y_max = max(85, float(hi_max) + 10) if pd.notna(hi_max) else 100

                fig_dur = go.Figure()
                fig_dur.add_trace(
                    go.Bar(
                        x=sel_df["group"],
                        y=sel_df[pct_col],
                        marker_color="#d95f02" if use_weighted else "#2b5c8f",
                        error_y=dict(
                            type="data",
                            symmetric=False,
                            array=(sel_df[hi_col] - sel_df[pct_col]).fillna(0.0),
                            arrayminus=(sel_df[pct_col] - sel_df[lo_col]).fillna(0.0),
                        ),
                        text=[f"{v:.1f}%" for v in sel_df[pct_col]],
                        textposition="outside",
                        name=weight_mode,
                    )
                )
                fig_dur.update_layout(
                    title=f"{selected_recency} by Diagnosis Duration ({weight_mode}, {int(confidence_level * 100)}% CI)",
                    xaxis_title="Time Since Diagnosis",
                    yaxis_title=f"% {selected_recency}",
                    yaxis_range=[0, y_max],
                )
                st.plotly_chart(fig_dur, width="stretch")
                st.caption(f"Live API Call: `{dur_url}`")

                heat_pivot = (
                    strat_df.pivot(index="group", columns="edu_recency", values=pct_col)
                    .reindex(
                        index=[d for d in DURATION_OPTIONS if d in set(strat_df["group"].tolist())],
                        columns=EDU_ORDER,
                    )
                )
                fig_heat = px.imshow(
                    heat_pivot,
                    text_auto=".1f",
                    aspect="auto",
                    color_continuous_scale="Blues",
                    title=f"Full DSMES Recency Distribution by Duration ({'Weighted %' if use_weighted else 'Unweighted %'})",
                    labels=dict(x="Time Since Last DSMES", y="Diagnosis Duration", color="%"),
                )
                st.plotly_chart(fig_heat, width="stretch")

                st.dataframe(sel_df, width="stretch", hide_index=True)

            if stratify_by != "none":
                layer_data, layer_url = safe_call(
                    "/analysis/association",
                    {
                        **base_filter_params,
                        "stratify_by": stratify_by,
                        "confidence_level": confidence_level,
                    },
                )
                if layer_data:
                    ldf = pd.DataFrame(layer_data.get("stratified_distribution", []))
                    if not ldf.empty:
                        l_sel = ldf[ldf["edu_recency"] == selected_recency].copy()
                        expected_n = len(INSURED_OPTIONS if stratify_by == "insured" else EDUCATION_OPTIONS)
                        if l_sel["group"].nunique() < expected_n:
                            st.info("Strata with fewer than 10 respondents are omitted from the layered plot.")
                        fig_layer = go.Figure()
                        fig_layer.add_trace(
                            go.Bar(
                                y=l_sel["group"],
                                x=l_sel[pct_col],
                                orientation="h",
                                marker_color="#d95f02" if stratify_by == "education" else "#2b5c8f",
                                error_x=dict(
                                    type="data",
                                    symmetric=False,
                                    array=(l_sel[hi_col] - l_sel[pct_col]).fillna(0.0),
                                    arrayminus=(l_sel[pct_col] - l_sel[lo_col]).fillna(0.0),
                                ),
                                text=[f"{v:.1f}%" for v in l_sel[pct_col]],
                                textposition="outside",
                            )
                        )
                        fig_layer.update_layout(
                            title=f"{selected_recency} Layered by {stratify_by.capitalize()} ({weight_mode}, {int(confidence_level * 100)}% CI)",
                            xaxis_title=f"% {selected_recency}",
                            xaxis_range=[0, 100],
                            yaxis_title="",
                        )
                        st.plotly_chart(fig_layer, width="stretch")
                        st.caption(f"Live API Call: `{layer_url}`")

# ---------------------------------------------------------------------------
# TAB 3: Logistic Regression
# ---------------------------------------------------------------------------
with tab3:
    st.subheader("Multivariable Logistic Regression (Adjusted Odds Ratios)")
    r1, r2, r3 = st.columns(3)
    outcome_target = r1.selectbox(
        "Outcome Definition:",
        options=["never_attended", "recent_1yr"],
        format_func=lambda x: {
            "never_attended": "Never Attended DSMES",
            "recent_1yr": "DSMES Within Past Year",
        }[x],
    )
    use_weights = r2.checkbox("Apply CDC Survey Weights (_LLCPWT)", value=True)
    show_overlay = r3.checkbox("Overlay opposite weighting scheme", value=False)

    reg_data, reg_url = safe_call(
        "/analysis/regression",
        {
            "outcome_target": outcome_target,
            "use_weights": use_weights,
            "confidence_level": confidence_level,
        },
    )

    overlay_data = None
    overlay_url = None
    if show_overlay:
        overlay_data, overlay_url = safe_call(
            "/analysis/regression",
            {
                "outcome_target": outcome_target,
                "use_weights": not use_weights,
                "confidence_level": confidence_level,
            },
        )

    if reg_data:
        reg_n = reg_data.get("n_observations")
        or_df = pd.DataFrame(reg_data.get("coefficients", []))
        if not or_df.empty:
            fig_or = go.Figure()
            primary_label = "Weighted (model-based CI)" if use_weights else "Unweighted"
            fig_or.add_trace(
                go.Scatter(
                    x=or_df["odds_ratio"],
                    y=or_df["predictor"],
                    mode="markers",
                    name=primary_label,
                    marker=dict(size=10, color="#d95f02" if use_weights else "#2b5c8f"),
                    error_x=dict(
                        type="data",
                        symmetric=False,
                        array=(or_df["ci_high"] - or_df["odds_ratio"]).fillna(0.0),
                        arrayminus=(or_df["odds_ratio"] - or_df["ci_low"]).fillna(0.0),
                    ),
                )
            )

            if overlay_data:
                ov_df = pd.DataFrame(overlay_data.get("coefficients", []))
                if not ov_df.empty:
                    ov_label = "Unweighted" if use_weights else "Weighted (model-based CI)"
                    fig_or.add_trace(
                        go.Scatter(
                            x=ov_df["odds_ratio"],
                            y=ov_df["predictor"],
                            mode="markers",
                            name=ov_label,
                            marker=dict(
                                size=9,
                                symbol="diamond",
                                color="#2b5c8f" if use_weights else "#d95f02",
                            ),
                            error_x=dict(
                                type="data",
                                symmetric=False,
                                array=(ov_df["ci_high"] - ov_df["odds_ratio"]).fillna(0.0),
                                arrayminus=(ov_df["odds_ratio"] - ov_df["ci_low"]).fillna(0.0),
                            ),
                        )
                    )

            fig_or.add_vline(x=1.0, line_dash="dash", line_color="red", annotation_text="Null (OR = 1.0)")
            fig_or.update_layout(
                title=f"Forest Plot: {outcome_target} ({int(confidence_level * 100)}% CI, refs: 0-4 years, Insured, College Grad)",
                xaxis_title="Adjusted Odds Ratio (log scale)",
                xaxis_type="log",
                yaxis_title="",
                yaxis=dict(autorange="reversed"),
                height=500,
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            )
            st.plotly_chart(fig_or, width="stretch")
            call_note = f"Live API Call: `{reg_url}`"
            if overlay_url:
                call_note += f" | Overlay: `{overlay_url}`"
            n_label = f"{int(reg_n):,}" if reg_n is not None else "—"
            st.caption(f"{call_note} | Analytic N = **{n_label}**")
            st.dataframe(or_df, width="stretch", hide_index=True)

# ---------------------------------------------------------------------------
# TAB 4: Sensitivity Analysis
# ---------------------------------------------------------------------------
with tab4:
    st.subheader("Sensitivity Analysis: Age-80 Top-Coding Cutoff")
    max_age_cutoff = st.slider(
        "Maximum Respondent Age Highlighted (max_age_cutoff):",
        min_value=50,
        max_value=80,
        value=79,
        step=1,
    )

    sens_data, sens_url = safe_call("/analysis/sensitivity", {"max_age_cutoff": max_age_cutoff})
    if sens_data:
        sens_df = pd.DataFrame(sens_data.get("sensitivity_curve", []))
        if not sens_df.empty:
            sel_matches = sens_df[sens_df["is_selected_cutoff"]]
            if not sel_matches.empty:
                sel_row = sel_matches.iloc[0]
                fmt_p = lambda v: f"{v:.1f}%" if pd.notna(v) else "—"
                fmt_g = lambda v: f"{v:.1f} pts" if pd.notna(v) else "—"
                s1, s2, s3, s4 = st.columns(4)
                s1.metric(f"Sample N (Age ≤ {max_age_cutoff})", f"{int(sel_row['sample_n']):,}")
                s2.metric("Never Attended: 0-4 yr", fmt_p(sel_row["never_0_4_pct"]))
                s3.metric("Never Attended: 20+ yr", fmt_p(sel_row["never_20_plus_pct"]))
                s4.metric("Gap (0-4 minus 20+)", fmt_g(sel_row["never_gap_pts"]))

            p_left, p_right = st.columns(2)
            with p_left:
                fig_s1 = go.Figure()
                fig_s1.add_trace(
                    go.Scatter(
                        x=sens_df["max_age_cutoff"],
                        y=sens_df["never_0_4_pct"],
                        mode="lines+markers",
                        name="0-4 years",
                        line=dict(color="#2b5c8f"),
                    )
                )
                fig_s1.add_trace(
                    go.Scatter(
                        x=sens_df["max_age_cutoff"],
                        y=sens_df["never_20_plus_pct"],
                        mode="lines+markers",
                        name="20+ years",
                        line=dict(color="#d95f02"),
                    )
                )
                fig_s1.add_vline(x=max_age_cutoff, line_dash="dash", line_color="gray")
                fig_s1.update_layout(
                    title="Never Attended (%) by Max Age Cap",
                    xaxis_title="Maximum Respondent Age",
                    yaxis_title="% (unweighted)",
                    yaxis_range=[0, 80],
                )
                st.plotly_chart(fig_s1, width="stretch")

            with p_right:
                fig_s2 = go.Figure()
                fig_s2.add_trace(
                    go.Scatter(
                        x=sens_df["max_age_cutoff"],
                        y=sens_df["old_0_4_pct"],
                        mode="lines+markers",
                        name="0-4 years",
                        line=dict(color="#2b5c8f"),
                    )
                )
                fig_s2.add_trace(
                    go.Scatter(
                        x=sens_df["max_age_cutoff"],
                        y=sens_df["old_20_plus_pct"],
                        mode="lines+markers",
                        name="20+ years",
                        line=dict(color="#d95f02"),
                    )
                )
                fig_s2.add_vline(x=max_age_cutoff, line_dash="dash", line_color="gray")
                fig_s2.update_layout(
                    title="Last DSMES 10+ Years Ago (%) by Max Age Cap",
                    xaxis_title="Maximum Respondent Age",
                    yaxis_title="% (unweighted)",
                    yaxis_range=[0, 40],
                )
                st.plotly_chart(fig_s2, width="stretch")

            st.caption(f"Live API Call: `{sens_url}`")
            st.dataframe(sens_df, width="stretch", hide_index=True)

# ---------------------------------------------------------------------------
# TAB 5: API Docs, Validation and Scalability
# ---------------------------------------------------------------------------
with tab5:
    st.subheader("REST API Endpoint Specification (api.py v2.2.0)")
    st.markdown(
        """
| Method & Route | Parameters | Description |
| :--- | :--- | :--- |
| `GET /health` | None | Health check and record count |
| `GET /schema` | None | Schema, missing-value counts, and cleaning rules |
| `GET /summary` | None | Unweighted and weighted descriptive summaries |
| `GET /data` | `duration_cat[]`, `insured[]`, `education[]`, `limit`, `offset` | Paginated filtered JSON records |
| `GET /analysis/association` | Filters, `stratify_by`, `confidence_level` | Chi-square, Cramér's V, Kish & design-based CIs, design effects |
| `GET /analysis/regression` | `outcome_target`, `use_weights`, `confidence_level` | Multivariable logistic regression ORs (`never_attended`, `recent_1yr`) |
| `GET /analysis/sensitivity` | `max_age_cutoff` | Age-80 top-coding sensitivity curve (50–80) |
        """
    )

    st.subheader("Live Raw JSON Explorer")
    explorer_options = {
        "/health": {},
        "/schema": {},
        "/summary": {},
        "/data?limit=5": {"limit": 5},
        "/analysis/association?stratify_by=duration_cat&confidence_level=0.95": {
            "stratify_by": "duration_cat",
            "confidence_level": 0.95,
        },
        "/analysis/regression?outcome_target=never_attended&use_weights=true": {
            "outcome_target": "never_attended",
            "use_weights": True,
            "confidence_level": 0.95,
        },
        "/analysis/sensitivity?max_age_cutoff=79": {"max_age_cutoff": 79},
    }
    chosen_label = st.selectbox("Select Endpoint:", options=list(explorer_options.keys()))
    chosen_route = chosen_label.split("?")[0]
    raw_json, raw_url = safe_call(chosen_route, explorer_options[chosen_label])
    st.caption(f"Live API Call: `{raw_url}`")
    if raw_json is not None:
        st.json(raw_json)

    st.subheader("Hypotheses, Validation, and Scalability")
    st.markdown(
        """
- **Hypotheses:** H1 (new patients best covered) was **reversed** (67.5% never attended at 0–4 yr vs. 44.6% at 20+ yr); H2 (10+ yr staleness rises with duration) supported; H3 supported for education, imprecise for insurance; H4 (not an age-80 artefact) supported.
- **Validation:** Unweighted vs. weighted comparison, design-based vs. Kish CIs, Rao-Scott chi-square check, independent NumPy/scikit-learn regression check, PSU cluster-robust SE check, age/state adjustment, and type-2-only restriction.
- **Scalability (N → 10N):** 15-minute response caching is **implemented** via `@st.cache_data(ttl=900)`. Further upgrades: Parquet + DuckDB, pre-aggregated stratum cells, and async regression workers in a decoupled API container.
        """
    )
