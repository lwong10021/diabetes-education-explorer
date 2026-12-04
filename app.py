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

API_BASE_URL = os.environ.get("API_BASE_URL", "http://127.0.0.1:8000")


@st.cache_resource
def ensure_api_server() -> None:
    """Start the FastAPI backend automatically if not already listening."""
    try:
        r = requests.get(f"{API_BASE_URL}/health", timeout=1.5)
        if r.ok:
            return
    except requests.RequestException:
        pass

    subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "api:app", "--host", "127.0.0.1", "--port", "8000"],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    for _ in range(30):
        try:
            r = requests.get(f"{API_BASE_URL}/health", timeout=1.0)
            if r.ok:
                return
        except requests.RequestException:
            time.sleep(0.5)


ensure_api_server()


def call_api(endpoint: str, params: Optional[Dict[str, Any]] = None) -> Tuple[Dict[str, Any], str]:
    """Query the REST API and return (parsed JSON, full request URL)."""
    url = f"{API_BASE_URL}{endpoint}"
    try:
        resp = requests.get(url, params=params, timeout=30)
    except requests.RequestException as exc:
        st.error(f"Could not connect to FastAPI server at `{url}`: {exc}")
        st.stop()

    if not resp.ok:
        try:
            detail = resp.json().get("detail", resp.text)
        except Exception:
            detail = resp.text
        st.error(f"API Error ({resp.status_code}) at `{url}`: {detail}")
        st.stop()

    return resp.json(), resp.url


def first_available(data: Dict[str, Any], keys: List[str], default: Any = None) -> Any:
    """Return the first matching key value from an API dictionary."""
    for key in keys:
        if key in data and data[key] is not None:
            return data[key]
    return default


# ---------------------------------------------------------------------------
# Sidebar Filters (passed as HTTP query parameters to api.py)
# ---------------------------------------------------------------------------
st.sidebar.header("Filter Population (Multi-Select)")

DURATION_OPTIONS = ["0-4 years", "5-9 years", "10-19 years", "20+ years"]
INSURED_OPTIONS = ["Insured", "Uninsured"]
EDUCATION_OPTIONS = ["Less than High School", "High School Grad", "Some College", "College Grad"]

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

if not selected_durations or not selected_insured or not selected_education:
    st.warning("Select at least one option in every sidebar filter to query the API.")
    st.stop()

base_filter_params = {
    "duration_cat": selected_durations,
    "insured": selected_insured,
    "education": selected_education,
}

# ---------------------------------------------------------------------------
# Header & 5-Tab Navigation
# ---------------------------------------------------------------------------
st.title("Beyond the Diagnosis: Diabetes Education (DSMES) Pipeline")
st.caption("CDC BRFSS 2023 Pipeline | Powered by live HTTP calls to api.py")

tab1, tab2, tab3, tab4, tab5 = st.tabs(
    [
        "1. Pipeline & Data",
        "2. Association & Layered Comparison",
        "3. Logistic Regression",
        "4. Sensitivity Analysis",
        "5. API Docs & Scalability",
    ]
)

# ---------------------------------------------------------------------------
# TAB 1: Pipeline & Data
# ---------------------------------------------------------------------------
with tab1:
    st.subheader("End-to-End Pipeline Architecture")
    st.markdown(
        "**Acquisition** (`LLCP2023.XPT`, 1.21 GB CDC BRFSS) → "
        "**Standardization** (`FinalInformatics01.py` → `app_data.csv`) → "
        "**REST API** (`api.py`, FastAPI) → "
        "**Dashboard** (`app.py`, Streamlit)"
    )

    health_data, _ = call_api("/health")
    schema_data, _ = call_api("/schema")
    total_n = first_available(
        {**health_data, **schema_data},
        ["total_records", "record_count", "n_records", "total_rows", "n", "count"],
        default=21135,
    )

    col1, col2 = st.columns(2)
    col1.metric("Final Analytic Sample (N)", f"{int(total_n):,}")
    col2.metric("Negative Durations Dropped", "237 (Age-80 Top-Coding)")

    st.info(
        "**Cleaning Justification:** Dropped 237 negative durations caused by `_AGE80` top-coding at age 80. "
        "Using `abs()` would misclassify older adults diagnosed after age 80."
    )

    st.subheader("Live Standardized Data Preview (via GET /data)")
    data_payload, data_url = call_api("/data", {**base_filter_params, "limit": 10})
    records_list = first_available(data_payload, ["records", "data", "items", "rows"], default=[])
    matching_n = first_available(
        data_payload,
        ["total_matching", "total", "filtered_n", "count"],
        default=len(records_list),
    )
    st.caption(f"Live API Call: `{data_url}` | Matching Rows: **{int(matching_n):,}**")
    st.dataframe(pd.DataFrame(records_list), use_container_width=True)

# ---------------------------------------------------------------------------
# TAB 2: Association & Layered Comparison
# ---------------------------------------------------------------------------
with tab2:
    st.subheader("DSMES Attendance by Diagnosis Duration & Subgroup Layering")
    stratify_by = st.selectbox(
        "Stratify / Layer Analysis By:",
        options=["None", "insured", "education"],
        format_func=lambda x: {
            "None": "Overall (No Subgroup Stratification)",
            "insured": "Health Insurance Status",
            "education": "Educational Attainment",
        }[x],
    )

    assoc_params = {
        **base_filter_params,
        "confidence_level": confidence_level,
    }
    if stratify_by != "None":
        assoc_params["stratify_by"] = stratify_by

    assoc_data, assoc_url = call_api("/analysis/association", assoc_params)
    st.caption(f"Live API Call: `{assoc_url}`")

    chi_block = assoc_data.get("chi_square", assoc_data)
    filtered_n = first_available(assoc_data, ["filtered_n", "n", "sample_size", "total_n"], default=matching_n)
    chi2_val = float(first_available(chi_block, ["chi2", "statistic", "chi_square"], default=0.0))
    dof_val = int(first_available(chi_block, ["dof", "df", "degrees_of_freedom"], default=0))
    p_val = float(first_available(chi_block, ["p_value", "pvalue", "p"], default=1.0))

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Filtered Sample (N)", f"{int(filtered_n):,}")
    m2.metric("Chi-Square Statistic", f"{chi2_val:.2f}")
    m3.metric("Degrees of Freedom", f"{dof_val}")
    m4.metric("p-value", "< 0.0001" if p_val < 0.0001 else f"{p_val:.4f}")

    summary_rows = first_available(
        assoc_data,
        ["overall_by_duration", "summary", "by_duration", "duration_summary", "results"],
        default=[],
    )
    summary_df = pd.DataFrame(summary_rows)
    if not summary_df.empty and "duration_cat" in summary_df.columns:
        unweighted_col = next((c for c in ["unweighted_pct", "pct", "attendance_pct", "rate"] if c in summary_df.columns), None)
        weighted_col = next((c for c in ["weighted_pct", "survey_weighted_pct"] if c in summary_df.columns), None)
        if unweighted_col:
            fig_comp = go.Figure()
            bar_kwargs: Dict[str, Any] = dict(
                name="Unweighted %",
                x=summary_df["duration_cat"],
                y=summary_df[unweighted_col],
                marker_color="#2b5c8f",
            )
            if "ci_low" in summary_df.columns and "ci_high" in summary_df.columns:
                bar_kwargs["error_y"] = dict(
                    type="data",
                    symmetric=False,
                    array=summary_df["ci_high"] - summary_df[unweighted_col],
                    arrayminus=summary_df[unweighted_col] - summary_df["ci_low"],
                )
            fig_comp.add_trace(go.Bar(**bar_kwargs))
            if weighted_col:
                fig_comp.add_trace(
                    go.Bar(
                        name="CDC Survey-Weighted % (_LLCPWT)",
                        x=summary_df["duration_cat"],
                        y=summary_df[weighted_col],
                        marker_color="#d95f02",
                    )
                )
            fig_comp.update_layout(
                barmode="group",
                title=f"DSMES Attendance Rate by Diagnosis Duration ({int(confidence_level * 100)}% CI)",
                xaxis_title="Diagnosis Duration",
                yaxis_title="DSMES Attendance (%)",
                yaxis_range=[0, 100],
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            )
            st.plotly_chart(fig_comp, use_container_width=True)

    strat_rows = first_available(assoc_data, ["stratified", "stratified_results", "subgroups"], default=[])
    if strat_rows:
        strat_df = pd.DataFrame(strat_rows)
        y_col = next((c for c in ["unweighted_pct", "pct", "attendance_pct"] if c in strat_df.columns), None)
        color_col = next((c for c in ["stratum", stratify_by, "group"] if c in strat_df.columns), None)
        if y_col and color_col and "duration_cat" in strat_df.columns:
            fig_strat = px.bar(
                strat_df,
                x="duration_cat",
                y=y_col,
                color=color_col,
                barmode="group",
                labels={
                    "duration_cat": "Diagnosis Duration",
                    y_col: "DSMES Attendance (%)",
                    color_col: "Subgroup",
                },
                title=f"Stratified DSMES Attendance by {stratify_by.capitalize()}",
            )
            fig_strat.update_yaxes(range=[0, 100])
            st.plotly_chart(fig_strat, use_container_width=True)

    if not summary_df.empty:
        st.dataframe(summary_df, use_container_width=True)
    else:
        st.json(assoc_data)

# ---------------------------------------------------------------------------
# TAB 3: Logistic Regression
# ---------------------------------------------------------------------------
with tab3:
    st.subheader("Multivariable Logistic Regression (Adjusted Odds Ratios)")
    c_left, c_right = st.columns(2)
    outcome_target = c_left.selectbox(
        "Outcome Definition:",
        options=["any_dsmes", "recent_dsmes"],
        format_func=lambda x: {
            "any_dsmes": "Ever Attended DSMES (vs. Never Attended)",
            "recent_dsmes": "Recent DSMES Within Past 3 Years",
        }[x],
    )
    use_weights = c_right.checkbox("Apply CDC Survey Weights (_LLCPWT)", value=False)

    reg_data, reg_url = call_api(
        "/analysis/regression",
        {
            "outcome_target": outcome_target,
            "use_weights": use_weights,
            "confidence_level": confidence_level,
        },
    )
    reg_n = first_available(reg_data, ["n_obs", "n", "sample_size", "filtered_n"], default=total_n)
    st.caption(f"Live API Call: `{reg_url}` | Analytic N = **{int(reg_n):,}**")

    or_rows = first_available(reg_data, ["odds_ratios", "results", "coefficients", "terms"], default=[])
    or_df = pd.DataFrame(or_rows)
    if not or_df.empty and "odds_ratio" in or_df.columns:
        term_col = next((c for c in ["term", "predictor", "variable", "feature"] if c in or_df.columns), or_df.columns[0])
        scatter_kwargs: Dict[str, Any] = dict(
            x=or_df["odds_ratio"],
            y=or_df[term_col],
            mode="markers",
            marker=dict(size=10, color="#1b7837"),
            name="Adjusted OR",
        )
        if "ci_low" in or_df.columns and "ci_high" in or_df.columns:
            scatter_kwargs["error_x"] = dict(
                type="data",
                symmetric=False,
                array=or_df["ci_high"] - or_df["odds_ratio"],
                arrayminus=or_df["odds_ratio"] - or_df["ci_low"],
            )
        fig_or = go.Figure()
        fig_or.add_trace(go.Scatter(**scatter_kwargs))
        fig_or.add_vline(x=1.0, line_dash="dash", line_color="red", annotation_text="Null (OR = 1.0)")
        fig_or.update_layout(
            title=f"Forest Plot: Adjusted Odds Ratios ({int(confidence_level * 100)}% CI)",
            xaxis_title="Adjusted Odds Ratio (log scale)",
            xaxis_type="log",
            yaxis_title="Predictor (vs. Reference Category)",
            height=480,
        )
        st.plotly_chart(fig_or, use_container_width=True)
        st.dataframe(or_df, use_container_width=True)
    else:
        st.json(reg_data)

# ---------------------------------------------------------------------------
# TAB 4: Sensitivity Analysis
# ---------------------------------------------------------------------------
with tab4:
    st.subheader("Sensitivity Analysis: Age-80 Top-Coding Cutoff")
    max_age_cutoff = st.slider(
        "Maximum Respondent Age Included in Sensitivity Sample:",
        min_value=65,
        max_value=80,
        value=79,
        step=1,
    )

    sens_data, sens_url = call_api("/analysis/sensitivity", {"max_age_cutoff": max_age_cutoff})
    st.caption(f"Live API Call: `{sens_url}`")

    s_chi = sens_data.get("chi_square", sens_data)
    s_n = first_available(sens_data, ["filtered_n", "n", "sample_size"], default=0)
    s_chi2 = float(first_available(s_chi, ["chi2", "statistic", "chi_square"], default=0.0))
    sp_val = float(first_available(s_chi, ["p_value", "pvalue", "p"], default=1.0))

    s1, s2, s3 = st.columns(3)
    s1.metric("Sensitivity Sample (N)", f"{int(s_n):,}")
    s2.metric("Chi-Square Statistic", f"{s_chi2:.2f}")
    s3.metric("p-value", "< 0.0001" if sp_val < 0.0001 else f"{sp_val:.4f}")

    curve_rows = first_available(sens_data, ["curve", "by_duration", "results", "summary"], default=[])
    sens_df = pd.DataFrame(curve_rows)
    if not sens_df.empty and "duration_cat" in sens_df.columns:
        sy_col = next((c for c in ["unweighted_pct", "pct", "attendance_pct"] if c in sens_df.columns), None)
        if sy_col:
            fig_sens = px.line(
                sens_df,
                x="duration_cat",
                y=sy_col,
                markers=True,
                labels={
                    "duration_cat": "Diagnosis Duration",
                    sy_col: "DSMES Attendance (%)",
                },
                title=f"DSMES Attendance Curve Restricted to Age ≤ {max_age_cutoff}",
            )
            fig_sens.update_yaxes(range=[0, 100])
            st.plotly_chart(fig_sens, use_container_width=True)
        st.dataframe(sens_df, use_container_width=True)
    else:
        st.json(sens_data)

# ---------------------------------------------------------------------------
# TAB 5: API Docs & Scalability
# ---------------------------------------------------------------------------
with tab5:
    st.subheader("REST API Endpoint Specification (api.py)")
    st.markdown(
        """
| Method & Route | Parameters | Description |
| :--- | :--- | :--- |
| `GET /health` | None | Health check & record count |
| `GET /schema` | None | Dataset schema & cleaning rules |
| `GET /data` | `duration_cat[]`, `insured[]`, `education[]`, `limit`, `offset` | Paginated filtered JSON records |
| `GET /analysis/association` | `duration_cat[]`, `insured[]`, `education[]`, `stratify_by`, `confidence_level` | Chi-square, weights & subgroup comparison |
| `GET /analysis/regression` | `outcome_target`, `use_weights`, `confidence_level` | Multivariable logistic regression ORs |
| `GET /analysis/sensitivity` | `max_age_cutoff` | Sensitivity curve for age-80 top-coding |
        """
    )

    with st.expander("Inspect Raw JSON Response (from Analysis 1)"):
        st.json(assoc_data)

    st.subheader("Validation & Scalability (2N and 10N)")
    st.markdown(
        """
* **Validation & Robustness:** Comparing unweighted vs. CDC survey-weighted (`_LLCPWT`) estimates confirms the clinical pattern holds after accounting for complex survey sampling. Sensitivity analysis confirms stability when excluding top-coded age-80+ respondents.
* **Scalability Bottlenecks (2N → 10N):**
  * *At 2N (~42k rows):* In-memory CSV loading and `statsmodels` GLM remain fast (<1s), though raw `.XPT` parsing doubles in memory.
  * *At 10N (~211k rows / multi-year BRFSS):* Repeated CSV reads, full-table scans on `/data`, and synchronous logistic regression per HTTP request will increase latency and exhaust single-process Streamlit Cloud RAM.
* **Concrete Architectural Upgrades:**
  1. **Storage & Querying:** Migrate from CSV to **Parquet + DuckDB** (or indexed PostgreSQL) for columnar pushdown filtering.
  2. **API Performance:** Add **Redis caching** for repeated queries and **async background workers** for heavy regression jobs, decoupling FastAPI onto a dedicated container.
        """
    )
