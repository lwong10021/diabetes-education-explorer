"""
Diabetes Education Explorer - End-to-End Informatics Dashboard
Supports multi-select filtering and layered subgroup comparisons.
"""

import os
import threading
import time
import traceback
import requests
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st
import uvicorn

st.set_page_config(page_title="Diabetes Education Explorer", layout="wide")

API_BASE_URL = os.getenv("API_BASE_URL", "http://127.0.0.1:8000")
_api_startup_error = None


def _start_api_server():
    global _api_startup_error
    try:
        import api
        uvicorn.run(api.app, host="127.0.0.1", port=8000, log_level="error")
    except Exception:
        _api_startup_error = traceback.format_exc()


@st.cache_resource
def ensure_api_running():
    """Starts FastAPI in a background thread if not running locally."""
    try:
        r = requests.get(f"{API_BASE_URL}/health", timeout=1)
        if r.status_code == 200:
            return True, None
    except requests.RequestException:
        pass

    thread = threading.Thread(target=_start_api_server, daemon=True)
    thread.start()
    for _ in range(40):
        if _api_startup_error:
            return False, _api_startup_error
        try:
            r = requests.get(f"{API_BASE_URL}/health", timeout=1)
            if r.status_code == 200:
                return True, None
        except requests.RequestException:
            time.sleep(0.25)
    err = _api_startup_error or "Timed out waiting for FastAPI on 8000."
    return False, err


api_ready, startup_err = ensure_api_running()
if not api_ready:
    st.error("Could not connect to FastAPI backend.")
    if startup_err:
        st.code(startup_err)
    st.stop()


def call_api(endpoint: str, params: dict = None):
    url = f"{API_BASE_URL}{endpoint}"
    resp = requests.get(url, params=params, timeout=15)
    if resp.status_code != 200:
        detail = resp.json().get("detail", resp.text)
        st.error(f"API Error ({resp.status_code}): {detail}")
        st.stop()
    return resp.json(), resp.url


st.title("Beyond the Diagnosis: Diabetes Education (DSMES) Pipeline")
st.caption("CDC BRFSS 2023 Pipeline | Powered by live HTTP calls to api.py")

st.sidebar.header("Filter Population (Multi-Select)")

DURATION_OPTIONS = ["0-4 years", "5-9 years", "10-19 years", "20+ years"]
INSURED_OPTIONS = ["Insured", "Uninsured"]
EDUCATION_OPTIONS = [
    "Less than High School",
    "High School Grad",
    "Some College",
    "College Grad",
]

duration_sel = st.sidebar.multiselect(
    "Diagnosis Duration", options=DURATION_OPTIONS, default=DURATION_OPTIONS
)
insurance_sel = st.sidebar.multiselect(
    "Health Insurance Status", options=INSURED_OPTIONS, default=INSURED_OPTIONS
)
education_sel = st.sidebar.multiselect(
    "Educational Attainment", options=EDUCATION_OPTIONS, default=EDUCATION_OPTIONS
)

if not duration_sel or not insurance_sel or not education_sel:
    st.warning("Please select at least one option in each sidebar filter.")
    st.stop()

conf_level = st.sidebar.slider(
    "Confidence Level", min_value=0.80, max_value=0.99, value=0.95, step=0.01
)

base_filter_params = {
    "duration_cat": duration_sel,
    "insured": insurance_sel,
    "education": education_sel,
}

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "1. Pipeline & Data",
    "2. Association & Layered Comparison",
    "3. Logistic Regression",
    "4. Sensitivity Analysis",
    "5. API Docs & Scalability",
])

with tab1:
    st.subheader("End-to-End Pipeline Architecture")
    st.markdown(
        "**Acquisition** (`LLCP2023.XPT`, 1.21 GB CDC BRFSS) -> "
        "**Standardization** (`FinalInformatics01.py` -> `app_data.csv`) -> "
        "**REST API** (`api.py`, FastAPI) -> "
        "**Dashboard** (`app.py`, Streamlit)"
    )

    schema_data, _ = call_api("/schema")
    col1, col2 = st.columns(2)
    col1.metric("Final Analytic Sample (N)", f"{schema_data['total_rows']:,}")
    col2.metric("Negative Durations Dropped", "237 (Age-80 Top-Coding)")

    cleaning_msg = schema_data["cleaning_summary"]["negative_duration_handling"]
    st.info(
        f"**Cleaning Justification:** {cleaning_msg} "
        "Using abs() would misclassify older adults diagnosed after age 80."
    )

    st.subheader("Live Standardized Data Preview (via GET /data)")
    sample_data, data_url = call_api("/data", {**base_filter_params, "limit": 10})
    st.caption(
        f"Live API Call: `{data_url}` | "
        f"Matching Rows: **{sample_data['total_matching_rows']:,}**"
    )
    st.dataframe(pd.DataFrame(sample_data["records"]), use_container_width=True)

with tab2:
    st.subheader("Analysis 1: Chi-Square Association, Weights & Layered Subgroups")

    c_left, c_right = st.columns(2)
    strat_labels = {
        "none": "None (Combined Group: Unweighted vs. Weighted)",
        "duration_cat": "Diagnosis Duration (Layer selected durations)",
        "insured": "Health Insurance Status (Layer Insured vs. Uninsured)",
        "education": "Educational Attainment (Layer selected education)",
    }
    stratify_sel = c_left.selectbox(
        "Layer / Compare Subgroups Side-by-Side By:",
        options=["none", "duration_cat", "insured", "education"],
        format_func=lambda x: strat_labels[x],
    )
    metric_mode = c_right.radio(
        "Estimate Type (when layering subgroups):",
        options=["weighted_pct", "unweighted_pct"],
        format_func=lambda x: (
            "CDC Survey-Weighted (_LLCPWT) %"
            if x == "weighted_pct"
            else "Unweighted Sample %"
        ),
        horizontal=True,
    )

    assoc_data, assoc_url = call_api(
        "/analysis/association",
        {
            **base_filter_params,
            "stratify_by": stratify_sel,
            "confidence_level": conf_level,
        },
    )
    st.caption(f"Live API Call: `{assoc_url}`")

    chi = assoc_data["chi_square_test"]
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Selected Subgroup N", f"{assoc_data['subgroup_n']:,}")
    m2.metric("Chi-Square", f"{chi['chi2_statistic']:,}")
    p_str = "< 0.0001" if chi["p_value"] < 0.0001 else f"{chi['p_value']:.4f}"
    m3.metric("p-value", p_str)
    m4.metric("Cramer's V", f"{chi['cramers_v']:.4f}")

    if stratify_sel == "none":
        dist_df = pd.DataFrame(assoc_data["distribution"])
        fig = go.Figure()
        fig.add_trace(
            go.Bar(
                name="Unweighted Sample (%)",
                x=dist_df["edu_recency"],
                y=dist_df["unweighted_pct"],
                error_y=dict(
                    type="data",
                    array=dist_df["unweighted_ci_high"] - dist_df["unweighted_pct"],
                ),
                marker_color="#A0A0A0",
            )
        )
        fig.add_trace(
            go.Bar(
                name="CDC Survey-Weighted (_LLCPWT) (%)",
                x=dist_df["edu_recency"],
                y=dist_df["weighted_pct"],
                error_y=dict(
                    type="data",
                    array=dist_df["weighted_ci_high"] - dist_df["weighted_pct"],
                ),
                marker_color="#00A08A",
            )
        )
        ci_pct = int(conf_level * 100)
        fig.update_layout(
            barmode="group",
            title=f"Unweighted vs. Weighted DSMES Recency ({ci_pct}% CI)",
            yaxis_title="Percentage (%)",
            xaxis_title="DSMES Recency",
        )
        st.plotly_chart(fig, use_container_width=True)
        st.dataframe(dist_df, use_container_width=True)
    else:
        strat_df = pd.DataFrame(assoc_data["stratified_distribution"])
        if strat_df.empty:
            st.warning("Not enough respondents to display layered breakdown.")
        else:
            mode_title = (
                "Survey-Weighted"
                if metric_mode == "weighted_pct"
                else "Unweighted"
            )
            fig_layer = px.bar(
                strat_df,
                x="edu_recency",
                y=metric_mode,
                color="group",
                barmode="group",
                text=strat_df[metric_mode].apply(lambda v: f"{v:.1f}%"),
                labels={
                    "edu_recency": "DSMES Recency",
                    metric_mode: "Percentage (%)",
                    "group": "Layered Subgroup",
                },
                title=f"Layered Subgroup Comparison ({mode_title})",
            )
            fig_layer.update_traces(textposition="outside")
            st.plotly_chart(fig_layer, use_container_width=True)
            st.dataframe(strat_df, use_container_width=True)

with tab3:
    st.subheader("Analysis 2: Multivariable Logistic Regression (Odds Ratios)")
    c1, c2 = st.columns(2)
    outcome_target = c1.selectbox(
        "Binary Outcome Target",
        ["never_attended", "recent_1yr"],
        format_func=lambda x: (
            "Never Attended DSMES"
            if x == "never_attended"
            else "Attended Within Past Year"
        ),
    )
    use_weights = c2.checkbox("Apply CDC Survey Weights (_LLCPWT)", value=True)

    reg_data, reg_url = call_api(
        "/analysis/regression",
        {
            "outcome_target": outcome_target,
            "use_weights": use_weights,
            "confidence_level": conf_level,
        },
    )
    st.caption(
        f"Live API Call: `{reg_url}` | "
        f"Observations: **{reg_data['n_observations']:,}**"
    )

    coef_df = pd.DataFrame(reg_data["coefficients"])
    fig_reg = go.Figure()
    fig_reg.add_trace(
        go.Scatter(
            x=coef_df["odds_ratio"],
            y=coef_df["predictor"],
            mode="markers",
            marker=dict(size=10, color="#00A08A"),
            error_x=dict(
                type="data",
                symmetric=False,
                array=coef_df["ci_high"] - coef_df["odds_ratio"],
                arrayminus=coef_df["odds_ratio"] - coef_df["ci_low"],
            ),
        )
    )
    fig_reg.add_vline(x=1.0, line_dash="dash", line_color="red")
    ci_pct = int(conf_level * 100)
    fig_reg.update_layout(
        title=f"Adjusted Odds Ratios ({ci_pct}% CI) | Ref: 0-4 yrs, Insured",
        xaxis_title="Adjusted Odds Ratio (OR > 1 = Higher Odds)",
        yaxis_title="Predictor",
    )
    st.plotly_chart(fig_reg, use_container_width=True)
    st.dataframe(coef_df, use_container_width=True)

with tab4:
    st.subheader("Analysis 3: Sensitivity Analysis on Age-80 Top-Coding")
    max_age = st.slider(
        "Maximum Age Cutoff (_AGE80 <= cutoff)",
        min_value=50,
        max_value=80,
        value=79,
    )
    sens_data, sens_url = call_api(
        "/analysis/sensitivity", {"max_age_cutoff": max_age}
    )
    st.caption(f"Live API Call: `{sens_url}`")

    sens_df = pd.DataFrame(sens_data["sensitivity_curve"])
    fig_sens = px.line(
        sens_df,
        x="max_age_cutoff",
        y=[
            "never_attended_pct",
            "ten_plus_years_ago_pct",
            "within_past_year_pct",
        ],
        markers=True,
        labels={
            "value": "Percentage (%)",
            "max_age_cutoff": "Max Age Cutoff (_AGE80)",
            "variable": "DSMES Metric",
        },
        title="Stability of DSMES Estimates Across Age Cutoffs",
    )
    st.plotly_chart(fig_sens, use_container_width=True)
    st.dataframe(sens_df, use_container_width=True)

with tab5:
    st.subheader("Explicit REST API Documentation")
    st.markdown(
        """
| Method & Route | Parameters | Description |
| :--- | :--- | :--- |
| `GET /health` | None | Health check & record count |
| `GET /schema` | None | Dataset schema & cleaning rules |
| `GET /data` | `duration_cat[]`, `insured[]`, `education[]`, `limit`, `offset` | Paginated filtered JSON records |
| `GET /analysis/association` | `duration_cat[]`, `insured[]`, `education[]`, `stratify_by`, `confidence_level` | Chi-square, weights & subgroup overlay |
| `GET /analysis/regression` | `outcome_target`, `use_weights`, `confidence_level` | Multivariable logistic regression ORs |
| `GET /analysis/sensitivity` | `max_age_cutoff` | Sensitivity curve for age-80 top-coding |
        """
    )

    with st.expander("Inspect Raw JSON Response (from Analysis 1)"):
        st.json(assoc_data)

    st.subheader("Validation & Scalability (2N and 10N)")
    st.markdown(
        """
* **Validation & Robustness:** Comparing unweighted vs. CDC survey-weighted
  (`_LLCPWT`) estimates confirms the clinical pattern holds after accounting
  for complex survey sampling. Sensitivity analysis confirms stability when
  excluding top-coded age-80+ respondents.
* **Scalability Bottlenecks (2N -> 10N):**
  * *At 2N (~42k rows):* In-memory CSV loading and `statsmodels` GLM remain
    fast (<1s), though raw `.XPT` parsing doubles in memory.
  * *At 10N (~211k rows / multi-year BRFSS):* Repeated CSV reads, full-table
    scans on `/data`, and synchronous logistic regression per HTTP request
    will increase latency and exhaust single-process Streamlit Cloud RAM.
* **Concrete Architectural Upgrades:**
  1. **Storage & Querying:** Migrate from CSV to **Parquet + DuckDB** (or
     indexed PostgreSQL) for columnar pushdown filtering.
  2. **API Performance:** Add **Redis caching** for repeated queries and
     **async background workers** for heavy regression jobs, decoupling
     FastAPI onto a dedicated container.
        """
    )
