import os

import matplotlib.pyplot as plt
import pandas as pd
import requests
import seaborn as sns
import streamlit as st

st.set_page_config(page_title="Synthetic Data Studio", page_icon="🧪", layout="wide")

try:
    API_URL = st.secrets["API_URL"]
except Exception:
    API_URL = os.getenv("API_URL", "https://synthetic-data-generation-gan-ctgan.onrender.com")
API_URL = API_URL.rstrip("/")
REAL_DATA = pd.read_csv("data/processed_data.csv")

try:
    health = requests.get(f"{API_URL}/health", timeout=5).json()
    api_status = True
except Exception:
    health = {}
    api_status = False

st.markdown("""
<style>
:root {
    --ink: #10233a; --muted: #66758a; --brand: #315efb; --brand-dark: #2447c3;
    --surface: #ffffff; --canvas: #f4f7fb; --line: #e6ebf2; --success: #16866d;
}
html, body, [class*="css"] { font-family: Inter, ui-sans-serif, system-ui, -apple-system, "Segoe UI", sans-serif; }
.stApp { background: var(--canvas); }
[data-testid="stHeader"] { background: rgba(244,247,251,.82); backdrop-filter: blur(12px); }
[data-testid="stSidebar"] { background: #0d1b2a; border-right: 1px solid rgba(255,255,255,.06); }
[data-testid="stSidebar"] * { color: #dce6f2; }
[data-testid="stSidebar"] [role="radiogroup"] { gap: 3px; }
[data-testid="stSidebar"] [role="radio"] { padding: 9px 10px; margin: 2px 0; border-radius: 9px; }
[data-testid="stSidebar"] [role="radio"]:hover { background: rgba(255,255,255,.07); }
[data-testid="stSidebar"] [data-checked="true"] { background: #315efb; }
[data-testid="stSidebar"] hr { border-color: rgba(255,255,255,.09); }
.block-container { max-width: 1280px; padding-top: 1.6rem; padding-bottom: 4rem; }
main h1 { color: #10233a !important; opacity: 1 !important; font-size: 2.05rem; letter-spacing: -.035em; margin-bottom: .15rem; }
main h2, main h3 { color: #10233a !important; opacity: 1 !important; letter-spacing: -.018em; }
main h1 span, main h2 span, main h3 span { color: #10233a !important; opacity: 1 !important; }
[data-testid="stCaptionContainer"] { color: #475569 !important; font-size: 1rem; }
div[data-testid="stAppViewBlockContainer"] h1,
div[data-testid="stAppViewBlockContainer"] h2,
div[data-testid="stAppViewBlockContainer"] h3 { color: #10233a !important; }
[data-testid="stMetric"] { min-height: 118px; background: #ffffff; border: 1px solid #e4eaf2; border-radius: 14px; padding: 16px 18px; }
[data-testid="stMetricLabel"] { white-space: normal; }
[data-testid="stMetricValue"] { overflow-wrap: normal; white-space: nowrap; font-size: clamp(1.35rem, 2vw, 1.75rem) !important; }
[data-testid="stMarkdownContainer"] p,
[data-testid="stMarkdownContainer"] li,
[data-testid="stMarkdownContainer"] span { color: #334155 !important; opacity: 1 !important; }
[data-testid="stAlert"] {
    border: 1px solid #dbe5f0 !important;
    border-radius: 12px;
    background: #ffffff !important;
    color: #334155 !important;
    box-shadow: 0 4px 14px rgba(31,45,61,.035);
}
[data-testid="stAlert"] p,
[data-testid="stAlert"] span,
[data-testid="stAlert"] div { color: #334155 !important; opacity: 1 !important; }
[data-testid="stSidebar"] [data-testid="stMetricLabel"] { color: #cbd5e1 !important; }
[data-testid="stSidebar"] [data-testid="stMetricValue"] { color: #ffffff !important; }
[data-baseweb="tab"] { height: 46px; font-weight: 700; }
[data-baseweb="tab-panel"] { padding-top: 16px; }
[data-testid="stFileUploader"] section { background: white; border: 1px dashed #bcc8d6; border-radius: 12px; }
[data-testid="stExpander"] { border: 1px solid var(--line); border-radius: 12px; background: white; }
[data-testid="stAppViewContainer"] { --text-color: #10233a; }
[data-testid="stMain"] *,
[data-testid="stMainBlockContainer"] * { text-shadow: none !important; }
[data-testid="stMain"] p { color: #334155 !important; }
[data-testid="stMain"] h1,
[data-testid="stMain"] h2,
[data-testid="stMain"] h3,
[data-testid="stMain"] h4 { color: #10233a !important; opacity: 1 !important; }
[data-testid="stMain"] [data-testid="stAlert"] p,
[data-testid="stMain"] [data-testid="stAlert"] span { color: #334155 !important; }
[data-testid="stMain"] [data-testid="stAlert"] { background: #ffffff !important; }
.platform-card { min-height: 96px; background: #ffffff; border: 1px solid #dde6f1; border-left: 4px solid #315efb; border-radius: 12px; padding: 20px; color: #334155 !important; box-shadow: 0 5px 16px rgba(31,45,61,.05); margin-bottom: 14px; }
.platform-card.success { border-left-color: #16866d; }
.platform-card p { margin: 0; color: #334155 !important; font-weight: 650; line-height: 1.55; }
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div style="display:flex;align-items:center;justify-content:space-between;margin-bottom:.35rem">
  <div>
    <div style="color:#315efb;font-size:.78rem;font-weight:800;letter-spacing:.12em;text-transform:uppercase">Synthetic Data Platform</div>
  </div>
  <div style="background:#e9efff;color:#315efb;border:1px solid #d7e1ff;border-radius:999px;padding:6px 11px;font-size:.78rem;font-weight:750">● System operational</div>
</div>
""", unsafe_allow_html=True)

st.markdown("# Synthetic Data Studio")
st.caption("Generate, evaluate, protect, visualize, and manage synthetic datasets from one workspace")

with st.sidebar:
    st.markdown("### <span style='color:#ffffff'>SynData</span>", unsafe_allow_html=True)
    st.caption("Enterprise workspace")
    st.header("Navigation")
    section = st.radio("Go to", [
        "Dashboard", "Dataset Overview", "Data Upload", "Generate Data",
        "Conditional Generation", "Model Comparison", "Privacy Analysis",
        "Visualization Studio", "Data Quality", "Evaluation Report",
        "Experiment History", "API Playground",
    ])
    st.divider()
    st.subheader("System")
    st.success("API connected" if api_status else "API unavailable")
    if health:
        st.metric("Dataset rows", health.get("rows", 0))
        st.metric("Dataset columns", len(health.get("columns", [])))


def get_json(path, timeout=120):
    response = requests.get(f"{API_URL}{path}", timeout=timeout)
    response.raise_for_status()
    return response.json()


def post_json(path, payload=None, timeout=120):
    response = requests.post(f"{API_URL}{path}", json=payload or {}, timeout=timeout)
    response.raise_for_status()
    return response.json()


if section == "Dashboard":
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Source rows", f"{len(REAL_DATA):,}")
    c2.metric("Features", len(REAL_DATA.columns))
    c3.metric("Available models", 2)
    c4.metric("Duplicate rows", int(REAL_DATA.duplicated().sum()))

    st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)
    st.subheader("Platform overview")
    left, right = st.columns(2)
    with left:
        st.markdown("<div class='platform-card'><p>Generate records using CTGAN or a custom PyTorch GAN.</p></div>", unsafe_allow_html=True)
        st.markdown("<div class='platform-card'><p>Evaluate statistical fidelity, machine-learning utility, and privacy risk.</p></div>", unsafe_allow_html=True)
    with right:
        st.markdown("<div class='platform-card success'><p>Conditional constraints and privacy masking are available.</p></div>", unsafe_allow_html=True)
        st.markdown("<div class='platform-card success'><p>Experiments and HTML quality reports can be saved and reviewed.</p></div>", unsafe_allow_html=True)

    st.subheader("Dataset preview")
    st.dataframe(REAL_DATA.head(25), use_container_width=True, hide_index=True)

elif section == "Dataset Overview":
    try:
        overview = get_json("/dataset/overview", 30)
        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Rows", overview["rows"])
        c2.metric("Columns", overview["columns"])
        c3.metric("Duplicate rows", overview["duplicate_rows"])
        c4.metric("Memory", f"{overview['memory_mb']} MB")

        tab1, tab2, tab3 = st.tabs(["Preview", "Schema", "Statistics"])
        with tab1:
            st.dataframe(pd.DataFrame(overview["preview"]), use_container_width=True, hide_index=True)
        with tab2:
            schema = pd.DataFrame({"Column": overview["dtypes"].keys(), "Data type": overview["dtypes"].values()})
            st.dataframe(schema, hide_index=True, use_container_width=True)
            st.write("Missing values", overview["missing_values"])
        with tab3:
            st.dataframe(pd.DataFrame(overview["statistics"]), use_container_width=True)
    except Exception as exc:
        st.error(str(exc))

elif section == "Data Upload":
    st.subheader("Upload a CSV dataset")
    uploaded = st.file_uploader("Choose CSV", type=["csv"])
    if uploaded:
        st.caption(f"Selected: {uploaded.name} ({uploaded.size:,} bytes)")
        preview = pd.read_csv(uploaded)
        st.dataframe(preview.head(20), use_container_width=True, hide_index=True)
        if st.button("Use this dataset", type="primary"):
            uploaded.seek(0)
            response = requests.post(f"{API_URL}/dataset/upload", files={"file": (uploaded.name, uploaded, "text/csv")}, timeout=120)
            if response.ok:
                st.success(f"Uploaded {response.json()['rows']} rows")
                st.rerun()
            else:
                st.error(response.text)

elif section == "Generate Data":
    model = st.selectbox("Model", ["ctgan", "custom_gan"])
    count = st.slider("Rows to generate", 10, 5000, 500)
    target = st.text_input("Optional target column")
    if st.button("Generate", type="primary"):
        with st.spinner("Generating and evaluating..."):
            result = post_json("/generate", {"n": count, "model": model})
            synthetic = pd.DataFrame(result["data"])
            evaluation = get_json(f"/evaluate?model={model}&n={count}" + (f"&target={target}" if target else ""))
        st.session_state["synthetic"] = synthetic
        st.success(f"Generated {len(synthetic)} rows")

    if "synthetic" in st.session_state:
        synthetic = st.session_state["synthetic"]
        st.dataframe(synthetic, use_container_width=True, hide_index=True)
        st.download_button("Download CSV", synthetic.to_csv(index=False).encode("utf-8"), "synthetic_data.csv", "text/csv")

elif section == "Conditional Generation":
    st.subheader("Generate records by conditions and numeric constraints")
    count = st.slider("Records", 10, 2000, 100)
    model = st.selectbox("Model", ["ctgan", "custom_gan"])
    condition_column = st.selectbox("Condition column", [""] + list(REAL_DATA.columns))
    condition_value = st.text_input("Exact condition value")
    constraint_column = st.selectbox("Constraint column", [""] + list(REAL_DATA.select_dtypes(include="number").columns))
    c1, c2 = st.columns(2)
    minimum = c1.number_input("Minimum", value=0.0)
    maximum = c2.number_input("Maximum", value=1000000.0)
    if st.button("Generate constrained data", type="primary"):
        conditions = {condition_column: condition_value} if condition_column and condition_value else {}
        constraints = {constraint_column: [float(minimum), float(maximum)]} if constraint_column else {}
        payload = {"n": count, "model": model, "conditions": conditions, "constraints": constraints}
        try:
            result = post_json("/generate/conditional", payload)
            synthetic = pd.DataFrame(result["data"])
            st.dataframe(synthetic, use_container_width=True, hide_index=True)
            st.download_button("Download constrained CSV", synthetic.to_csv(index=False).encode(), "constrained_synthetic.csv", "text/csv")
        except Exception as exc:
            st.error(str(exc))

elif section == "Model Comparison":
    st.subheader("Compare generation models")
    count = st.slider("Evaluation rows", 10, 2000, 500)
    if st.button("Run comparison", type="primary"):
        try:
            result = get_json(f"/compare?n={count}", 300)
            rows = []
            for name, metrics in result["comparison"].items():
                if "error" not in metrics:
                    rows.append({"Model": name, "Quality": metrics["quality_score"],
                                 "KS similarity": metrics["ks_similarity"], "Privacy": metrics["privacy_score"],
                                 "Duplicate rate": metrics["duplicate_rate"]})
            if rows:
                comparison = pd.DataFrame(rows)
                st.dataframe(comparison, use_container_width=True, hide_index=True)
                fig, ax = plt.subplots()
                sns.barplot(data=comparison, x="Model", y="Quality", hue="Model", ax=ax)
                st.pyplot(fig)
                st.download_button("Download comparison CSV", comparison.to_csv(index=False).encode(), "model_comparison.csv", "text/csv")
        except Exception as exc:
            st.error(str(exc))

elif section == "Privacy Analysis":
    st.subheader("Privacy risk analysis")
    count = st.slider("Synthetic records", 10, 2000, 500)
    if st.button("Analyze privacy", type="primary"):
        try:
            metrics = post_json("/privacy/analyze", {"n": count})
            c1, c2, c3 = st.columns(3)
            c1.metric("Privacy score", f"{metrics['privacy_score']:.3f}")
            c2.metric("Duplicate rate", f"{metrics['duplicate_rate']:.2%}")
            c3.metric("Nearest-neighbor distance", f"{metrics['nearest_neighbor_distance']:.3f}")
            st.json(metrics)
        except Exception as exc:
            st.error(str(exc))

elif section == "Visualization Studio":
    st.subheader("Real versus synthetic visual analysis")
    synthetic = st.session_state.get("synthetic", pd.DataFrame())
    numeric_columns = list(REAL_DATA.select_dtypes(include="number").columns)
    feature = st.selectbox("Feature", numeric_columns)
    tab1, tab2 = st.tabs(["Distribution", "Correlation"])
    with tab1:
        fig, ax = plt.subplots(figsize=(9, 4))
        sns.histplot(REAL_DATA[feature], bins=30, kde=True, alpha=.45, label="Real", ax=ax)
        if not synthetic.empty and feature in synthetic:
            sns.histplot(synthetic[feature], bins=30, kde=True, alpha=.55, label="Synthetic", ax=ax)
        ax.legend()
        st.pyplot(fig)
    with tab2:
        source = synthetic.select_dtypes(include="number") if not synthetic.empty else REAL_DATA.select_dtypes(include="number")
        fig, ax = plt.subplots(figsize=(9, 5))
        sns.heatmap(source.corr(), annot=True, fmt=".2f", cmap="coolwarm", ax=ax)
        st.pyplot(fig)

elif section == "Data Quality":
    try:
        quality = get_json("/dataset/quality", 30)
        c1, c2, c3 = st.columns(3)
        c1.metric("Status", "Passed" if quality["passed"] else "Issues found")
        c2.metric("Duplicate rate", f"{quality['duplicate_rate']:.2%}")
        c3.metric("Missing rate", f"{quality['missing_rate']:.2%}")
        if quality["issues"]:
            for issue in quality["issues"]:
                st.warning(issue)
        else:
            st.success("All automated checks passed")
    except Exception as exc:
        st.error(str(exc))

elif section == "Evaluation Report":
    model = st.selectbox("Report model", ["ctgan", "custom_gan"])
    count = st.slider("Report rows", 10, 2000, 500)
    if st.button("Create report", type="primary"):
        report = get_json(f"/evaluate?model={model}&n={count}", 300)
        st.metric("Overall quality", f"{report['evaluation']['quality_score']:.3f}")
        st.json(report)
        st.download_button("Download JSON report", __import__('json').dumps(report, indent=2), "evaluation_report.json", "application/json")

elif section == "Experiment History":
    try:
        experiments = get_json("/experiments", 30)
        rows = experiments["experiments"]
        if rows:
            st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)
        else:
            st.info("No experiments recorded yet")
    except Exception as exc:
        st.error(str(exc))

elif section == "API Playground":
    st.subheader("API request examples")
    st.code("GET " + API_URL + "/health", language="http")
    st.code("POST " + API_URL + "/generate\n{\"n\": 500, \"model\": \"ctgan\"}", language="http")
    st.code("GET " + API_URL + "/evaluate?model=ctgan&n=500", language="http")
    st.link_button("Open Swagger documentation", API_URL + "/docs")

st.markdown("""
<style>
:root {
    --ink: #10233a;
    --muted: #66758a;
    --brand: #315efb;
    --brand-dark: #2447c3;
    --surface: #ffffff;
    --canvas: #f4f7fb;
    --line: #e6ebf2;
    --success: #16866d;
}
html, body, [class*="css"] { font-family: Inter, ui-sans-serif, system-ui, -apple-system, "Segoe UI", sans-serif; }
.stApp { background: var(--canvas); }
[data-testid="stHeader"] { background: rgba(244,247,251,.82); backdrop-filter: blur(12px); }
[data-testid="stSidebar"] {
    background: #0d1b2a;
    border-right: 1px solid rgba(255,255,255,.06);
}
[data-testid="stSidebar"] * { color: #dce6f2; }
[data-testid="stSidebar"] [role="radiogroup"] { gap: 4px; }
[data-testid="stSidebar"] [role="radio"] {
    padding: 9px 10px;
    margin: 2px 0;
    border-radius: 9px;
}
[data-testid="stSidebar"] [role="radio"]:hover { background: rgba(255,255,255,.07); }
[data-testid="stSidebar"] [data-checked="true"] { background: #315efb; }
[data-testid="stSidebar"] hr { border-color: rgba(255,255,255,.09); }
.block-container { max-width: 1280px; padding-top: 2rem; padding-bottom: 4rem; }
main h1 {
    color: var(--ink); font-size: 2.05rem; letter-spacing: -.035em;
    margin-bottom: .15rem;
}
main h2, main h3 { color: var(--ink); letter-spacing: -.018em; }
main [data-testid="stCaptionContainer"] { color: #475569 !important; }
div[data-testid="stAppViewBlockContainer"] h1,
div[data-testid="stAppViewBlockContainer"] h2,
div[data-testid="stAppViewBlockContainer"] h3 { color: #10233a !important; }
[data-testid="stMetric"] { min-height: 118px; background: #ffffff; border: 1px solid #e4eaf2; border-radius: 14px; padding: 16px 18px; }
[data-testid="stMetricLabel"] { white-space: normal; }
[data-testid="stMetricValue"] { overflow-wrap: normal; white-space: nowrap; font-size: clamp(1.35rem, 2vw, 1.75rem) !important; }
[data-testid="stMarkdownContainer"] p,
[data-testid="stMarkdownContainer"] li,
[data-testid="stMarkdownContainer"] span { color: #334155 !important; opacity: 1 !important; }
[data-testid="stAlert"] {
    border: 1px solid #dbe5f0 !important;
    border-radius: 12px;
    background: #ffffff !important;
    color: #334155 !important;
    box-shadow: 0 4px 14px rgba(31,45,61,.035);
}
[data-testid="stAlert"] p,
[data-testid="stAlert"] span,
[data-testid="stAlert"] div { color: #334155 !important; opacity: 1 !important; }
[data-testid="stSidebar"] [data-testid="stMetricLabel"] { color: #cbd5e1 !important; }
[data-testid="stSidebar"] [data-testid="stMetricValue"] { color: #ffffff !important; }
[data-baseweb="tab"] { height: 46px; font-weight: 700; }
[data-baseweb="tab-panel"] { padding-top: 16px; }
[data-testid="stFileUploader"] section { background: white; border: 1px dashed #bcc8d6; border-radius: 12px; }
[data-testid="stExpander"] { border: 1px solid var(--line); border-radius: 12px; background: white; }
[data-testid="stAppViewContainer"] { --text-color: #10233a; }
[data-testid="stMain"] *,
[data-testid="stMainBlockContainer"] * { text-shadow: none !important; }
[data-testid="stMain"] p { color: #334155 !important; }
[data-testid="stMain"] h1,
[data-testid="stMain"] h2,
[data-testid="stMain"] h3,
[data-testid="stMain"] h4 { color: #10233a !important; opacity: 1 !important; }
[data-testid="stMain"] [data-testid="stAlert"] p,
[data-testid="stMain"] [data-testid="stAlert"] span { color: #334155 !important; }
[data-testid="stMain"] [data-testid="stAlert"] { background: #ffffff !important; }
.platform-card { min-height: 96px; background: #ffffff; border: 1px solid #dde6f1; border-left: 4px solid #315efb; border-radius: 12px; padding: 20px; color: #334155 !important; box-shadow: 0 5px 16px rgba(31,45,61,.05); margin-bottom: 14px; }
.platform-card.success { border-left-color: #16866d; }
.platform-card p { margin: 0; color: #334155 !important; font-weight: 650; line-height: 1.55; }
</style>
""", unsafe_allow_html=True)