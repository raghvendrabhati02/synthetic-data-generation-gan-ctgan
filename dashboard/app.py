import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests
import seaborn as sns
import streamlit as st

try:
    from evaluation.metrics import evaluate_data, privacy_metrics
except Exception:
    evaluate_data = None
    privacy_metrics = None

st.set_page_config(page_title="Synthetic Data Studio", page_icon="🧪", layout="wide")

try:
    API_URL = st.secrets["API_URL"]
except Exception:
    API_URL = os.getenv("API_URL", "https://synthetic-data-generation-gan-ctgan.onrender.com")
API_URL = API_URL.rstrip("/")
REAL_DATA = pd.read_csv("data/processed_data.csv")

try:
    health_response = requests.get(f"{API_URL}/health", timeout=5)
    if health_response.ok:
        health = health_response.json()
        api_status = True
        API_MODE = "full"
    else:
        root_response = requests.get(f"{API_URL}/", timeout=5)
        api_status = root_response.ok
        API_MODE = "legacy"
        health = {"rows": len(REAL_DATA), "columns": list(REAL_DATA.columns)}
except Exception:
    health = {}
    api_status = False
    API_MODE = "offline"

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
        "Dashboard", "Domain Studio", "Dataset Overview", "Data Upload", "Generate Data",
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


def generate_compat(count: int, model: str) -> pd.DataFrame:
    if API_MODE == "legacy":
        response = requests.get(f"{API_URL}/generate?n={count}", timeout=120)
        response.raise_for_status()
        payload = response.json()
        if isinstance(payload, list):
            return pd.DataFrame(payload)
        if isinstance(payload, dict) and "data" in payload:
            return pd.DataFrame(payload["data"])
    else:
        payload = post_json("/generate", {"n": count, "model": model})
        return pd.DataFrame(payload.get("data", payload))


def evaluate_compat(synthetic: pd.DataFrame, model: str, target=None) -> dict:
    try:
        if target:
            return get_json(f"/evaluate?model={model}&n={len(synthetic)}&target={target}")
        return get_json(f"/evaluate?model={model}&n={len(synthetic)}")
    except Exception:
        if evaluate_data:
            return {"model": model, "evaluation": evaluate_data(REAL_DATA, synthetic, target)}
        return {"model": model, "evaluation": {"quality_score": 0.0, "note": "Evaluation service unavailable"}}


def generate_domain_compat(domain: str, count: int, seed: int) -> pd.DataFrame:
    r = np.random.default_rng(seed)
    if domain == "Finance":
        age = r.integers(21, 75, count)
        income = r.normal(85000, 42000, count).clip(18000, 350000)
        debt = r.uniform(0.03, 0.72, count)
        credit = (850 - debt * 340 - r.normal(25, 65, count)).clip(300, 850).round().astype(int)
        loan = r.normal(income * r.uniform(0.08, 0.55, count), income * 0.08).clip(1000, 250000)
        status = np.select([credit < 580, credit < 670], ["Rejected", "Review"], default="Approved")
        return pd.DataFrame({"Customer_ID": np.arange(10001, 10001+count), "Age": age, "Annual_Income": income.round(2), "Credit_Score": credit, "Debt_to_Income_Ratio": debt.round(4), "Loan_Amount": loan.round(2), "Loan_Status": status, "Fraud_Score": r.beta(2, 12, count).round(4), "Risk_Category": np.where(credit < 580, "High", np.where(credit < 670, "Medium", "Low"))})
    if domain == "Insurance":
        policy = r.choice(["Health", "Life", "Motor", "Home", "Travel"], count)
        premium = r.normal(2600, 1500, count).clip(300, 12000)
        coverage = r.normal(500000, 260000, count).clip(50000, 2000000)
        claim = r.uniform(0, 1, count) < 0.31
        claim_amount = np.where(claim, r.normal(coverage * 0.12, coverage * 0.05).clip(500, coverage), 0)
        return pd.DataFrame({"Policyholder_ID": np.arange(20001, 20001+count), "Policy_Type": policy, "Age": r.integers(18, 82, count), "Annual_Premium": premium.round(2), "Coverage_Amount": coverage.round(2), "Claim_Made": claim, "Claim_Amount": claim_amount.round(2), "Claim_Status": np.where(claim, r.choice(["Approved", "Pending", "Rejected"], count), "Not Filed"), "Fraud_Score": r.beta(2, 14, count).round(4), "Renewal_Status": r.choice(["Renewed", "Due", "Lapsed"], count, p=[0.72,0.18,0.10])})
    if domain == "Healthcare":
        diagnosis = r.choice(["Hypertension", "Diabetes", "Asthma", "Cardiac", "No Major Condition", "Migraine"], count)
        stay = r.integers(1, 15, count)
        visits = r.integers(1, 9, count)
        cost = r.normal(6500 + visits * 850 + stay * 1500, 2200, count).clip(250, 80000)
        return pd.DataFrame({"Patient_ID": np.arange(30001, 30001+count), "Age": r.integers(1, 91, count), "Diagnosis": diagnosis, "Length_of_Stay_Days": stay, "Annual_Visits": visits, "Lab_Result_Score": r.normal(78, 12, count).clip(25,100).round(2), "Treatment_Cost": cost.round(2), "Insurance_Covered": r.choice([True,False], count, p=[0.78,0.22]), "Readmission_Risk": r.beta(2,8,count).round(4), "Discharge_Status": r.choice(["Recovered","Stable","Follow-up","Transferred"], count, p=[0.45,0.35,0.17,0.03])})
    if domain == "HR":
        experience = r.integers(0, 31, count)
        salary = r.normal(55000 + experience * 1800, 14000, count).clip(22000, 220000)
        performance = r.normal(72 + experience * 0.15, 12, count).clip(20, 100)
        return pd.DataFrame({"Employee_ID": np.arange(40001, 40001+count), "Department": r.choice(["Engineering","Sales","Finance","Human Resources","Operations","Marketing"], count), "Age": r.integers(21,65,count), "Experience_Years": experience, "Salary": salary.round(2), "Performance_Score": performance.round(2), "Training_Hours": r.integers(0,121,count), "Attendance_Rate": r.uniform(0.72,1,count).round(4), "Attrition_Risk": r.beta(2,9,count).round(4), "Employment_Status": r.choice(["Active","On Leave","Terminated"], count, p=[0.86,0.09,0.05])})
    if domain == "Retail":
        quantity = r.integers(1,16,count)
        price = r.normal(85,65,count).clip(5,800)
        discount = r.choice([0,0.05,0.10,0.15,0.20,0.30], count)
        return pd.DataFrame({"Transaction_ID": np.arange(50001,50001+count), "Store_Region": r.choice(["North","South","East","West","Central"], count), "Product_Category": r.choice(["Electronics","Fashion","Grocery","Furniture","Beauty","Sports"], count), "Quantity": quantity, "Unit_Price": price.round(2), "Discount_Rate": discount, "Revenue": (quantity*price*(1-discount)).round(2), "Payment_Method": r.choice(["Card","Cash","UPI","Wallet"], count), "Customer_Rating": r.integers(1,6,count), "Return_Status": r.choice(["Not Returned","Returned"], count, p=[0.93,0.07])})
    attendance = r.uniform(0.55,1,count)
    assignment = r.normal(68 + attendance*18,12,count).clip(20,100)
    exam = r.normal(assignment*0.65+25,10,count).clip(20,100)
    final = (attendance*20+assignment*0.35+exam*0.45).clip(20,100)
    return pd.DataFrame({"Student_ID": np.arange(60001,60001+count), "Age": r.integers(16,35,count), "Course": r.choice(["Computer Science","Business","Engineering","Medicine","Arts","Law"], count), "Attendance_Rate": attendance.round(4), "Assignment_Score": assignment.round(2), "Exam_Score": exam.round(2), "Final_Score": final.round(2), "Fee_Status": r.choice(["Paid","Pending","Partial"], count, p=[0.68,0.20,0.12]), "Dropout_Risk": r.beta(2,10,count).round(4), "Academic_Status": np.where(final >= 60,"Passed","Needs Improvement")})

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
    except Exception:
        missing = REAL_DATA.isna().sum()
        overview = {
            "rows": len(REAL_DATA), "columns": len(REAL_DATA.columns),
            "duplicate_rows": int(REAL_DATA.duplicated().sum()),
            "memory_mb": round(REAL_DATA.memory_usage(deep=True).sum() / 1024 / 1024, 3),
            "dtypes": {k: str(v) for k, v in REAL_DATA.dtypes.items()},
            "missing_values": missing[missing > 0].to_dict(),
            "preview": REAL_DATA.head(20).to_dict(orient="records"),
            "statistics": REAL_DATA.describe(include="all").replace(float("nan"), None).to_dict(),
        }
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

elif section == "Data Upload":
    st.subheader("Upload a CSV dataset")
    uploaded = st.file_uploader("Choose CSV", type=["csv"])
    if uploaded:
        preview = pd.read_csv(uploaded)
        st.dataframe(preview.head(20), use_container_width=True, hide_index=True)
        if st.button("Use this dataset", type="primary"):
            if API_MODE == "full":
                uploaded.seek(0)
                response = requests.post(f"{API_URL}/dataset/upload", files={"file": (uploaded.name, uploaded, "text/csv")}, timeout=120)
                if response.ok:
                    st.success(f"Uploaded {response.json()['rows']} rows")
                    st.rerun()
                else:
                    st.error(response.text)
            else:
                st.warning("Dataset upload requires the upgraded live API. Local preview is available, but live server deployment must be updated.")

elif section == "Generate Data":
    model = st.selectbox("Model", ["ctgan", "custom_gan"])
    count = st.slider("Rows to generate", 10, 5000, 500)
    target = st.text_input("Optional target column")
    if st.button("Generate", type="primary"):
        with st.spinner("Generating and evaluating..."):
            try:
                synthetic = generate_compat(count, model)
                evaluation = evaluate_compat(synthetic, model, target or None)
            except Exception as exc:
                st.error(f"Generation unavailable: {exc}")
                st.stop()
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
        try:
            if API_MODE == "full":
                payload = {"n": count, "model": model, "conditions": conditions, "constraints": constraints}
                result = post_json("/generate/conditional", payload)
                synthetic = pd.DataFrame(result["data"])
            else:
                synthetic = generate_compat(max(count * 5, count), model)
                for column, value in conditions.items():
                    if column not in synthetic.columns:
                        raise ValueError(f"Unknown column: {column}")
                    synthetic = synthetic[synthetic[column].astype(str) == str(value)]
                for column, bounds in constraints.items():
                    if column not in synthetic.columns:
                        raise ValueError(f"Unknown constraint column: {column}")
                    synthetic = synthetic[(synthetic[column] >= bounds[0]) & (synthetic[column] <= bounds[1])]
                synthetic = synthetic.head(count)
            st.dataframe(synthetic, use_container_width=True, hide_index=True)
            st.download_button("Download constrained CSV", synthetic.to_csv(index=False).encode(), "constrained_synthetic.csv", "text/csv")
        except Exception as exc:
            st.error(str(exc))

elif section == "Model Comparison":
    st.subheader("Compare generation models")
    count = st.slider("Evaluation rows", 10, 2000, 500)
    if st.button("Run comparison", type="primary"):
        try:
            if API_MODE == "full":
                result = get_json(f"/compare?n={count}", 300)
                rows = []
                for name, metrics in result["comparison"].items():
                    if "error" not in metrics:
                        rows.append({"Model": name, "Quality": metrics["quality_score"], "KS similarity": metrics["ks_similarity"], "Privacy": metrics["privacy_score"], "Duplicate rate": metrics["duplicate_rate"]})
            else:
                synthetic = generate_compat(count, "ctgan")
                if evaluate_data:
                    metrics = evaluate_data(REAL_DATA, synthetic)
                    rows = [{"Model": "ctgan (live)", "Quality": metrics["quality_score"], "KS similarity": metrics["ks_similarity"], "Privacy": metrics["privacy_score"], "Duplicate rate": metrics["duplicate_rate"]}]
                else:
                    rows = []
            if rows:
                comparison = pd.DataFrame(rows)
                st.dataframe(comparison, use_container_width=True, hide_index=True)
                fig, ax = plt.subplots()
                sns.barplot(data=comparison, x="Model", y="Quality", hue="Model", ax=ax)
                st.pyplot(fig)
                st.download_button("Download comparison CSV", comparison.to_csv(index=False).encode(), "model_comparison.csv", "text/csv")
            else:
                st.info("Full model comparison is not available in the legacy live API")
        except Exception as exc:
            st.error(str(exc))

elif section == "Privacy Analysis":
    st.subheader("Privacy risk analysis")
    count = st.slider("Synthetic records", 10, 2000, 500)
    if st.button("Analyze privacy", type="primary"):
        try:
            if API_MODE == "full":
                metrics = post_json("/privacy/analyze", {"n": count})
            else:
                synthetic = generate_compat(count, "ctgan")
                if privacy_metrics:
                    metrics = privacy_metrics(REAL_DATA, synthetic)
                else:
                    raise RuntimeError("Privacy metrics service is unavailable")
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
    if API_MODE == "full":
        try:
            quality = get_json("/dataset/quality", 30)
        except Exception as exc:
            st.error(str(exc))
            quality = None
    else:
        numeric = REAL_DATA.select_dtypes(include="number")
        issues = []
        if REAL_DATA.duplicated().any(): issues.append("Duplicate rows detected")
        if REAL_DATA.isna().any().any(): issues.append("Missing values detected")
        if (numeric < 0).any().any(): issues.append("Unexpected negative numeric values detected")
        quality = {"passed": not issues, "duplicate_rate": float(REAL_DATA.duplicated().mean()), "missing_rate": float(REAL_DATA.isna().mean().mean()), "issues": issues}
    if quality:
        c1, c2, c3 = st.columns(3)
        c1.metric("Status", "Passed" if quality["passed"] else "Issues found")
        c2.metric("Duplicate rate", f"{quality['duplicate_rate']:.2%}")
        c3.metric("Missing rate", f"{quality['missing_rate']:.2%}")
        if quality["issues"]:
            for issue in quality["issues"]: st.warning(issue)
        else:
            st.success("All automated checks passed")

elif section == "Evaluation Report":
    model = st.selectbox("Report model", ["ctgan", "custom_gan"])
    count = st.slider("Report rows", 10, 2000, 500)
    if st.button("Create report", type="primary"):
        try:
            synthetic = generate_compat(count, model)
            report = evaluate_compat(synthetic, model)
            st.metric("Overall quality", f"{report['evaluation'].get('quality_score', 0):.3f}")
            st.json(report)
            st.download_button("Download JSON report", __import__('json').dumps(report, indent=2), "evaluation_report.json", "application/json")
        except Exception as exc:
            st.error(str(exc))

elif section == "Experiment History":
    if API_MODE == "full":
        try:
            result = get_json("/experiments", 30)
            rows = result["experiments"]
        except Exception as exc:
            st.error(str(exc))
            rows = []
    else:
        st.info("Experiment persistence requires the upgraded live API. Generation runs are available in the current session.")
        rows = []
    if rows:
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

elif section == "API Playground":
    st.subheader("API request examples")
    st.code("GET " + API_URL + "/health", language="http")
    st.code("POST " + API_URL + "/generate\n{\"n\": 500, \"model\": \"ctgan\"}", language="http")
    st.code("GET " + API_URL + "/evaluate?model=ctgan&n=500", language="http")
    st.link_button("Open Swagger documentation", API_URL + "/docs")

elif section == "Domain Studio":
    st.subheader("Generate domain-specific synthetic data")
    domains = ["Finance", "Insurance", "Healthcare", "HR", "Retail", "Education"]
    domain = st.selectbox("Industry domain", domains)
    count = st.slider("Records", 10, 5000, 500)
    seed = st.number_input("Optional reproducible seed", min_value=0, value=42, step=1)

    descriptions = {
        "Finance": "Credit score, income, debt ratio, loan and fraud indicators.",
        "Insurance": "Policies, premiums, coverage, claims, renewal and fraud indicators.",
        "Healthcare": "Patient demographics, diagnoses, visits, treatment costs and readmission risk.",
        "HR": "Employees, salary, performance, attendance, training and attrition.",
        "Retail": "Transactions, products, revenue, discounts, ratings and returns.",
        "Education": "Students, courses, attendance, grades, fees and dropout risk.",
    }
    st.info(descriptions[domain])

    if st.button("Generate domain data", type="primary"):
        try:
            if API_MODE == "full":
                response = requests.post(f"{API_URL}/domains/generate", json={"domain": domain, "n": count, "seed": int(seed)}, timeout=120)
                response.raise_for_status()
                result = response.json()
                domain_df = pd.DataFrame(result["data"])
            else:
                domain_df = generate_domain_compat(domain, count, int(seed))
            st.session_state["domain_data"] = domain_df
            st.session_state["domain_name"] = domain
            st.success(f"Generated {len(domain_df):,} realistic {domain.lower()} records")
        except Exception as exc:
            st.error(str(exc))

    if "domain_data" in st.session_state:
        domain_df = st.session_state["domain_data"]
        st.dataframe(domain_df, use_container_width=True, hide_index=True)
        st.download_button("Download domain CSV", domain_df.to_csv(index=False).encode("utf-8"), f"{st.session_state.get('domain_name','domain').lower()}_synthetic.csv", "text/csv")
        numeric_df = domain_df.select_dtypes(include="number")
        if numeric_df.shape[1] >= 2:
            fig, ax = plt.subplots(figsize=(9, 4))
            sns.heatmap(numeric_df.corr(), annot=True, fmt=".2f", cmap="coolwarm", ax=ax)
            st.pyplot(fig)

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