from contextlib import asynccontextmanager
from datetime import datetime
from pathlib import Path
from typing import Optional

import pandas as pd
from fastapi import FastAPI, HTTPException, Query, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from evaluation.metrics import evaluate_data, privacy_metrics

DATA_PATH = Path("data/processed_data.csv")
df = pd.read_csv(DATA_PATH)
models = {}
experiments = []


@asynccontextmanager
async def lifespan(application: FastAPI):
    global df
    df = pd.read_csv(DATA_PATH)
    try:
        from models.ctgan_model import train_ctgan

        models["ctgan"] = train_ctgan(df)
    except Exception as exc:
        print(f"CTGAN startup warning: {exc}")
    try:
        from models.gan import train_custom_gan

        models["custom_gan"] = train_custom_gan(df, epochs=20)
    except Exception as exc:
        print(f"Custom GAN startup warning: {exc}")
    yield
    models.clear()


app = FastAPI(title="Synthetic Data Studio API", version="3.0", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"])


class GenerateRequest(BaseModel):
    n: int = Field(default=100, ge=1, le=10000)
    model: str = Field(default="ctgan", pattern="^(ctgan|custom_gan)$")


class PrivacyAnalyzeRequest(BaseModel):
    n: int = Field(default=500, ge=10, le=5000)


class ConditionRequest(BaseModel):
    n: int = Field(default=100, ge=1, le=10000)
    model: str = "ctgan"
    conditions: dict[str, object] = {}
    constraints: dict[str, list[float]] = {}


class PrivacyRequest(BaseModel):
    columns: list[str] = []
    method: str = Field(default="mask", pattern="^(mask|drop|jitter)$")


class ExperimentRequest(BaseModel):
    name: str = Field(min_length=1, max_length=100)
    model: str = "ctgan"
    parameters: dict[str, object] = {}


class DomainGenerateRequest(BaseModel):
    domain: str = Field(default="Finance", pattern="^(Finance|Insurance|Healthcare|HR|Retail|Education)$")
    n: int = Field(default=100, ge=1, le=10000)
    seed: int | None = Field(default=None, ge=0)


def generate_synthetic(model_name: str, n: int) -> pd.DataFrame:
    if model_name not in models:
        raise HTTPException(status_code=503, detail="Model is still loading")
    if model_name == "ctgan":
        from models.ctgan_model import generate_ctgan

        return generate_ctgan(models[model_name], n, columns=df.columns)
    from models.gan import generate_custom_gan

    return generate_custom_gan(models[model_name], n)


@app.get("/")
def home():
    return {"message": "Synthetic Data Studio API Running", "version": "3.0"}


@app.get("/health")
def health():
    return {"status": "healthy", "available_models": list(models), "rows": len(df), "columns": list(df.columns)}


@app.get("/dataset/overview")
def dataset_overview():
    missing = df.isna().sum()
    return {
        "rows": len(df),
        "columns": len(df.columns),
        "shape": list(df.shape),
        "dtypes": {k: str(v) for k, v in df.dtypes.items()},
        "missing_values": missing[missing > 0].to_dict(),
        "missing_percentage": (missing / max(len(df), 1) * 100).round(2).to_dict(),
        "duplicate_rows": int(df.duplicated().sum()),
        "memory_mb": round(df.memory_usage(deep=True).sum() / 1024 / 1024, 3),
        "preview": df.head(20).to_dict(orient="records"),
        "statistics": df.describe(include="all").replace(float("nan"), None).to_dict(),
    }


@app.get("/dataset/quality")
def dataset_quality():
    numeric = df.select_dtypes(include="number")
    issues = []
    if df.duplicated().any():
        issues.append("Duplicate rows detected")
    if df.isna().any().any():
        issues.append("Missing values detected")
    if (numeric < 0).any().any():
        issues.append("Unexpected negative numeric values detected")
    if "Conversion_Rate" in df.columns:
        invalid = ((df["Conversion_Rate"] < 0) | (df["Conversion_Rate"] > 1)).sum()
        if invalid:
            issues.append(f"{invalid} conversion-rate values outside 0–1")
    return {
        "checks": len(issues) + 3,
        "issues": issues,
        "passed": not issues,
        "duplicate_rate": float(df.duplicated().mean()),
        "missing_rate": float(df.isna().mean().mean()),
    }


@app.post("/dataset/upload")
async def upload_dataset(file: UploadFile = File(...)):
    global df
    if not file.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Only CSV files are supported")
    try:
        df = pd.read_csv(file.file)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid CSV: {exc}")
    if df.empty:
        raise HTTPException(status_code=400, detail="Uploaded dataset is empty")
    if df.select_dtypes(include="number").shape[1] == 0:
        raise HTTPException(status_code=400, detail="Uploaded dataset must contain at least one numeric column")
    DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(DATA_PATH, index=False)
    models.clear()
    return {"filename": file.filename, "rows": len(df), "columns": list(df.columns)}


@app.get("/models")
def available_models():
    return {"models": ["ctgan", "custom_gan"]}


@app.post("/generate")
def generate(request: GenerateRequest):
    result = generate_synthetic(request.model, request.n)
    result = result.reindex(columns=df.columns)
    record = {
        "name": f"Generation {len(experiments) + 1}",
        "model": request.model,
        "parameters": {"n": request.n},
        "rows": len(result),
        "created_at": datetime.now().isoformat(),
    }
    experiments.append(record)
    return {"model": request.model, "count": len(result), "data": result.to_dict(orient="records")}


@app.get("/generate")
def generate_get(n: int = Query(100, ge=1, le=10000), model: str = Query("ctgan", pattern="^(ctgan|custom_gan)$")):
    return generate(GenerateRequest(n=n, model=model))


@app.post("/generate/conditional")
def generate_conditional(request: ConditionRequest):
    result = generate_synthetic(request.model, max(request.n * 5, request.n)).reindex(columns=df.columns)
    for column, value in request.conditions.items():
        if column not in result.columns:
            raise HTTPException(status_code=400, detail=f"Unknown column: {column}")
        if isinstance(value, list):
            result = result[result[column].isin(value)]
        else:
            result = result[result[column] == value]
    for column, bounds in request.constraints.items():
        if column not in result.columns:
            raise HTTPException(status_code=400, detail=f"Unknown constraint column: {column}")
        if len(bounds) >= 1:
            result = result[result[column] >= bounds[0]]
        if len(bounds) >= 2:
            result = result[result[column] <= bounds[1]]
    if len(result) < request.n:
        result = generate_synthetic(request.model, request.n).reindex(columns=df.columns)
    return {"model": request.model, "count": len(result.head(request.n)), "data": result.head(request.n).to_dict(orient="records")}


@app.post("/privacy/analyze")
def privacy_analyze(request: PrivacyAnalyzeRequest):
    synthetic = generate_synthetic("ctgan", request.n)
    return privacy_metrics(df, synthetic)


@app.post("/privacy/mask")
def privacy_mask(request: PrivacyRequest, n: int = 500):
    synthetic = generate_synthetic("ctgan", n)
    unknown = set(request.columns) - set(synthetic.columns)
    if unknown:
        raise HTTPException(status_code=400, detail=f"Unknown columns: {sorted(unknown)}")
    if request.method == "drop":
        synthetic = synthetic.drop(columns=request.columns)
    elif request.method == "mask":
        for column in request.columns:
            synthetic[column] = "***MASKED***"
    else:
        numeric = synthetic[request.columns].select_dtypes(include="number")
        synthetic[numeric.columns] = numeric + numeric.std() * 0.02
    return {"method": request.method, "data": synthetic.to_dict(orient="records")}


@app.get("/evaluate")
def evaluate(model: str = Query("ctgan", pattern="^(ctgan|custom_gan)$"), n: int = Query(500, ge=10, le=5000), target: Optional[str] = None):
    synthetic = generate_synthetic(model, n)
    if target and target not in df.columns:
        raise HTTPException(status_code=400, detail=f"Unknown target column: {target}")
    return {"model": model, "evaluation": evaluate_data(df, synthetic, target)}


@app.get("/compare")
def compare(n: int = Query(500, ge=10, le=5000), target: Optional[str] = None):
    comparison = {}
    for model in ("ctgan", "custom_gan"):
        try:
            synthetic = generate_synthetic(model, n)
            comparison[model] = evaluate_data(df, synthetic, target)
        except Exception as exc:
            comparison[model] = {"error": str(exc)}
    return {"count": n, "comparison": comparison}


@app.post("/experiments")
def create_experiment(request: ExperimentRequest):
    result = {"id": len(experiments) + 1, "name": request.name, "model": request.model,
              "parameters": request.parameters, "status": "completed", "created_at": datetime.now().isoformat()}
    experiments.append(result)
    return result


@app.get("/experiments")
def list_experiments():
    return {"experiments": experiments}


@app.post("/experiments/{experiment_id}/delete")
def delete_experiment(experiment_id: int):
    global experiments
    for index, experiment in enumerate(experiments):
        if experiment.get("id") == experiment_id:
            experiments.pop(index)
            return {"deleted": experiment_id}
    raise HTTPException(status_code=404, detail="Experiment not found")


@app.get("/report/html")
def html_report(model: str = "ctgan", n: int = 500):
    synthetic = generate_synthetic(model, n)
    report = evaluate_data(df, synthetic)
    rows = "".join(f"<tr><td>{key}</td><td>{value}</td></tr>" for key, value in report.items() if not isinstance(value, dict))
    html = f"<html><body><h1>Synthetic Data Quality Report</h1><h2>Model: {model}</h2><table border='1'>{rows}</table></body></html>"
    return {"filename": "synthetic_data_report.html", "content": html}


@app.get("/domains")
def list_domains():
    from domain_generator import get_domains
    return {"domains": get_domains()}


@app.post("/domains/generate")
def generate_domain_data(request: DomainGenerateRequest):
    from domain_generator import generate_domain
    try:
        synthetic = generate_domain(request.domain, request.n, request.seed)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    record = {
        "name": f"{request.domain} generation {len(experiments) + 1}",
        "model": "domain-template",
        "parameters": {"domain": request.domain, "n": request.n, "seed": request.seed},
        "rows": len(synthetic),
        "created_at": datetime.now().isoformat(),
    }
    experiments.append(record)
    return {"domain": request.domain, "count": len(synthetic), "data": synthetic.to_dict(orient="records")}