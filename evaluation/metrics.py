import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def statistical_similarity(real: pd.DataFrame, synthetic: pd.DataFrame) -> dict:
    numeric_real = real.select_dtypes(include=[np.number])
    numeric_synthetic = synthetic.select_dtypes(include=[np.number]).reindex(columns=numeric_real.columns)

    ks_scores = []
    mean_scores = []
    for column in numeric_real.columns:
        ks_scores.append(1.0 - ks_2samp(numeric_real[column].dropna(), numeric_synthetic[column].dropna()).statistic)
        real_mean = abs(numeric_real[column].mean())
        error = abs(numeric_real[column].mean() - numeric_synthetic[column].mean())
        mean_scores.append(max(0.0, 1.0 - error / (real_mean + 1e-8)))

    real_corr = numeric_real.corr()
    synthetic_corr = numeric_synthetic.corr()
    correlation_similarity = float(np.nanmean(
        1.0 - np.abs(real_corr.fillna(0).to_numpy() - synthetic_corr.fillna(0).to_numpy()).mean(axis=0)
    ))
    return {
        "ks_similarity": float(np.mean(ks_scores)),
        "mean_similarity": float(np.mean(mean_scores)),
        "correlation_similarity": float(np.clip(correlation_similarity, 0.0, 1.0)),
    }


def privacy_metrics(real: pd.DataFrame, synthetic: pd.DataFrame) -> dict:
    numeric_real = real.select_dtypes(include=[np.number]).fillna(0)
    numeric_synthetic = synthetic.select_dtypes(include=[np.number]).reindex(columns=numeric_real.columns).fillna(0)
    if numeric_real.empty or numeric_synthetic.empty:
        return {"duplicate_rate": 0.0, "nearest_neighbor_distance": 0.0, "privacy_score": 1.0}

    scaler = StandardScaler()
    real_scaled = scaler.fit_transform(numeric_real)
    synthetic_scaled = scaler.transform(numeric_synthetic)

    exact_duplicates = 0
    real_records = set(map(tuple, real_scaled.round(6)))
    for record in map(tuple, synthetic_scaled.round(6)):
        exact_duplicates += record in real_records

    nearest_distances = []
    for record in synthetic_scaled:
        nearest_distances.append(float(np.min(np.linalg.norm(real_scaled - record, axis=1))))
    duplicate_rate = exact_duplicates / max(len(synthetic_scaled), 1)
    nearest_distance = float(np.mean(nearest_distances))
    privacy_score = float(np.clip((1.0 - duplicate_rate) * min(1.0, nearest_distance), 0.0, 1.0))
    return {
        "duplicate_rate": float(duplicate_rate),
        "nearest_neighbor_distance": nearest_distance,
        "privacy_score": privacy_score,
    }


def evaluate_ml_utility(real: pd.DataFrame, target_column: str, synthetic: pd.DataFrame) -> dict:
    if target_column not in real.columns or target_column not in synthetic.columns:
        return {"error": f"Target column '{target_column}' is missing"}

    real = real.select_dtypes(include=[np.number]).dropna()
    synthetic = synthetic.select_dtypes(include=[np.number]).dropna()
    if target_column not in real.columns:
        return {"error": f"Target column '{target_column}' must be numeric"}

    X_real = real.drop(columns=[target_column])
    y_real = real[target_column]
    X_synthetic = synthetic.reindex(columns=X_real.columns).dropna()
    y_synthetic = synthetic.reindex(index=X_synthetic.index)[target_column].reindex(index=X_synthetic.index)

    if len(X_real) < 4 or len(X_synthetic) < 4:
        return {"accuracy": 0.0, "baseline_accuracy": 0.0, "utility_score": 0.0}

    X_train, X_test, y_train, y_test = train_test_split(X_real, y_real, test_size=0.25, random_state=42, stratify=y_real if y_real.nunique() > 1 else None)
    baseline = LogisticRegression(max_iter=1000)
    synthetic_model = LogisticRegression(max_iter=1000)

    baseline.fit(X_train, y_train)
    synthetic_model.fit(X_synthetic, y_synthetic)

    baseline_accuracy = float(accuracy_score(y_test, baseline.predict(X_test)))
    synthetic_accuracy = float(accuracy_score(y_test, synthetic_model.predict(X_test)))
    utility_score = float(max(0.0, min(1.0, synthetic_accuracy / max(baseline_accuracy, 1e-8))))
    return {
        "baseline_accuracy": baseline_accuracy,
        "synthetic_accuracy": synthetic_accuracy,
        "utility_score": utility_score,
    }


def evaluate_data(real: pd.DataFrame, synthetic: pd.DataFrame, target_column: str | None = None) -> dict:
    statistics = statistical_similarity(real, synthetic)
    privacy = privacy_metrics(real, synthetic)
    utility = evaluate_ml_utility(real, target_column, synthetic) if target_column else {"utility_score": None}
    quality = float(np.mean([
        statistics["ks_similarity"],
        statistics["mean_similarity"],
        statistics["correlation_similarity"],
        privacy["privacy_score"],
        utility.get("utility_score") or 0.0,
    ]))
    return {**statistics, **privacy, "ml_utility": utility, "quality_score": quality}