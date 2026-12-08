import pandas as pd

from evaluation.metrics import evaluate_data, privacy_metrics, statistical_similarity


def test_evaluation_metrics():
    real = pd.DataFrame({
        "age": [20, 21, 22, 23, 24, 25],
        "spending": [100, 120, 130, 150, 180, 200],
    })
    synthetic = real.copy()

    statistics = statistical_similarity(real, synthetic)
    privacy = privacy_metrics(real, synthetic)
    evaluation = evaluate_data(real, synthetic)

    assert 0 <= statistics["ks_similarity"] <= 1
    assert 0 <= privacy["privacy_score"] <= 1
    assert 0 <= evaluation["quality_score"] <= 1


def test_api_routes():
    from fastapi.testclient import TestClient
    from api.app import app

    with TestClient(app) as client:
        health = client.get("/health")
        assert health.status_code == 200
        assert health.json()["status"] == "healthy"

        generate = client.post("/generate", json={"n": 5, "model": "ctgan"})
        assert generate.status_code == 200
        assert len(generate.json()["data"]) == 5
