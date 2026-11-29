from fastapi.testclient import TestClient

from backend.app.main import app


def test_health_and_unconfigured_model_response(monkeypatch):
    monkeypatch.setenv("MASK_MODEL_PATH", "C:/missing-mask-model.keras")

    with TestClient(app) as client:
        health = client.get("/api/health")
        response = client.post(
            "/api/detections/frame",
            files={"file": ("frame.jpg", b"frame-data", "image/jpeg")},
        )

    assert health.status_code == 200
    assert health.json() == {"status": "ok", "model_ready": False}
    assert response.status_code == 503
    assert "model is not available" in response.json()["detail"]
