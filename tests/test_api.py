import base64

import cv2
import numpy as np
from fastapi.testclient import TestClient

from backend.app import main
from backend.app.main import app
from backend.app.services.detection import DetectionService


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


def test_cors_allows_only_this_projects_vercel_deployments():
    headers = {
        "Access-Control-Request-Method": "GET",
    }

    with TestClient(app) as client:
        allowed_origins = (
            "https://face-mask-detection1-ochre.vercel.app",
            "https://face-mask-detection1-preview-123-geetha-123.vercel.app",
        )
        for origin in allowed_origins:
            allowed = client.options(
                "/api/health", headers={**headers, "Origin": origin}
            )
            assert allowed.status_code == 200
            assert allowed.headers["access-control-allow-origin"] == origin

        denied = client.options(
            "/api/health",
            headers={**headers, "Origin": "https://another-project-preview.vercel.app"},
        )

    assert denied.status_code == 400


def test_image_endpoint_returns_annotated_results_for_supported_formats(monkeypatch):
    monkeypatch.setattr(main, "DetectionService", lambda: _ImageDetectionService())

    with TestClient(app) as client:
        for extension, image_extension, content_type in (
            (".jpg", ".jpg", "image/jpeg"),
            (".jpeg", ".jpg", "image/jpeg"),
            (".png", ".png", "image/png"),
        ):
            image = np.full((80, 120, 3), 255, dtype=np.uint8)
            success, encoded = cv2.imencode(image_extension, image)
            assert success

            response = client.post(
                "/api/detections/image",
                files={
                    "file": (
                        f"sample{extension}",
                        encoded.tobytes(),
                        content_type,
                    )
                },
            )

            assert response.status_code == 200
            result = response.json()
            assert result["total_faces"] == 1
            assert result["masked_faces"] == 1
            assert result["unmasked_faces"] == 0
            assert result["detections"][0]["confidence"] == 0.94
            assert result["annotated_image"].startswith("data:image/jpeg;base64,")

            image_data = result["annotated_image"].split(",", 1)[1]
            annotated = cv2.imdecode(
                np.frombuffer(base64.b64decode(image_data), dtype=np.uint8),
                cv2.IMREAD_COLOR,
            )
            assert annotated.shape == image.shape
            assert not np.array_equal(annotated[10, 10], image[10, 10])


def test_image_endpoint_rejects_unsupported_malformed_and_oversized_uploads(
    monkeypatch,
):
    monkeypatch.setattr(main, "DetectionService", lambda: _ImageDetectionService())

    with TestClient(app) as client:
        unsupported = client.post(
            "/api/detections/image",
            files={"file": ("sample.gif", b"gif", "image/gif")},
        )
        mismatch = client.post(
            "/api/detections/image",
            files={"file": ("sample.png", b"png", "image/jpeg")},
        )
        malformed = client.post(
            "/api/detections/image",
            files={"file": ("sample.png", b"not an image", "image/png")},
        )
        oversized = client.post(
            "/api/detections/image",
            files={
                "file": (
                    "sample.jpg",
                    b"x" * (10 * 1024 * 1024 + 1),
                    "image/jpeg",
                )
            },
        )

    assert unsupported.status_code == 415
    assert mismatch.status_code == 415
    assert malformed.status_code == 400
    assert oversized.status_code == 413


class _ImageDetectionService:
    model_ready = True
    annotate = staticmethod(DetectionService.annotate)

    def analyze(self, _image_bytes):
        return {
            "detections": [
                {
                    "label": "MASK",
                    "confidence": 0.94,
                    "box": {"x": 10, "y": 10, "width": 40, "height": 40},
                    "image_width": 120,
                    "image_height": 80,
                }
            ],
            "total_faces": 1,
            "masked_faces": 1,
            "unmasked_faces": 0,
            "incorrectly_worn_faces": 0,
            "image_width": 120,
            "image_height": 80,
        }
