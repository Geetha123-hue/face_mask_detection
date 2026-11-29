import cv2
import numpy as np
import pytest

from backend.app.services.detection import DetectionService, ModelUnavailableError


def test_analyze_rejects_invalid_image():
    service = DetectionService(model_path="C:/missing-model.keras")
    service.model = object()

    with pytest.raises(ValueError, match="not a valid image"):
        service.analyze(b"not an image")


def test_analyze_returns_model_unavailable_when_weights_missing():
    service = DetectionService(model_path="C:/missing-model.keras")

    with pytest.raises(ModelUnavailableError, match="not available"):
        service.analyze(b"")


def test_model_output_shape_must_match_supported_mask_classes():
    service = DetectionService(model_path="C:/missing-model.keras")
    service.model = _WrongOutputModel()
    service.face_detector = _OneFaceDetector()
    image = np.zeros((100, 100, 3), dtype=np.uint8)
    encoded, buffer = cv2.imencode(".jpg", image)
    assert encoded

    with pytest.raises(RuntimeError, match="must return two class probabilities"):
        service.analyze(buffer.tobytes())


def test_three_class_model_maps_partial_masks_to_incorrect_mask():
    service = DetectionService(model_path="C:/missing-model.keras")
    service.model = _ThreeClassModel()
    service.face_detector = _OneFaceDetector()
    image = np.zeros((100, 100, 3), dtype=np.uint8)
    encoded, buffer = cv2.imencode(".jpg", image)
    assert encoded

    result = service.analyze(buffer.tobytes())

    assert result["detections"][0]["label"] == "INCORRECT MASK"
    assert result["detections"][0]["confidence"] == pytest.approx(0.7)
    assert result["masked_faces"] == 0
    assert result["unmasked_faces"] == 0
    assert result["incorrectly_worn_faces"] == 1


def test_three_class_model_preserves_mask_and_no_mask_predictions():
    service = DetectionService(model_path="C:/missing-model.keras")
    service.model = _MultipleThreeClassModel()
    service.face_detector = _TwoFaceDetector()
    image = np.zeros((100, 120, 3), dtype=np.uint8)
    encoded, buffer = cv2.imencode(".jpg", image)
    assert encoded

    result = service.analyze(buffer.tobytes())

    assert [face["label"] for face in result["detections"]] == ["MASK", "NO MASK"]
    assert result["masked_faces"] == 1
    assert result["unmasked_faces"] == 1
    assert result["incorrectly_worn_faces"] == 0


def test_yunet_input_size_tracks_uploaded_frame_dimensions():
    service = DetectionService(model_path="C:/missing-model.keras")
    service.model = _ThreeClassModel()
    detector = _OneFaceDetector()
    service.face_detector = detector
    image = np.zeros((80, 120, 3), dtype=np.uint8)
    encoded, buffer = cv2.imencode(".jpg", image)
    assert encoded

    service.analyze(buffer.tobytes())

    assert detector.input_size == (120, 80)


class _WrongOutputModel:
    def predict(self, _batch, verbose=0):
        return np.ones((1, 1), dtype=np.float32)


class _ThreeClassModel:
    input_shape = (None, 160, 160, 3)

    def predict(self, batch, verbose=0):
        assert batch.shape == (1, 160, 160, 3)
        return np.array([[0.7, 0.2, 0.1]], dtype=np.float32)


class _OneFaceDetector:
    input_size = None

    def setInputSize(self, size):
        self.input_size = size

    def detect(self, _image):
        return 1, np.array([[10, 10, 60, 60]], dtype=np.float32)


class _TwoFaceDetector(_OneFaceDetector):
    def detect(self, _image):
        return 1, np.array([[10, 10, 40, 40], [65, 10, 40, 40]], dtype=np.float32)


class _MultipleThreeClassModel:
    input_shape = (None, 160, 160, 3)

    def predict(self, batch, verbose=0):
        assert batch.shape == (2, 160, 160, 3)
        return np.array([[0.05, 0.9, 0.05], [0.05, 0.05, 0.9]], dtype=np.float32)
