import logging
import os
import threading
import base64
from pathlib import Path
from typing import Any

import cv2
import numpy as np

logger = logging.getLogger(__name__)
PROJECT_ROOT = Path(__file__).resolve().parents[3]
MAX_IMAGE_PIXELS = 16_000_000
FACE_SIZE = (224, 224)
TWO_CLASS_LABELS = ("MASK", "NO MASK")
THREE_CLASS_LABELS = ("MASK", "INCORRECT MASK", "NO MASK")
THREE_CLASS_ORDER = ("partial_mask", "with_mask", "without_mask")
DETECTOR_MODEL_PATH = (
    PROJECT_ROOT / "ml" / "saved_model" / "face_detection_yunet_2023mar.onnx"
)


class ModelUnavailableError(RuntimeError):
    pass


class DetectionService:
    def __init__(self, model_path: str | None = None) -> None:
        configured_path = model_path or os.getenv(
            "MASK_MODEL_PATH",
            str(PROJECT_ROOT / "ml" / "saved_model" / "mask_classifier.keras"),
        )
        self.model_path = Path(configured_path)
        if not self.model_path.is_absolute():
            self.model_path = (PROJECT_ROOT / self.model_path).resolve()

        if not DETECTOR_MODEL_PATH.is_file():
            raise RuntimeError(
                f"YuNet face detector model not found at {DETECTOR_MODEL_PATH}."
            )
        self.face_detector = cv2.FaceDetectorYN_create(
            str(DETECTOR_MODEL_PATH),
            "",
            (320, 320),
            0.6,
            0.3,
            5000,
        )
        self.detector_lock = threading.Lock()

        self.model: Any | None = None
        if self.model_path.is_file():
            from tensorflow.keras.models import load_model

            self.model = load_model(self.model_path, compile=False)
            logger.info("Loaded mask classifier from %s", self.model_path)
        else:
            logger.warning("Mask classifier not found at %s", self.model_path)

    @property
    def model_ready(self) -> bool:
        return self.model is not None

    def analyze(self, image_bytes: bytes) -> dict[str, Any]:
        if self.model is None:
            raise ModelUnavailableError(
                f"Mask classification model is not available at {self.model_path}. "
                "Train the model and configure MASK_MODEL_PATH."
            )

        encoded = np.frombuffer(image_bytes, dtype=np.uint8)
        image = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError("The uploaded frame is not a valid image.")

        image_height, image_width = image.shape[:2]
        if image_width * image_height > MAX_IMAGE_PIXELS:
            raise ValueError("Image dimensions exceed the 16-megapixel limit.")

        with self.detector_lock:
            self.face_detector.setInputSize((image_width, image_height))
            _, faces = self.face_detector.detect(image)

        face_crops = []
        face_boxes = []
        face_size = FACE_SIZE
        model_input_shape = getattr(self.model, "input_shape", None)
        if isinstance(model_input_shape, (tuple, list)) and len(model_input_shape) == 4:
            input_height, input_width = model_input_shape[1:3]
            if isinstance(input_height, int) and isinstance(input_width, int):
                face_size = (input_width, input_height)

        if faces is not None:
            for face in faces:
                x1 = max(0, int(np.floor(face[0])))
                y1 = max(0, int(np.floor(face[1])))
                x2 = min(image_width, int(np.ceil(face[0] + face[2])))
                y2 = min(image_height, int(np.ceil(face[1] + face[3])))
                if x2 <= x1 or y2 <= y1:
                    continue
                face_boxes.append((x1, y1, x2 - x1, y2 - y1))
                crop = image[y1:y2, x1:x2]
                crop = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
                crop = cv2.resize(crop, face_size, interpolation=cv2.INTER_AREA)
                face_crops.append(crop.astype(np.float32) / 255.0)

        results = []
        if face_crops:
            predictions = np.asarray(
                self.model.predict(np.stack(face_crops, axis=0), verbose=0)
            )
            if (
                predictions.ndim != 2
                or predictions.shape[0] != len(face_crops)
                or predictions.shape[1] not in (len(TWO_CLASS_LABELS), len(THREE_CLASS_ORDER))
            ):
                raise RuntimeError(
                    "The mask model must return two class probabilities "
                    "(MASK, NO MASK) or three probabilities "
                    f"{THREE_CLASS_ORDER}; got output shape {predictions.shape}."
                )
            if (
                not np.isfinite(predictions).all()
                or np.any(predictions < 0)
                or np.any(predictions > 1)
                or not np.allclose(predictions.sum(axis=1), 1.0, atol=1e-3)
            ):
                raise RuntimeError("The mask model must return normalized class probabilities.")
            if predictions.shape[1] == len(THREE_CLASS_ORDER):
                predictions = predictions[:, (1, 0, 2)]
                labels = THREE_CLASS_LABELS
            else:
                labels = TWO_CLASS_LABELS
            for (x, y, width, height), scores in zip(face_boxes, predictions):
                class_index = int(np.argmax(scores))
                results.append(
                    {
                        "label": labels[class_index],
                        "confidence": float(scores[class_index]),
                        "box": {
                            "x": x,
                            "y": y,
                            "width": width,
                            "height": height,
                        },
                        "image_width": image_width,
                        "image_height": image_height,
                    }
                )

        masked_faces = sum(item["label"] == "MASK" for item in results)
        unmasked_faces = sum(item["label"] == "NO MASK" for item in results)
        incorrectly_worn_faces = sum(
            item["label"] == "INCORRECT MASK" for item in results
        )
        return {
            "detections": results,
            "total_faces": len(results),
            "masked_faces": masked_faces,
            "unmasked_faces": unmasked_faces,
            "incorrectly_worn_faces": incorrectly_worn_faces,
            "image_width": image_width,
            "image_height": image_height,
        }

    @staticmethod
    def annotate(image_bytes: bytes, result: dict[str, Any]) -> str:
        encoded = np.frombuffer(image_bytes, dtype=np.uint8)
        image = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError("The uploaded image is not a valid image.")

        colors = {
            "MASK": (45, 154, 83),
            "NO MASK": (76, 76, 232),
            "INCORRECT MASK": (31, 148, 237),
        }
        for detection in result["detections"]:
            box = detection["box"]
            x, y = box["x"], box["y"]
            x2, y2 = x + box["width"], y + box["height"]
            color = colors[detection["label"]]
            cv2.rectangle(image, (x, y), (x2, y2), color, 3)

            caption = (
                f'{detection["label"]} '
                f'{detection["confidence"] * 100:.1f}%'
            )
            (text_width, text_height), baseline = cv2.getTextSize(
                caption, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2
            )
            caption_top = max(0, y - text_height - baseline - 8)
            cv2.rectangle(
                image,
                (x, caption_top),
                (x + text_width + 10, y),
                color,
                cv2.FILLED,
            )
            cv2.putText(
                image,
                caption,
                (x + 5, max(text_height, y - baseline - 4)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                2,
                cv2.LINE_AA,
            )

        success, annotated = cv2.imencode(
            ".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, 90]
        )
        if not success:
            raise RuntimeError("The annotated image could not be encoded.")
        return "data:image/jpeg;base64," + base64.b64encode(
            annotated.tobytes()
        ).decode("ascii")
