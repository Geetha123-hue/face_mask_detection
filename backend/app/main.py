import logging
import os
from contextlib import asynccontextmanager
from pathlib import Path
from pathlib import PurePath

from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from starlette.concurrency import run_in_threadpool

from .services.detection import DetectionService, ModelUnavailableError

load_dotenv(Path(__file__).resolve().parents[2] / ".env")
logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"))
logger = logging.getLogger(__name__)
MAX_UPLOAD_BYTES = 10 * 1024 * 1024
IMAGE_CONTENT_TYPES = {
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
}
detection_service: DetectionService | None = None


@asynccontextmanager
async def lifespan(_: FastAPI):
    global detection_service
    detection_service = DetectionService()
    yield


app = FastAPI(title="MaskWatch Live Detection API", version="0.1.0", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=os.getenv(
        "CORS_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173"
    ).split(","),
    allow_origin_regex=r"^https://face-mask-detection1-[a-z0-9-]+(?:-geetha-123)?\.vercel\.app$",
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


@app.get("/api/health")
def health() -> dict[str, bool | str]:
    ready = detection_service is not None and detection_service.model_ready
    return {"status": "ok", "model_ready": ready}


@app.post("/api/detections/frame")
async def analyze_frame(file: UploadFile = File(...)) -> dict:
    if file.content_type and not file.content_type.startswith("image/"):
        raise HTTPException(status_code=415, detail="Upload a JPEG or PNG camera frame.")
    image_bytes = await file.read(MAX_UPLOAD_BYTES + 1)
    if not image_bytes:
        raise HTTPException(status_code=400, detail="The uploaded frame is empty.")
    if len(image_bytes) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="Frame exceeds the 10 MB upload limit.")
    if detection_service is None:
        raise HTTPException(status_code=503, detail="Detection service is not initialized.")
    try:
        return await run_in_threadpool(detection_service.analyze, image_bytes)
    except ModelUnavailableError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    except Exception as error:
        logger.exception("Unexpected error while analyzing webcam frame")
        raise HTTPException(status_code=500, detail="Frame analysis failed.") from error


@app.post("/api/detections/image")
async def analyze_image(file: UploadFile = File(...)) -> dict:
    extension = PurePath(file.filename or "").suffix.lower()
    expected_content_type = IMAGE_CONTENT_TYPES.get(extension)
    if expected_content_type is None:
        raise HTTPException(
            status_code=415, detail="Upload a JPG, JPEG, or PNG image."
        )
    if file.content_type:
        content_type = file.content_type.split(";", 1)[0].strip().lower()
        if content_type not in (expected_content_type, "application/octet-stream"):
            raise HTTPException(
                status_code=415,
                detail="The file extension and image content type do not match.",
            )

    image_bytes = await file.read(MAX_UPLOAD_BYTES + 1)
    if not image_bytes:
        raise HTTPException(status_code=400, detail="The uploaded image is empty.")
    if len(image_bytes) > MAX_UPLOAD_BYTES:
        raise HTTPException(
            status_code=413, detail="Image exceeds the 10 MB upload limit."
        )
    if detection_service is None:
        raise HTTPException(status_code=503, detail="Detection service is not initialized.")
    try:
        result = await run_in_threadpool(detection_service.analyze, image_bytes)
        result["annotated_image"] = await run_in_threadpool(
            detection_service.annotate, image_bytes, result
        )
        return result
    except ModelUnavailableError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error
    except ValueError as error:
        raise HTTPException(status_code=400, detail=str(error)) from error
    except Exception as error:
        logger.exception("Unexpected error while analyzing uploaded image")
        raise HTTPException(status_code=500, detail="Image analysis failed.") from error
