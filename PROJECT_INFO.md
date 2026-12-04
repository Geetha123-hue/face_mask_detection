# MaskWatch project guide

This guide explains what the application does, how its parts work together, which technologies it uses, and how to run and learn from the code.

## 1. Project overview

MaskWatch is a web application that detects faces in a live webcam feed or an uploaded image, then classifies each detected face as:

- **MASK** — a mask is worn correctly
- **INCORRECT MASK** — a mask appears to be worn incorrectly
- **NO MASK** — no mask is detected

The browser handles the user interface and camera access. A Python API receives image frames, detects faces, runs mask classification, and returns labels, confidence scores, and bounding boxes. Uploaded images and camera frames are processed in memory; the application does not save them.

## 2. Technologies

### Frontend

| Technology | Role |
| --- | --- |
| React 18 | Builds the interactive pages and reusable UI |
| React Router 6 | Navigates between live camera and image upload pages |
| Vite 6 | Frontend development server and production bundler |
| Axios | Sends health checks and image/frame requests to the API |
| CSS | Styles the current interface, including responsive layouts |
| Tailwind CSS and PostCSS | Configured in the project; the current UI primarily uses `frontend/src/styles.css` |
| Recharts | Listed as a dependency for charting; the current detection screens do not rely on it |

### Backend and machine learning

| Technology | Role |
| --- | --- |
| Python 3.10–3.12 | Backend and model-training language |
| FastAPI | Defines the HTTP API and validates/handles uploads |
| Uvicorn | Runs the FastAPI application |
| OpenCV | Decodes images, runs YuNet face detection, and annotates results |
| YuNet ONNX model | Finds face locations in each image |
| TensorFlow/Keras | Loads and runs the mask-classification model |
| NumPy | Converts and batches image data and model predictions |
| python-multipart | Parses multipart file uploads |
| python-dotenv | Loads configuration from `.env` |

### Additional dependencies

The requirements also include SQLAlchemy, PyMySQL, JWT and password-hashing libraries, Pydantic Settings, Pillow, scikit-learn, and Matplotlib. They support planned database, authentication, and model-development work, but database-backed history and authentication are not implemented in the current application.

Pytest and HTTPX are used for backend tests. npm scripts provide frontend development and production builds.

## 3. High-level architecture

```text
Browser (React)
  ├─ Live camera page ── captures/resizes webcam frames ─┐
  └─ Image upload page ── sends selected image ──────────┤
                                                         v
                                               FastAPI (Uvicorn)
                                                         |
                                                         v
                                           DetectionService (OpenCV)
                                              ├─ YuNet face detector
                                              └─ Keras mask classifier
                                                         |
                                                         v
Browser renders labels, confidence, counts, boxes,
and (for uploaded images) the annotated image
```

The backend initializes `DetectionService` when the FastAPI application starts. YuNet is loaded from `ml/saved_model/face_detection_yunet_2023mar.onnx`; the classifier defaults to `ml/saved_model/mask_classifier.keras`. `MASK_MODEL_PATH` can point to a different classifier.

## 4. Application workflows

### Live camera workflow

1. The frontend requests `GET /api/health` and displays whether the API and classifier are ready.
2. The user selects **Start camera** and grants browser camera permission.
3. The browser requests video with ideal dimensions of 1280×720. Camera access requires `localhost` or HTTPS.
4. About every 700 ms, the frontend scales the frame to at most 640 pixels wide, encodes it as JPEG, and posts it as multipart form data to `POST /api/detections/frame`.
5. The backend checks the request, decodes the image, and asks YuNet to find faces.
6. Each detected face is cropped, converted from OpenCV's BGR format to RGB, resized to the classifier's input size, and normalized to floating-point values in the range 0–1.
7. Keras predicts a class for each crop. The API returns labels, confidence, bounding boxes, image dimensions, and face counts.
8. The frontend draws detection boxes over the camera preview and updates the counts and prediction list. Frames are sent for analysis only while the camera is active.
9. Selecting **Stop camera**, navigating to image upload, or unmounting the application stops the camera tracks and frame timer.

### Image upload workflow

1. The user chooses a JPG, JPEG, or PNG image. The frontend checks its type and size (10 MB maximum).
2. The browser shows a local preview and sends the image to `POST /api/detections/image` when **Analyze image** is selected.
3. The API validates the filename extension, content type when supplied, file size, image decoding, and decoded dimensions.
4. The same face-detection and classification pipeline runs.
5. OpenCV draws a colored box and label/confidence caption for each face, encodes the result as JPEG, and returns it as a data URL.
6. The page displays the annotated image, detection totals, and per-face results. The uploaded file and result are not written to server storage.

## 5. Detection and classification details

### Face detection

- Uses OpenCV's YuNet face detector and the bundled ONNX model.
- The detector is initialized with a 320×320 input size, score threshold 0.6, non-maximum-suppression threshold 0.3, and top-K limit 5000.
- Its input size is updated to match each decoded image.
- Face coordinates are clipped to image boundaries before the face crop is extracted.

### Mask classification

The bundled three-class model was trained with these output classes:

| Model output class | Application label |
| --- | --- |
| `partial_mask` | `INCORRECT MASK` |
| `with_mask` | `MASK` |
| `without_mask` | `NO MASK` |

The bundled classifier expects RGB images at 160×160 with pixel values normalized to 0–1. The service uses the loaded model's declared input dimensions where available. Two-class custom models are also supported when they return probabilities in the order `MASK`, `NO MASK`.

The service checks that model predictions have a supported shape and contain finite, normalized probabilities. Confidence is the probability of the selected class. Counts are calculated from the per-face labels.

### Fine-tuning

`ml/train_classifier.py` fine-tunes the bundled three-class classifier using images organized under:

```text
ml/dataset/
  partial_mask/
  with_mask/
  without_mask/
```

The script requires at least two images per class, creates an 80/20 training/validation split, and applies random horizontal flips, rotations, zoom, and brightness changes during training. It uses early stopping and reduces the learning rate when validation loss plateaus. The output is saved separately so the bundled classifier is not overwritten.

The checked-in dataset currently has no training images. The reported 97.6% validation accuracy belongs to the source classifier project and has not been independently evaluated in this application; do not present it as a verified MaskWatch result.

## 6. API reference

All endpoints are under `/api`.

### `GET /api/health`

Reports application and classifier readiness:

```json
{
  "status": "ok",
  "model_ready": true
}
```

If the classifier file is missing, the API can still start, but `model_ready` is `false`; analysis requests then return HTTP 503.

### `POST /api/detections/frame`

Accepts a multipart form upload with a file field named `file`. Used by the live camera page. Returns detections and summary counts; it does not return an annotated image.

### `POST /api/detections/image`

Accepts a multipart upload with a file field named `file`. Supports JPG, JPEG, and PNG, and returns the same detections/counts plus an `annotated_image` JPEG data URL.

### Detection response fields

Both detection endpoints return the following result fields:

```json
{
  "detections": [
    {
      "label": "MASK",
      "confidence": 0.94,
      "box": { "x": 10, "y": 10, "width": 40, "height": 40 },
      "image_width": 640,
      "image_height": 480
    }
  ],
  "total_faces": 1,
  "masked_faces": 1,
  "unmasked_faces": 0,
  "incorrectly_worn_faces": 0,
  "image_width": 640,
  "image_height": 480
}
```

The dimensions and box coordinates are in pixels in the decoded image. An image with no detected faces returns an empty `detections` array and zero counts.

### Validation and error responses

- HTTP 400: empty or invalid image
- HTTP 413: upload exceeds 10 MB
- HTTP 415: unsupported file type or mismatched image filename/content type
- HTTP 503: classifier is unavailable
- HTTP 500: unexpected analysis/annotation failure
- Decoded images are limited to 16 megapixels

## 7. Configuration

Copy `.env.example` to `.env` in the project root. Key settings:

| Setting | Purpose |
| --- | --- |
| `MASK_MODEL_PATH` | Classifier path; absolute or relative to the project root |
| `CORS_ORIGINS` | Comma-separated browser origins permitted by the API; deployment URLs for this project's Vercel app are also permitted |
| `VITE_API_URL` | API base URL used by the frontend |
| `LOG_LEVEL` | Backend logging level |
| `DATABASE_URL` | Placeholder for planned MySQL-backed features |
| `JWT_SECRET_KEY` | Placeholder for planned authentication; replace with a secure value before any deployment |
| `JWT_ACCESS_TOKEN_EXPIRE_MINUTES` | Planned access-token lifetime |

The current detection application does not use a database or authentication. Never commit real credentials or secret keys.

## 8. Project layout

```text
backend/
  app/
    main.py                 FastAPI setup, health check, and detection endpoints
    services/
      detection.py          YuNet, classifier inference, and image annotation
  requirements.txt          Python dependencies
frontend/
  src/
    App.jsx                 Main shell and live-camera workflow
    main.jsx                React entry point and router setup
    pages/
      ImageDetection.jsx    Image selection, analysis, and results
    styles.css              Current application styles and responsive rules
  package.json              Frontend dependencies and scripts
  vite.config.js            Vite configuration
ml/
  saved_model/
    face_detection_yunet_2023mar.onnx
    mask_classifier.keras
  train_classifier.py       Optional classifier fine-tuning script
tests/
  test_api.py               API behavior and upload validation tests
  test_detection.py         Detection preprocessing and class mapping tests
.env.example                Example configuration values
README.md                   Setup, usage, API, and model notes
```

The folders for database models/routes, authentication, and additional frontend modules are currently scaffolding for later development.

## 9. Run locally on Windows

Requirements: Python 3.10–3.12, pip, Node.js 20+, and npm. A webcam is needed for live detection. A local `.venv` and `frontend/node_modules` may already exist in your working copy; otherwise install the dependencies below.

1. From the project root, copy the example configuration if you need local settings:

   ```powershell
   Copy-Item .env.example .env
   ```

2. Start the backend in one terminal:

   ```powershell
   .\.venv\Scripts\Activate.ps1
   $env:PYTHONPATH = (Get-Location).Path
   uvicorn backend.app.main:app --reload
   ```

   If creating a fresh environment, first run `py -m venv .venv` and `pip install -r backend\requirements.txt`.

3. Start the frontend in a second terminal:

   ```powershell
   Set-Location frontend
   npm install
   npm run dev
   ```

4. Open the Vite URL printed in the terminal (normally `http://localhost:5173`). The API normally runs at `http://localhost:8000`.

## 10. Tests and production build

From the project root:

```powershell
$env:PYTHONPATH = (Get-Location).Path
py -m pytest tests
```

Build the frontend:

```powershell
Set-Location frontend
npm run build
```

The backend tests cover endpoint readiness, supported uploads, file/type/size validation, output annotation, model output shape, label mapping, and detector input dimensions.

## 11. Current scope and learning roadmap

### Implemented now

- Live webcam face detection and mask classification
- JPG/JPEG/PNG image upload, annotated preview, and per-image summary
- Health/readiness status
- Upload validation and in-memory image processing
- Model fine-tuning script, pending a labeled dataset

### Planned, not implemented in the current app

- User accounts and authentication
- Database persistence and detection history
- Video-file processing
- Dashboards, alerts, and analytics

### Suggested study order

1. **React basics:** components, props/state, effects, and event handlers in `frontend/src/App.jsx` and `frontend/src/pages/ImageDetection.jsx`.
2. **HTTP and multipart uploads:** follow the Axios requests in the frontend and the FastAPI routes in `backend/app/main.py`.
3. **Image processing:** study decoding, RGB/BGR conversion, resizing, and bounding boxes in `backend/app/services/detection.py`.
4. **Machine learning inference:** trace classifier loading, batched `predict`, class mapping, and confidence calculation.
5. **Model training:** review dataset validation, augmentation, validation split, callbacks, and model saving in `ml/train_classifier.py`.
6. **Testing:** compare API and model edge cases in `tests/`.

## 12. Model attribution and limitations

The mask classifier is derived from `vxkram/face-mask-detection` under the MIT license; attribution is in `ml/saved_model/THIRD_PARTY_NOTICES.txt`. YuNet is sourced from OpenCV Zoo under the MIT license; see `ml/saved_model/YUNET_LICENSE.txt`.

This is a computer-vision demonstration, not a medical or safety certification system. Predictions can be wrong due to lighting, pose, occlusion, image quality, model training data, and differences between the model's training images and real-world inputs. Evaluate the model with representative, held-out data before relying on its results.
