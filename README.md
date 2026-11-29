# MaskWatch — Live Face Mask Detection

This workspace currently implements **Module 1: real-time webcam detection**. The browser requests camera permission, streams preview locally, and sends resized JPEG frames to FastAPI for OpenCV YuNet face detection and CNN classification. Face boxes, MASK / NO MASK / INCORRECT MASK labels, confidence values, and current-frame counts are rendered in the UI.

The default classifier is included at `ml/saved_model/mask_classifier.keras`. Its three outputs are `partial_mask`, `with_mask`, and `without_mask`; the app maps these to INCORRECT MASK, MASK, and NO MASK respectively. YuNet is bundled at `ml/saved_model/face_detection_yunet_2023mar.onnx` and detects faces independently of the mask classifier.

## Requirements

- Python 3.10–3.12 and pip
- Node.js 20+ and npm
- A webcam; browser camera access requires `localhost` or HTTPS
- A compatible Keras classifier saved as `.keras` when using a custom model

## Run locally

1. The included model is used by default. To use another model, copy `.env.example` to `.env` and set `MASK_MODEL_PATH` to its path.
2. Start the API:

   ```powershell
   py -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r backend\requirements.txt
   $env:PYTHONPATH = (Get-Location).Path
   uvicorn backend.app.main:app --reload
   ```

3. In a second terminal, start the UI:

   ```powershell
   cd frontend
   npm install
   npm run dev
   ```

4. Open the Vite URL (normally `http://localhost:5173`) and choose **Start camera**. Allow camera access in the browser.

The bundled classifier accepts RGB `160x160` float images normalized to `[0, 1]` and returns probabilities in the order `partial_mask`, `with_mask`, `without_mask`. Two-class custom models may instead return `MASK`, `NO MASK` probabilities for RGB `224x224` crops. If the configured classifier file is missing, `/api/health` reports `model_ready: false`, camera analysis is disabled, and frame analysis returns HTTP 503.

The classifier is sourced from [vxkram/face-mask-detection](https://github.com/vxkram/face-mask-detection) under its MIT license; attribution is in `ml/saved_model/THIRD_PARTY_NOTICES.txt`. The YuNet detector is sourced from [OpenCV Zoo](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) under MIT; its license is in `ml/saved_model/YUNET_LICENSE.txt`. The classifier source project reports 97.6% validation accuracy; this result has not been independently evaluated in this application.

### Fine-tune with project data

The checked-in `ml/dataset` currently contains no training images. To fine-tune the classifier, add representative, correctly labeled images in these folders:

```text
ml/dataset/
  partial_mask/   # incorrectly worn: below the nose or chin
  with_mask/      # correctly covering nose and mouth
  without_mask/   # no mask
```

Use varied people, masks, camera angles, distances, and lighting, and keep the classes reasonably balanced. The training script requires at least two images per class, reserves 20% for validation, and applies horizontal flips, rotations, zoom, and brightness augmentation to the training set. Early stopping and learning-rate reduction are enabled to limit overfitting.

```powershell
$env:PYTHONPATH = (Get-Location).Path
py ml\train_classifier.py
$env:MASK_MODEL_PATH = "ml/saved_model/mask_classifier_finetuned.keras"
```

The new model is saved separately so the bundled classifier is not overwritten. Use a held-out test set and real webcam scenarios to evaluate the fine-tuned model; neither its accuracy nor field performance can be claimed before suitable data is supplied and evaluated.

## API

- `GET /api/health` — service/model readiness
- `POST /api/detections/frame` — multipart image frame; returns face boxes, labels, confidence, and per-frame counts (`masked_faces`, `unmasked_faces`, and `incorrectly_worn_faces`)

Frames are held in memory only for inference; there is no image or video persistence. Frame requests are limited to 10 MB and decoded images to 16 megapixels.

## Test and build

```powershell
$env:PYTHONPATH = (Get-Location).Path
py -m pytest tests
cd frontend
npm run build
```
