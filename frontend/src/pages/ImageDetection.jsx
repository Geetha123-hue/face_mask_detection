import { useEffect, useRef, useState } from "react";
import axios from "axios";

const API_URL =
  import.meta.env.VITE_API_URL ||
  (import.meta.env.PROD
    ? "https://maskwatch-api.onrender.com"
    : "http://localhost:8000");
const MAX_FILE_BYTES = 10 * 1024 * 1024;
const ACCEPTED_TYPES = new Set(["image/jpeg", "image/png"]);
const ACCEPTED_EXTENSIONS = new Set([".jpg", ".jpeg", ".png"]);
const LABEL_PRESENTATION = {
  MASK: { color: "#16a36a", text: "With mask", className: "mask" },
  "NO MASK": { color: "#ef5555", text: "Without mask", className: "no-mask" },
  "INCORRECT MASK": {
    color: "#ed941f",
    text: "Incorrect mask",
    className: "incorrect-mask",
  },
};

function ImageDetection() {
  const inputRef = useRef(null);
  const [file, setFile] = useState(null);
  const [previewUrl, setPreviewUrl] = useState("");
  const [result, setResult] = useState(null);
  const [errorMessage, setErrorMessage] = useState("");
  const [isAnalyzing, setIsAnalyzing] = useState(false);

  useEffect(() => {
    if (!file) {
      setPreviewUrl("");
      return undefined;
    }

    const url = URL.createObjectURL(file);
    setPreviewUrl(url);
    return () => URL.revokeObjectURL(url);
  }, [file]);

  const selectFile = (selectedFile) => {
    setResult(null);
    setErrorMessage("");
    if (!selectedFile) return;

    const extension = `.${selectedFile.name.split(".").pop().toLowerCase()}`;
    if (
      !ACCEPTED_EXTENSIONS.has(extension) ||
      (selectedFile.type && !ACCEPTED_TYPES.has(selectedFile.type))
    ) {
      setFile(null);
      setErrorMessage("Choose a JPG, JPEG, or PNG image.");
      return;
    }
    if (selectedFile.size > MAX_FILE_BYTES) {
      setFile(null);
      setErrorMessage("The image must be 10 MB or smaller.");
      return;
    }
    if (selectedFile.size === 0) {
      setFile(null);
      setErrorMessage("The selected image is empty.");
      return;
    }
    setFile(selectedFile);
  };

  const analyzeImage = async () => {
    if (!file || isAnalyzing) return;

    setIsAnalyzing(true);
    setErrorMessage("");
    const body = new FormData();
    body.append("file", file);
    try {
      const { data } = await axios.post(`${API_URL}/api/detections/image`, body);
      setResult(data);
    } catch (error) {
      const detail = error.response?.data?.detail;
      if (typeof detail === "string") {
        setErrorMessage(detail);
      } else if (error.code === "ERR_NETWORK") {
        setErrorMessage("Could not reach the detection service. Check that the backend is running.");
      } else {
        setErrorMessage("The image could not be analyzed. Please try again.");
      }
    } finally {
      setIsAnalyzing(false);
    }
  };

  return (
    <section className="page-content image-page">
      <div className="intro">
        <div>
          <p className="eyebrow">IMAGE ANALYSIS</p>
          <h1>Upload an image</h1>
          <p className="subtitle">Detect and classify faces in a JPG, JPEG, or PNG image.</p>
        </div>
      </div>

      {errorMessage && (
        <div className="error-banner" role="alert">
          <span className="error-symbol">!</span>
          <span>{errorMessage}</span>
          <button aria-label="Dismiss error" onClick={() => setErrorMessage("")}>×</button>
        </div>
      )}

      <div className="image-workspace">
        <section className="image-upload-panel panel">
          <div className="panel-heading">
            <div>
              <h2>Select an image</h2>
              <p>JPG, JPEG, or PNG · Maximum 10 MB</p>
            </div>
          </div>
          <input
            ref={inputRef}
            className="visually-hidden"
            type="file"
            accept=".jpg,.jpeg,.png,image/jpeg,image/png"
            onChange={(event) => {
              selectFile(event.target.files?.[0]);
              event.target.value = "";
            }}
          />
          <button
            className="image-dropzone"
            type="button"
            onClick={() => inputRef.current?.click()}
            aria-label="Choose a JPG, JPEG, or PNG image"
          >
            <span className="upload-icon" aria-hidden="true">↑</span>
            <strong>{file ? file.name : "Choose an image to analyze"}</strong>
            <span>{file ? `${(file.size / (1024 * 1024)).toFixed(2)} MB` : "Select from your device"}</span>
          </button>
          <button
            className="button button-primary analyze-button"
            type="button"
            onClick={analyzeImage}
            disabled={!file || isAnalyzing}
          >
            {isAnalyzing ? "Analyzing image…" : "Analyze image"}
          </button>
          <p className="image-privacy-note">
            Images are processed for detection and are not saved by the application.
          </p>
        </section>

        <section className="image-preview-panel panel">
          <div className="panel-heading">
            <div>
              <h2>{result ? "Annotated result" : "Image preview"}</h2>
              <p>{result ? "Bounding boxes show label and confidence" : "Your selected image will appear here"}</p>
            </div>
            {result && (
              <span className="results-count">
                {result.total_faces} {result.total_faces === 1 ? "face" : "faces"}
              </span>
            )}
          </div>
          {previewUrl ? (
            <div className="image-preview">
              <img
                src={result?.annotated_image || previewUrl}
                alt={result ? "Image annotated with face detection results" : "Selected image preview"}
              />
            </div>
          ) : (
            <div className="image-empty-state">
              <span className="placeholder-icon" aria-hidden="true">▧</span>
              <strong>No image selected</strong>
              <span>Choose an image to preview it here.</span>
            </div>
          )}
        </section>
      </div>

      {result && (
        <>
          <section className="image-summary panel">
            <div className="panel-heading">
              <div>
                <h2>Detection summary</h2>
                <p>Results from this image only</p>
              </div>
            </div>
            <div className="image-summary-cards">
              <div className="image-summary-card total">
                <span className="metric-label">Total faces</span>
                <strong>{result.total_faces}</strong>
              </div>
              <div className="image-summary-card masked">
                <span className="metric-label">With mask</span>
                <strong>{result.masked_faces}</strong>
              </div>
              <div className="image-summary-card unmasked">
                <span className="metric-label">Without mask</span>
                <strong>{result.unmasked_faces}</strong>
              </div>
              <div className="image-summary-card incorrect">
                <span className="metric-label">Incorrectly worn</span>
                <strong>{result.incorrectly_worn_faces}</strong>
              </div>
            </div>
            {result.detections.length ? (
              <div className="prediction-list">
                {result.detections.map((face, index) => {
                  const presentation = LABEL_PRESENTATION[face.label];
                  return (
                    <div className="prediction-row" key={`${face.box.x}-${face.box.y}-${index}`}>
                      <span className={`prediction-status ${presentation.className}`} />
                      <span className="prediction-name">Face {index + 1}</span>
                      <span className={`prediction-label ${presentation.className}`}>
                        {presentation.text}
                      </span>
                      <div
                        className="confidence-track"
                        aria-label={`${(face.confidence * 100).toFixed(1)}% confidence`}
                      >
                        <span
                          style={{
                            width: `${Math.min(100, face.confidence * 100)}%`,
                            backgroundColor: presentation.color,
                          }}
                        />
                      </div>
                      <strong className="confidence-value">
                        {(face.confidence * 100).toFixed(1)}%
                      </strong>
                    </div>
                  );
                })}
              </div>
            ) : (
              <div className="empty-state image-no-faces">
                <strong>No faces detected</strong>
                <span>Try a clearer image with faces visible.</span>
              </div>
            )}
          </section>
          <p className="privacy-note">
            <span aria-hidden="true">●</span> Uploaded images are processed in memory only and are not stored.
          </p>
        </>
      )}
    </section>
  );
}

export default ImageDetection;
