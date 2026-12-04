import { useCallback, useEffect, useRef, useState } from "react";
import axios from "axios";
import { NavLink, useLocation } from "react-router-dom";
import ImageDetection from "./pages/ImageDetection.jsx";

const API_URL =
  import.meta.env.VITE_API_URL ||
  (import.meta.env.PROD
    ? "https://maskwatch-api.onrender.com"
    : "http://localhost:8000");
const FRAME_INTERVAL_MS = 700;
const MAX_FRAME_WIDTH = 640;
const LABEL_PRESENTATION = {
  MASK: { color: "#16a36a", text: "With mask", className: "mask" },
  "NO MASK": { color: "#ef5555", text: "Without mask", className: "no-mask" },
  "INCORRECT MASK": {
    color: "#ed941f",
    text: "Incorrect mask",
    className: "incorrect-mask",
  },
};

function getErrorMessage(error) {
  const detail = error.response?.data?.detail;
  if (typeof detail === "string") return detail;
  if (error.code === "ERR_NETWORK") {
    return "Could not reach the detection service. Check that the backend is running.";
  }
  return "The frame could not be processed. Please try again.";
}

function App() {
  const location = useLocation();
  const videoRef = useRef(null);
  const overlayRef = useRef(null);
  const streamRef = useRef(null);
  const timerRef = useRef(null);
  const inFlightRef = useRef(false);
  const [cameraActive, setCameraActive] = useState(false);
  const [cameraBusy, setCameraBusy] = useState(false);
  const [detections, setDetections] = useState([]);
  const [counts, setCounts] = useState({
    total: 0,
    masked: 0,
    unmasked: 0,
    incorrectlyWorn: 0,
  });
  const [errorMessage, setErrorMessage] = useState("");
  const [serviceStatus, setServiceStatus] = useState("checking");
  const [lastUpdated, setLastUpdated] = useState(null);
  const cameraUnavailable =
    serviceStatus === "checking" || serviceStatus === "model-missing";

  useEffect(() => {
    let active = true;
    axios
      .get(`${API_URL}/api/health`)
      .then(({ data }) => {
        if (active) setServiceStatus(data.model_ready ? "ready" : "model-missing");
      })
      .catch(() => {
        if (active) setServiceStatus("offline");
      });
    return () => {
      active = false;
    };
  }, []);

  const drawDetections = useCallback(() => {
    const video = videoRef.current;
    const canvas = overlayRef.current;
    if (!video || !canvas || !video.videoWidth || !video.videoHeight) return;

    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    const context = canvas.getContext("2d");
    context.clearRect(0, 0, canvas.width, canvas.height);

    detections.forEach((face) => {
      const x = (face.box.x / face.image_width) * canvas.width;
      const y = (face.box.y / face.image_height) * canvas.height;
      const width = (face.box.width / face.image_width) * canvas.width;
      const height = (face.box.height / face.image_height) * canvas.height;
      const { color } = LABEL_PRESENTATION[face.label];

      context.lineWidth = Math.max(3, canvas.width / 400);
      context.strokeStyle = color;
      context.strokeRect(x, y, width, height);

      const caption = `${face.label} ${(face.confidence * 100).toFixed(1)}%`;
      context.font = `600 ${Math.max(14, canvas.width / 55)}px Inter, sans-serif`;
      const textWidth = context.measureText(caption).width;
      const captionHeight = Math.max(26, canvas.width / 32);
      const captionY = Math.max(captionHeight, y);
      context.fillStyle = color;
      context.fillRect(x, captionY - captionHeight, textWidth + 16, captionHeight);
      context.fillStyle = "#ffffff";
      context.fillText(caption, x + 8, captionY - captionHeight / 3);
    });
  }, [detections]);

  useEffect(() => {
    drawDetections();
  }, [drawDetections]);

  const stopCamera = useCallback(() => {
    if (timerRef.current) {
      window.clearTimeout(timerRef.current);
      timerRef.current = null;
    }
    if (streamRef.current) {
      streamRef.current.getTracks().forEach((track) => track.stop());
      streamRef.current = null;
    }
    if (videoRef.current) videoRef.current.srcObject = null;
    setCameraActive(false);
  }, []);

  useEffect(() => {
    if (location.pathname === "/image") stopCamera();
  }, [location.pathname, stopCamera]);

  useEffect(() => () => stopCamera(), [stopCamera]);

  const analyzeFrame = useCallback(async () => {
    const video = videoRef.current;
    if (!video || video.readyState < HTMLMediaElement.HAVE_CURRENT_DATA || inFlightRef.current) {
      timerRef.current = window.setTimeout(analyzeFrame, FRAME_INTERVAL_MS);
      return;
    }

    inFlightRef.current = true;
    try {
      const scale = Math.min(1, MAX_FRAME_WIDTH / video.videoWidth);
      const width = Math.round(video.videoWidth * scale);
      const height = Math.round(video.videoHeight * scale);
      const frame = document.createElement("canvas");
      frame.width = width;
      frame.height = height;
      frame.getContext("2d").drawImage(video, 0, 0, width, height);

      const blob = await new Promise((resolve) => frame.toBlob(resolve, "image/jpeg", 0.82));
      if (!blob) throw new Error("Unable to capture a camera frame.");
      const body = new FormData();
      body.append("file", blob, "webcam-frame.jpg");
      const { data } = await axios.post(`${API_URL}/api/detections/frame`, body);
      setDetections(data.detections);
      setCounts({
        total: data.total_faces,
        masked: data.masked_faces,
        unmasked: data.unmasked_faces,
        incorrectlyWorn: data.incorrectly_worn_faces,
      });
      setLastUpdated(new Date());
      setErrorMessage("");
    } catch (error) {
      if (error.response?.status === 503) {
        setServiceStatus("model-missing");
        setErrorMessage("");
        stopCamera();
        return;
      }
      setErrorMessage(getErrorMessage(error));
    } finally {
      inFlightRef.current = false;
    }

    if (streamRef.current) timerRef.current = window.setTimeout(analyzeFrame, FRAME_INTERVAL_MS);
  }, [stopCamera]);

  const startCamera = async () => {
    setErrorMessage("");
    setCameraBusy(true);
    try {
      if (!navigator.mediaDevices?.getUserMedia) {
        throw new Error("Camera access requires a secure context (HTTPS or localhost).");
      }
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: false,
        video: { facingMode: "user", width: { ideal: 1280 }, height: { ideal: 720 } },
      });
      streamRef.current = stream;
      videoRef.current.srcObject = stream;
      await videoRef.current.play();
      setCameraActive(true);
      timerRef.current = window.setTimeout(analyzeFrame, 0);
    } catch (error) {
      setErrorMessage(error.message || "Camera access was denied or unavailable.");
      stopCamera();
    } finally {
      setCameraBusy(false);
    }
  };

  const statusText = {
    checking: "Checking service",
    ready: "AI model ready",
    "model-missing": "Model required",
    offline: "Service offline",
  }[serviceStatus];

  return (
    <main className="app-shell">
      <header className="topbar">
        <a className="brand" href="/" aria-label="MaskWatch home">
          <span className="brand-mark" aria-hidden="true">M</span>
          <span>mask<span className="brand-accent">watch</span></span>
        </a>
        <nav className="main-nav" aria-label="Detection pages">
          <NavLink
            className={({ isActive }) => `nav-link${isActive ? " active" : ""}`}
            to="/"
            end
          >
            Live camera
          </NavLink>
          <NavLink
            className={({ isActive }) => `nav-link${isActive ? " active" : ""}`}
            to="/image"
          >
            Image upload
          </NavLink>
        </nav>
        <div className={`service-pill ${serviceStatus}`}>
          <span className="status-dot" />
          {statusText}
        </div>
      </header>

      {location.pathname === "/image" ? (
        <ImageDetection />
      ) : (
      <section className="page-content">
        <div className="intro">
          <div>
            <p className="eyebrow">SAFETY MONITORING</p>
            <h1>Live detection</h1>
            <p className="subtitle">Real-time face mask monitoring from your camera.</p>
          </div>
          <div className="camera-actions">
            {!cameraActive ? (
              <button
                className="button button-primary"
                onClick={startCamera}
                disabled={cameraBusy || cameraUnavailable}
              >
                <span className="camera-icon" aria-hidden="true">◉</span>
                {cameraBusy
                  ? "Connecting…"
                  : serviceStatus === "checking"
                    ? "Checking service…"
                    : serviceStatus === "model-missing"
                      ? "Model required"
                      : "Start camera"}
              </button>
            ) : (
              <button className="button button-stop" onClick={stopCamera}>
                <span className="stop-icon" aria-hidden="true" />
                Stop camera
              </button>
            )}
          </div>
        </div>

        {serviceStatus === "model-missing" && (
          <div className="setup-notice" role="status">
            <strong>Detection model not configured.</strong>
            <span>
              Add a trained Keras model at <code>ml/saved_model/mask_classifier.keras</code>,
              or set <code>MASK_MODEL_PATH</code> in <code>.env</code>, then restart the backend.
            </span>
          </div>
        )}

        {errorMessage && (
          <div className="error-banner" role="alert">
            <span className="error-symbol">!</span>
            <span>{errorMessage}</span>
            <button aria-label="Dismiss error" onClick={() => setErrorMessage("")}>×</button>
          </div>
        )}

        <div className="monitor-grid">
          <section className="camera-panel panel">
            <div className="panel-heading">
              <div>
                <h2>Camera feed</h2>
                <p>{cameraActive ? "Analyzing live frames" : "Camera is currently off"}</p>
              </div>
              <span className={`live-badge ${cameraActive ? "is-live" : ""}`}>
                <span />{cameraActive ? "LIVE" : "STANDBY"}
              </span>
            </div>
            <div className={`video-stage ${cameraActive ? "active" : ""}`}>
              <video ref={videoRef} className="camera-video" muted playsInline />
              <canvas ref={overlayRef} className="detection-overlay" />
              {!cameraActive && (
                <div className="camera-placeholder">
                  <div className="placeholder-icon" aria-hidden="true">◉</div>
                  <strong>Your camera preview will appear here</strong>
                  <span>Select “Start camera” to begin monitoring.</span>
                </div>
              )}
              {cameraActive && counts.total === 0 && (
                <div className="scan-hint">Looking for faces…</div>
              )}
            </div>
            <div className="feed-footer">
              <span><span className={`record-dot ${cameraActive ? "recording" : ""}`} />{cameraActive ? "Camera active" : "No active camera"}</span>
              <span>{lastUpdated ? `Updated ${lastUpdated.toLocaleTimeString()}` : "Waiting for first frame"}</span>
            </div>
          </section>

          <section className="summary-panel panel">
            <div className="panel-heading summary-heading">
              <div>
                <h2>Detection summary</h2>
                <p>Current camera frame</p>
              </div>
              <span className="summary-icon" aria-hidden="true">⌁</span>
            </div>
            <div className="total-card">
              <span className="metric-label">Total faces detected</span>
              <strong>{counts.total}</strong>
              <span className="metric-caption">In the latest analyzed frame</span>
            </div>
            <div className="count-cards">
              <div className="count-card masked">
                <span className="count-indicator" />
                <span className="metric-label">Mask</span>
                <strong>{counts.masked}</strong>
                <span className="metric-caption">Correctly worn</span>
              </div>
              <div className="count-card unmasked">
                <span className="count-indicator" />
                <span className="metric-label">No mask</span>
                <strong>{counts.unmasked}</strong>
                <span className="metric-caption">Not wearing one</span>
              </div>
              <div className="count-card incorrect">
                <span className="count-indicator" />
                <span className="metric-label">Incorrect</span>
                <strong>{counts.incorrectlyWorn}</strong>
                <span className="metric-caption">Worn incorrectly</span>
              </div>
            </div>
            <div className="legend-note">
              <span className="legend-box mask-box" /> Mask
              <span className="legend-box no-mask-box" /> No mask
              <span className="legend-box incorrect-box" /> Incorrect
              <span className="legend-caption">Confidence shown on each box</span>
            </div>
          </section>
        </div>

        <section className="results-panel panel">
          <div className="panel-heading">
            <div>
              <h2>Face predictions</h2>
              <p>Labels and confidence for the latest frame</p>
            </div>
            <span className="results-count">{detections.length} {detections.length === 1 ? "face" : "faces"}</span>
          </div>
          {detections.length ? (
            <div className="prediction-list">
              {detections.map((face, index) => (
                <div className="prediction-row" key={`${face.box.x}-${face.box.y}-${index}`}>
                  <span className={`prediction-status ${LABEL_PRESENTATION[face.label].className}`} />
                  <span className="prediction-name">Face {index + 1}</span>
                  <span className={`prediction-label ${LABEL_PRESENTATION[face.label].className}`}>
                    {LABEL_PRESENTATION[face.label].text}
                  </span>
                  <div className="confidence-track" aria-label={`${(face.confidence * 100).toFixed(1)}% confidence`}>
                    <span
                      style={{
                        width: `${Math.min(100, face.confidence * 100)}%`,
                        backgroundColor: LABEL_PRESENTATION[face.label].color,
                      }}
                    />
                  </div>
                  <strong className="confidence-value">{(face.confidence * 100).toFixed(1)}%</strong>
                </div>
              ))}
            </div>
          ) : (
            <div className="empty-state">
              <span className="empty-state-icon">⌕</span>
              <strong>{cameraActive ? "No faces detected yet" : "No predictions yet"}</strong>
              <span>{cameraActive ? "Position faces within the camera view." : "Start the camera to see live face predictions."}</span>
            </div>
          )}
        </section>

        <p className="privacy-note">
          <span aria-hidden="true">●</span> Camera frames are processed for detection and are not stored.
        </p>
      </section>
      )}
    </main>
  );
}

export default App;
