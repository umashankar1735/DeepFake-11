from __future__ import annotations

import os
import tempfile
from pathlib import Path

import cv2
import joblib
import numpy as np
from PIL import Image

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
FP16_RESNET_PATH = MODELS_DIR / "deepfake_resnet18_fp16.pth"
ROOT_RESNET_PATH = BASE_DIR / "deepfake_model.pth"
FORENSIC_GB_PATH = MODELS_DIR / "forensic_gb.joblib"

_FACE_CASCADE = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

_RESNET_CACHE = None
_FORENSIC_CACHE = None


def _load_resnet():
    global _RESNET_CACHE
    if _RESNET_CACHE is not None:
        return _RESNET_CACHE

    ckpt_path = FP16_RESNET_PATH if FP16_RESNET_PATH.exists() else (
        ROOT_RESNET_PATH if ROOT_RESNET_PATH.exists() else None
    )
    if ckpt_path is None:
        return None

    try:
        import torch
        import torch.nn as nn
        from torchvision import models

        model = models.resnet18(weights=None)
        model.fc = nn.Linear(model.fc.in_features, 2)
        state = torch.load(ckpt_path, map_location=torch.device("cpu"))
        state = {k: (v.float() if hasattr(v, "float") else v) for k, v in state.items()}
        model.load_state_dict(state)
        model.eval()
        _RESNET_CACHE = model
        return model
    except Exception:
        return None


def _load_forensic_gb():
    global _FORENSIC_CACHE
    if _FORENSIC_CACHE is not None:
        return _FORENSIC_CACHE
    if not FORENSIC_GB_PATH.exists():
        return None
    try:
        _FORENSIC_CACHE = joblib.load(FORENSIC_GB_PATH)
        return _FORENSIC_CACHE
    except Exception:
        return None


def get_engine_status() -> dict:
    resnet_ok = _load_resnet() is not None
    forensic_ok = _load_forensic_gb() is not None
    if resnet_ok and forensic_ok:
        label = "ResNet-18 + Forensic Spectral/ELA Ensemble"
    elif resnet_ok:
        label = "ResNet-18 Deep Classifier"
    elif forensic_ok:
        label = "Forensic Spectral/ELA Classifier"
    else:
        label = "Heuristic Forensic Fallback"
    return {
        "resnet_loaded": resnet_ok,
        "forensic_loaded": forensic_ok,
        "engine_label": label,
    }


def detect_largest_face(img_bgr: np.ndarray):
    """Locate the primary face bounding box via Haar Cascade; fallback to center crop."""
    h_img, w_img = img_bgr.shape[:2]
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    faces = _FACE_CASCADE.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4, minSize=(40, 40))

    annotated = img_bgr.copy()
    if len(faces) > 0:
        x, y, w, h = max(faces, key=lambda b: int(b[2]) * int(b[3]))
        pad = int(0.18 * max(w, h))
        x0, y0 = max(0, x - pad), max(0, y - pad)
        x1, y1 = min(w_img, x + w + pad), min(h_img, y + h + pad)
        roi = img_bgr[y0:y1, x0:x1]
        cv2.rectangle(annotated, (x, y), (x + w, y + h), (16, 185, 129), max(2, w_img // 320))
        face_found = True
        bbox = (int(x), int(y), int(w), int(h))
    else:
        y0, y1 = h_img // 6, (5 * h_img) // 6
        x0, x1 = w_img // 6, (5 * w_img) // 6
        roi = img_bgr[y0:y1, x0:x1]
        if roi.size == 0:
            roi = img_bgr
        face_found = False
        bbox = None

    return roi, bbox, face_found, annotated


def _extract_forensic_features(roi_128: np.ndarray) -> tuple[np.ndarray, dict, np.ndarray, np.ndarray]:
    rg = cv2.cvtColor(roi_128, cv2.COLOR_BGR2GRAY).astype(np.float32)
    lap = cv2.Laplacian(rg, cv2.CV_32F)
    inner = lap[24:104, 24:104]

    fft_mag = np.log1p(np.abs(np.fft.fftshift(np.fft.fft2(rg))))
    yy, xx = np.ogrid[:128, :128]
    dist = np.sqrt((xx - 64) ** 2 + (yy - 64) ** 2)
    bands = [float(fft_mag[(dist >= r0) & (dist < r1)].mean()) for r0, r1 in [(2, 10), (10, 24), (24, 44), (44, 64)]]

    _, enc = cv2.imencode(".jpg", roi_128, [cv2.IMWRITE_JPEG_QUALITY, 85])
    recomp = cv2.imdecode(enc, cv2.IMREAD_COLOR)
    ela_diff = np.abs(roi_128.astype(np.float32) - recomp.astype(np.float32))
    ycrcb = cv2.cvtColor(roi_128, cv2.COLOR_BGR2YCrCb).astype(np.float32)

    vec = np.array([
        float(lap.var()),
        float(inner.var()),
        float(np.abs(lap).mean()),
        float(ela_diff.mean()),
        float(ela_diff.std()),
        float(ela_diff[:, :, 2].mean()),
        *bands,
        *[float(ycrcb[:, :, c].std()) for c in range(3)],
        *[float(roi_128[:, :, c].std()) for c in range(3)],
    ], dtype=np.float32)

    # Generate visual ELA & FFT maps (RGB uint8)
    ela_vis = np.clip(ela_diff * 12.0, 0, 255).astype(np.uint8)
    ela_heat = cv2.cvtColor(cv2.applyColorMap(cv2.cvtColor(ela_vis, cv2.COLOR_BGR2GRAY), cv2.COLORMAP_INFERNO), cv2.COLOR_BGR2RGB)

    fft_norm = cv2.normalize(fft_mag, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    fft_heat = cv2.cvtColor(cv2.applyColorMap(fft_norm, cv2.COLORMAP_VIRIDIS), cv2.COLOR_BGR2RGB)

    metrics = {
        "laplacian_var": round(float(lap.var()), 2),
        "ela_mean": round(float(ela_diff.mean()), 2),
        "high_freq_energy": round(float(bands[-1]), 3),
    }
    return vec, metrics, ela_heat, fft_heat


def _predict_resnet_prob(roi_128_bgr: np.ndarray) -> float | None:
    model = _load_resnet()
    if model is None:
        return None
    try:
        import torch
        rgb = cv2.cvtColor(roi_128_bgr, cv2.COLOR_BGR2RGB)
        arr = np.transpose(rgb.astype(np.float32) / 255.0, (2, 0, 1))
        tensor = torch.from_numpy(arr).unsqueeze(0)
        with torch.no_grad():
            logits = model(tensor)
            probs = torch.softmax(logits, dim=1)[0]
            return float(probs[1].item())
    except Exception:
        return None


def analyze_image_bgr(img_bgr: np.ndarray) -> dict:
    roi, bbox, face_found, annotated_bgr = detect_largest_face(img_bgr)
    roi_128 = cv2.resize(roi, (128, 128))
    vec, metrics, ela_heat, fft_heat = _extract_forensic_features(roi_128)

    resnet_prob = _predict_resnet_prob(roi_128)
    forensic_clf = _load_forensic_gb()
    forensic_prob = float(forensic_clf.predict_proba(vec.reshape(1, -1))[0, 1]) if forensic_clf is not None else None

    if resnet_prob is not None and forensic_prob is not None:
        fake_prob = 0.65 * resnet_prob + 0.35 * forensic_prob
    elif resnet_prob is not None:
        fake_prob = resnet_prob
    elif forensic_prob is not None:
        fake_prob = forensic_prob
    else:
        # Pure signal heuristic fallback
        fake_prob = float(np.clip(0.5 + (metrics["ela_mean"] - 3.0) * 0.05, 0.05, 0.95))

    suspicion = int(np.clip(round(fake_prob * 100), 1, 99))
    label = "FAKE" if fake_prob >= 0.5 else "REAL"
    confidence = round(max(fake_prob, 1.0 - fake_prob) * 100.0, 2)

    return {
        "label": label,
        "confidence": confidence,
        "suspicion_score": suspicion,
        "fake_probability": round(fake_prob * 100.0, 2),
        "resnet_fake_prob": round(resnet_prob * 100.0, 2) if resnet_prob is not None else None,
        "forensic_fake_prob": round(forensic_prob * 100.0, 2) if forensic_prob is not None else None,
        "face_detected": face_found,
        "bbox": bbox,
        "metrics": metrics,
        "annotated_rgb": cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB),
        "face_rgb": cv2.cvtColor(roi_128, cv2.COLOR_BGR2RGB),
        "ela_rgb": ela_heat,
        "fft_rgb": fft_heat,
    }


def analyze_image_bytes(image_bytes: bytes) -> dict:
    pil_img = Image.open(image_bytes if hasattr(image_bytes, "read") else __import__("io").BytesIO(image_bytes)).convert("RGB")
    bgr = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
    return analyze_image_bgr(bgr)


def analyze_video_bytes(video_bytes: bytes, suffix: str = ".mp4", max_frames: int = 12) -> dict:
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix or ".mp4") as tmp:
            tmp.write(video_bytes)
            tmp_path = tmp.name

        cap = cv2.VideoCapture(tmp_path)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0)

        if total_frames > 0:
            indices = sorted(set(int(x) for x in np.linspace(0, max(0, total_frames - 1), min(max_frames, total_frames))))
        else:
            indices = list(range(0, max_frames * 15, 15))

        frame_results = []
        for idx in indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            res = analyze_image_bgr(frame)
            res["frame_index"] = idx
            res["timestamp_sec"] = round(idx / max(fps, 1.0), 2)
            frame_results.append(res)
        cap.release()
    finally:
        if tmp_path and os.path.exists(tmp_path):
            os.remove(tmp_path)

    if not frame_results:
        return {"error": "Could not decode readable video frames from this file."}

    avg_fake = float(np.mean([r["fake_probability"] for r in frame_results]))
    fake_votes = sum(1 for r in frame_results if r["label"] == "FAKE")
    real_votes = len(frame_results) - fake_votes
    verdict = "FAKE" if (avg_fake >= 50.0 or fake_votes > real_votes) else "REAL"
    confidence = round(avg_fake if verdict == "FAKE" else (100.0 - avg_fake), 2)
    suspicion = int(np.clip(round(avg_fake), 1, 99))

    peak_frame = max(frame_results, key=lambda r: r["suspicion_score"])
    return {
        "label": verdict,
        "confidence": confidence,
        "suspicion_score": suspicion,
        "frames_analyzed": len(frame_results),
        "fake_frame_votes": fake_votes,
        "real_frame_votes": real_votes,
        "frame_timeline": [
            {
                "Frame": r["frame_index"],
                "Time (s)": r["timestamp_sec"],
                "Verdict": r["label"],
                "Suspicion (1-100)": r["suspicion_score"],
                "ResNet %": r["resnet_fake_prob"],
                "Forensic %": r["forensic_fake_prob"],
                "Face Detected": r["face_detected"],
            }
            for r in frame_results
        ],
        "peak_frame": peak_frame,
        "frames": frame_results,
    }
