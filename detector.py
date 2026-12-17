from __future__ import annotations

import io
import os
import tempfile
from pathlib import Path

import joblib
import numpy as np
from PIL import Image, ImageDraw

try:
    import cv2
except Exception:
    cv2 = None

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
ONNX_RESNET_PATH = MODELS_DIR / "deepfake_resnet18.onnx"
FP16_RESNET_PATH = MODELS_DIR / "deepfake_resnet18_fp16.pth"
ROOT_RESNET_PATH = BASE_DIR / "deepfake_model.pth"
FORENSIC_GB_PATH = MODELS_DIR / "forensic_gb.joblib"

_ONNX_CACHE = None
_RESNET_CACHE = None
_FORENSIC_CACHE = None
_FACE_CASCADE_CACHE = None
_FACE_CASCADE_TRIED = False


def _get_face_cascade():
    global _FACE_CASCADE_CACHE, _FACE_CASCADE_TRIED
    if _FACE_CASCADE_TRIED:
        return _FACE_CASCADE_CACHE
    _FACE_CASCADE_TRIED = True
    try:
        if cv2 is not None and hasattr(cv2, "CascadeClassifier") and hasattr(cv2, "data"):
            xml_path = os.path.join(cv2.data.haarcascades, "haarcascade_frontalface_default.xml")
            clf = cv2.CascadeClassifier(xml_path)
            if not clf.empty():
                _FACE_CASCADE_CACHE = clf
    except Exception:
        _FACE_CASCADE_CACHE = None
    return _FACE_CASCADE_CACHE


def _load_onnx_resnet():
    global _ONNX_CACHE
    if _ONNX_CACHE is not None:
        return _ONNX_CACHE
    if not ONNX_RESNET_PATH.exists():
        return None
    try:
        import onnxruntime as ort

        _ONNX_CACHE = ort.InferenceSession(
            str(ONNX_RESNET_PATH), providers=["CPUExecutionProvider"]
        )
        return _ONNX_CACHE
    except Exception:
        return None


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
    resnet_ok = (_load_onnx_resnet() is not None) or (_load_resnet() is not None)
    forensic_ok = _load_forensic_gb() is not None
    if resnet_ok and forensic_ok:
        label = "ResNet-18 (ONNX) + Forensic Spectral/ELA Ensemble"
    elif resnet_ok:
        label = "ResNet-18 Deep Classifier (ONNX)"
    elif forensic_ok:
        label = "Forensic Spectral/ELA Classifier"
    else:
        label = "Heuristic Forensic Fallback"
    return {
        "resnet_loaded": resnet_ok,
        "forensic_loaded": forensic_ok,
        "engine_label": label,
    }


def detect_largest_face_rgb(rgb: np.ndarray):
    """Locate the primary face bounding box via OpenCV Haar Cascade if available; fallback to portrait center crop."""
    h_img, w_img = rgb.shape[:2]
    annotated = rgb.copy()
    cascade = _get_face_cascade()
    faces = ()

    if cascade is not None:
        try:
            gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
            faces = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4, minSize=(40, 40))
        except Exception:
            faces = ()

    if len(faces) > 0:
        x, y, w, h = max(faces, key=lambda b: int(b[2]) * int(b[3]))
        pad = int(0.18 * max(w, h))
        x0, y0 = max(0, x - pad), max(0, y - pad)
        x1, y1 = min(w_img, x + w + pad), min(h_img, y + h + pad)
        roi = rgb[y0:y1, x0:x1]
        pil_ann = Image.fromarray(annotated)
        draw = ImageDraw.Draw(pil_ann)
        draw.rectangle([int(x), int(y), int(x + w), int(y + h)], outline=(16, 185, 129), width=max(2, w_img // 320))
        annotated = np.array(pil_ann)
        face_found = True
        bbox = (int(x), int(y), int(w), int(h))
    else:
        y0, y1 = h_img // 6, (5 * h_img) // 6
        x0, x1 = w_img // 6, (5 * w_img) // 6
        roi = rgb[y0:y1, x0:x1]
        if roi.size == 0:
            roi = rgb
        face_found = False
        bbox = None

    return roi, bbox, face_found, annotated


def _laplacian_np(gray: np.ndarray) -> np.ndarray:
    p = np.pad(gray, 1, mode="edge")
    return (
        p[:-2, 1:-1] + p[2:, 1:-1] + p[1:-1, :-2] + p[1:-1, 2:] - 4.0 * p[1:-1, 1:-1]
    )


def _apply_heatmap(norm_u8: np.ndarray, palette: str = "inferno") -> np.ndarray:
    t = norm_u8.astype(np.float32) / 255.0
    if palette == "inferno":
        r = np.clip(255.0 * np.power(t, 0.75) * 1.35, 0, 255)
        g = np.clip(255.0 * np.power(np.maximum(0.0, t - 0.25), 1.2) * 1.3, 0, 255)
        b = np.clip(255.0 * (0.45 * np.sin(t * np.pi) + 0.55 * np.power(t, 3.0)), 0, 255)
    else:
        r = np.clip(255.0 * np.power(t, 1.5), 0, 255)
        g = np.clip(255.0 * np.power(t, 0.85), 0, 255)
        b = np.clip(255.0 * (0.55 * (1.0 - t) + 0.35), 0, 255)
    return np.stack([r, g, b], axis=-1).astype(np.uint8)


def _extract_forensic_features_rgb(roi_128_rgb: np.ndarray) -> tuple[np.ndarray, dict, np.ndarray, np.ndarray]:
    pil_roi = Image.fromarray(roi_128_rgb)
    rg = np.array(pil_roi.convert("L"), dtype=np.float32)

    if cv2 is not None and hasattr(cv2, "Laplacian") and hasattr(cv2, "CV_32F"):
        try:
            lap = cv2.Laplacian(rg, cv2.CV_32F)
        except Exception:
            lap = _laplacian_np(rg)
    else:
        lap = _laplacian_np(rg)
    inner = lap[24:104, 24:104]

    fft_mag = np.log1p(np.abs(np.fft.fftshift(np.fft.fft2(rg))))
    yy, xx = np.ogrid[:128, :128]
    dist = np.sqrt((xx - 64) ** 2 + (yy - 64) ** 2)
    bands = [float(fft_mag[(dist >= r0) & (dist < r1)].mean()) for r0, r1 in [(2, 10), (10, 24), (24, 44), (44, 64)]]

    buf = io.BytesIO()
    pil_roi.save(buf, format="JPEG", quality=85)
    buf.seek(0)
    recomp_rgb = np.array(Image.open(buf).convert("RGB"), dtype=np.float32)
    ela_diff = np.abs(roi_128_rgb.astype(np.float32) - recomp_rgb)

    ycrcb = np.array(pil_roi.convert("YCbCr"), dtype=np.float32)
    bgr_128 = roi_128_rgb[:, :, ::-1].astype(np.float32)

    vec = np.array([
        float(lap.var()),
        float(inner.var()),
        float(np.abs(lap).mean()),
        float(ela_diff.mean()),
        float(ela_diff.std()),
        float(ela_diff[:, :, 0].mean()),
        *bands,
        *[float(ycrcb[:, :, c].std()) for c in (0, 2, 1)],
        *[float(bgr_128[:, :, c].std()) for c in range(3)],
    ], dtype=np.float32)

    ela_gray = np.clip(ela_diff.mean(axis=2) * 12.0, 0, 255).astype(np.uint8)
    ela_heat = _apply_heatmap(ela_gray, "inferno")

    f_min, f_max = float(fft_mag.min()), float(fft_mag.max())
    fft_norm = ((fft_mag - f_min) / max(1e-6, f_max - f_min) * 255.0).astype(np.uint8)
    fft_heat = _apply_heatmap(fft_norm, "viridis")

    metrics = {
        "laplacian_var": round(float(lap.var()), 2),
        "ela_mean": round(float(ela_diff.mean()), 2),
        "high_freq_energy": round(float(bands[-1]), 3),
    }
    return vec, metrics, ela_heat, fft_heat


def _predict_resnet_prob(roi_128_rgb: np.ndarray) -> float | None:
    arr = np.transpose(roi_128_rgb.astype(np.float32) / 255.0, (2, 0, 1))[None, ...]

    sess = _load_onnx_resnet()
    if sess is not None:
        try:
            logits = sess.run(["logits"], {"input": arr})[0]
            shifted = logits - np.max(logits, axis=1, keepdims=True)
            exp = np.exp(shifted)
            probs = (exp / exp.sum(axis=1, keepdims=True))[0]
            return float(probs[1])
        except Exception:
            pass

    model = _load_resnet()
    if model is not None:
        try:
            import torch

            tensor = torch.from_numpy(arr)
            with torch.no_grad():
                logits = model(tensor)
                probs = torch.softmax(logits, dim=1)[0]
                return float(probs[1].item())
        except Exception:
            pass
    return None


def analyze_image_rgb(rgb: np.ndarray) -> dict:
    roi, bbox, face_found, annotated_rgb = detect_largest_face_rgb(rgb)
    roi_128_rgb = np.array(Image.fromarray(roi).resize((128, 128)))
    vec, metrics, ela_heat, fft_heat = _extract_forensic_features_rgb(roi_128_rgb)

    resnet_prob = _predict_resnet_prob(roi_128_rgb)
    forensic_clf = _load_forensic_gb()
    forensic_prob = float(forensic_clf.predict_proba(vec.reshape(1, -1))[0, 1]) if forensic_clf is not None else None

    if resnet_prob is not None and forensic_prob is not None:
        fake_prob = 0.65 * resnet_prob + 0.35 * forensic_prob
    elif resnet_prob is not None:
        fake_prob = resnet_prob
    elif forensic_prob is not None:
        fake_prob = forensic_prob
    else:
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
        "annotated_rgb": annotated_rgb,
        "face_rgb": roi_128_rgb,
        "ela_rgb": ela_heat,
        "fft_rgb": fft_heat,
    }


def analyze_image_bytes(image_bytes: bytes) -> dict:
    pil_img = Image.open(image_bytes if hasattr(image_bytes, "read") else io.BytesIO(image_bytes)).convert("RGB")
    return analyze_image_rgb(np.array(pil_img))


def analyze_video_bytes(video_bytes: bytes, suffix: str = ".mp4", max_frames: int = 12) -> dict:
    if cv2 is None or not hasattr(cv2, "VideoCapture"):
        return {"error": "OpenCV VideoCapture is unavailable in this environment."}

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
            rgb = frame[:, :, ::-1].copy()
            res = analyze_image_rgb(rgb)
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
