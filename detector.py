from __future__ import annotations

import io
import json
import os
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageOps

try:
    import cv2
except Exception:
    cv2 = None

BASE_DIR = Path(__file__).resolve().parent
MODELS_DIR = BASE_DIR / "models"
ULTRAFACE_ONNX_PATH = MODELS_DIR / "ultraface_320.onnx"
ONNX_RESNET_PATH = MODELS_DIR / "deepfake_resnet18.onnx"
FP16_RESNET_PATH = MODELS_DIR / "deepfake_resnet18_fp16.pth"
ROOT_RESNET_PATH = BASE_DIR / "deepfake_model.pth"
FORENSIC_MLP_PATH = MODELS_DIR / "forensic_mlp.json"

FAKE_THRESHOLD = 0.58
REAL_THRESHOLD = 0.45

_ULTRAFACE_CACHE = None
_ONNX_CACHE = None
_RESNET_CACHE = None
_FORENSIC_MLP_CACHE = None
_FACE_CASCADE_CACHE = None
_FACE_CASCADE_TRIED = False
_EYE_CASCADE_CACHE = None
_EYE_CASCADE_TRIED = False


def _ort_session(path: Path):
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.log_severity_level = 3
    return ort.InferenceSession(str(path), sess_options=opts, providers=["CPUExecutionProvider"])


def _load_ultraface():
    global _ULTRAFACE_CACHE
    if _ULTRAFACE_CACHE is not None:
        return _ULTRAFACE_CACHE
    if not ULTRAFACE_ONNX_PATH.exists():
        return None
    try:
        _ULTRAFACE_CACHE = _ort_session(ULTRAFACE_ONNX_PATH)
        return _ULTRAFACE_CACHE
    except Exception:
        return None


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
        _ONNX_CACHE = _ort_session(ONNX_RESNET_PATH)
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


def _load_forensic_mlp():
    global _FORENSIC_MLP_CACHE
    if _FORENSIC_MLP_CACHE is not None:
        return _FORENSIC_MLP_CACHE
    if not FORENSIC_MLP_PATH.exists():
        return None
    try:
        data = json.loads(FORENSIC_MLP_PATH.read_text(encoding="utf-8"))
        _FORENSIC_MLP_CACHE = {
            "mean": np.array(data["mean"], dtype=np.float32),
            "scale": np.where(np.array(data["scale"], dtype=np.float32) == 0, 1.0, np.array(data["scale"], dtype=np.float32)),
            "coefs": [np.array(c, dtype=np.float32) for c in data["coefs"]],
            "intercepts": [np.array(b, dtype=np.float32) for b in data["intercepts"]],
        }
        return _FORENSIC_MLP_CACHE
    except Exception:
        return None


def _predict_forensic_mlp_prob(vec: np.ndarray) -> float | None:
    m = _load_forensic_mlp()
    if m is None:
        return None
    x = (vec.astype(np.float32) - m["mean"]) / m["scale"]
    for i, (w, b) in enumerate(zip(m["coefs"], m["intercepts"])):
        x = x @ w + b
        if i < len(m["coefs"]) - 1:
            x = np.maximum(0.0, x)
    logit = float(x.ravel()[0])
    return float(1.0 / (1.0 + np.exp(-np.clip(logit, -30.0, 30.0))))


def get_engine_status() -> dict:
    resnet_ok = (_load_onnx_resnet() is not None) or (_load_resnet() is not None)
    forensic_ok = _load_forensic_mlp() is not None
    ultra_ok = _load_ultraface() is not None
    if resnet_ok and forensic_ok:
        label = "ResNet-18 (ONNX) + Spectral/ELA Ensemble"
    elif resnet_ok:
        label = "ResNet-18 Deep Classifier (ONNX)"
    elif forensic_ok:
        label = "Spectral/ELA Forensic Classifier"
    else:
        label = "Heuristic Forensic Fallback"
    return {
        "resnet_loaded": resnet_ok,
        "forensic_loaded": forensic_ok,
        "ultraface_loaded": ultra_ok,
        "engine_label": label,
    }


def _get_eye_cascade():
    global _EYE_CASCADE_CACHE, _EYE_CASCADE_TRIED
    if _EYE_CASCADE_TRIED:
        return _EYE_CASCADE_CACHE
    _EYE_CASCADE_TRIED = True
    try:
        if cv2 is not None and hasattr(cv2, "CascadeClassifier") and hasattr(cv2, "data"):
            xml_path = os.path.join(cv2.data.haarcascades, "haarcascade_eye.xml")
            clf = cv2.CascadeClassifier(xml_path)
            if not clf.empty():
                _EYE_CASCADE_CACHE = clf
    except Exception:
        _EYE_CASCADE_CACHE = None
    return _EYE_CASCADE_CACHE


def _has_facial_features(roi_rgb: np.ndarray) -> bool:
    """Verify crop looks like a real face (eyes/features) rather than a bare torso or wall."""
    if roi_rgb is None or roi_rgb.size == 0:
        return False
    eye_cas = _get_eye_cascade()
    face_cas = _get_face_cascade()
    if cv2 is not None and (eye_cas is not None or face_cas is not None):
        try:
            gray = cv2.cvtColor(roi_rgb, cv2.COLOR_RGB2GRAY)
            # Upscale tiny crops before Haar check
            if min(gray.shape[:2]) < 96:
                gray = cv2.resize(gray, (128, 128))
            if eye_cas is not None:
                upper = gray[: int(0.65 * gray.shape[0]), :]
                eyes = eye_cas.detectMultiScale(upper, scaleFactor=1.1, minNeighbors=2, minSize=(10, 10))
                if len(eyes) >= 1:
                    return True
            if face_cas is not None:
                faces = face_cas.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=3, minSize=(28, 28))
                if len(faces) >= 1:
                    return True
            # If Haar explicitly loaded and found neither face nor eyes in a large crop (>90px), likely non-face torso
            if min(roi_rgb.shape[:2]) >= 90:
                return False
        except Exception:
            pass
    # Pure-NumPy fallback check: real faces have noticeably stronger edge/contrast in upper-middle eye zone (20%-55%) than lower edge
    gray_f = np.array(Image.fromarray(roi_rgb).resize((64, 64)).convert("L"), dtype=np.float32)
    eye_band = gray_f[14:36, 12:52]
    top_band = gray_f[2:12, 16:48]
    return float(eye_band.std()) >= max(5.5, 0.7 * float(top_band.std()))


def _scan_ultraface_region(uf, region_pil: Image.Image, offset_x: int, offset_y: int, full_w: int, full_h: int, min_score: float = 0.74):
    rw, rh = region_pil.size
    resized = region_pil.resize((320, 240))
    arr = (np.array(resized, dtype=np.float32) - 127.0) / 128.0
    inp = np.transpose(arr, (2, 0, 1))[None, ...]
    scores, boxes = uf.run(None, {uf.get_inputs()[0].name: inp})
    face_scores = scores[0, :, 1]

    candidates = []
    top_indices = np.argsort(face_scores)[::-1][:18]
    for idx in top_indices:
        sc = float(face_scores[idx])
        if sc < min_score:
            break
        nx1, ny1, nx2, ny2 = boxes[0, idx]
        x1 = max(0, int(offset_x + nx1 * rw))
        y1 = max(0, int(offset_y + ny1 * rh))
        x2 = min(full_w, int(offset_x + nx2 * rw))
        y2 = min(full_h, int(offset_y + ny2 * rh))
        bw, bh = x2 - x1, y2 - y1
        if bw < 18 or bh < 22:
            continue
        aspect = bw / float(bh)
        if not (0.52 <= aspect <= 1.18):
            continue
        center_y_norm = (y1 + y2) / (2.0 * max(1, full_h))
        if center_y_norm > 0.56 and sc < 0.88:
            continue
        center_x_norm = (x1 + x2) / (2.0 * max(1, full_w))
        candidates.append((sc, center_x_norm, center_y_norm, (x1, y1, bw, bh)))
    return candidates


def detect_largest_face_rgb(rgb: np.ndarray):
    """Locate the primary human face via multi-scale UltraFace (including upper-head zoom) and reject torso/chest false positives."""
    h_img, w_img = rgb.shape[:2]
    annotated = rgb.copy()
    bbox = None
    face_found = False
    roi = None

    uf = _load_ultraface()
    if uf is not None:
        try:
            pil_full = Image.fromarray(rgb)
            cands = _scan_ultraface_region(uf, pil_full, 0, 0, w_img, h_img, min_score=0.74)

            # Upper-portrait zoom for medium shots
            zx0, zy0 = int(0.18 * w_img), 0
            zx1, zy1 = int(0.82 * w_img), int(0.55 * h_img)
            if zx1 - zx0 >= 64 and zy1 - zy0 >= 64:
                cands.extend(_scan_ultraface_region(uf, pil_full.crop((zx0, zy0, zx1, zy1)), zx0, zy0, w_img, h_img, min_score=0.72))

            # High-zoom top-head scan for distant full-body standing shots (finds tiny head above chest)
            hx0, hy0 = int(0.28 * w_img), int(0.02 * h_img)
            hx1, hy1 = int(0.72 * w_img), int(0.38 * h_img)
            if hx1 - hx0 >= 48 and hy1 - hy0 >= 48:
                cands.extend(_scan_ultraface_region(uf, pil_full.crop((hx0, hy0, hx1, hy1)), hx0, hy0, w_img, h_img, min_score=0.65))

            if cands:
                # Filter out torso boxes sitting directly below a detected head candidate
                valid_cands = []
                for sc, cx, cy, box in cands:
                    has_head_above = any(
                        other_cy + 0.08 < cy and abs(other_cx - cx) < 0.14 and other_sc >= 0.65
                        for other_sc, other_cx, other_cy, _ in cands
                    )
                    if has_head_above:
                        continue
                    x, y, w, h = box
                    pad = int(0.14 * max(w, h))
                    crop = rgb[max(0, y - pad) : min(h_img, y + h + pad), max(0, x - pad) : min(w_img, x + w + pad)]
                    # Verify candidate looks like a face (not bare chest) if Haar or structural check is conclusive
                    if cy > 0.28 and not _has_facial_features(crop):
                        continue
                    rank = sc * (1.0 - 0.30 * max(0.0, cy - 0.25))
                    valid_cands.append((rank, box))

                if valid_cands:
                    _, best_box = max(valid_cands, key=lambda c: c[0])
                    x, y, w, h = best_box
                    pad = int(0.16 * max(w, h))
                    x0, y0 = max(0, x - pad), max(0, y - pad)
                    x1, y1 = min(w_img, x + w + pad), min(h_img, y + h + pad)
                    roi = rgb[y0:y1, x0:x1]
                    bbox = (x, y, w, h)
                    face_found = True
        except Exception:
            roi = None

    if roi is None:
        cascade = _get_face_cascade()
        if cascade is not None:
            try:
                gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
                faces = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=4, minSize=(30, 30))
                valid = [b for b in faces if 0.5 <= (b[2] / float(max(1, b[3]))) <= 1.3]
                if valid:
                    x, y, w, h = max(valid, key=lambda b: int(b[2]) * int(b[3]))
                    pad = int(0.18 * max(w, h))
                    x0, y0 = max(0, x - pad), max(0, y - pad)
                    x1, y1 = min(w_img, x + w + pad), min(h_img, y + h + pad)
                    roi = rgb[y0:y1, x0:x1]
                    bbox = (int(x), int(y), int(w), int(h))
                    face_found = True
            except Exception:
                roi = None

    if face_found and bbox is not None:
        x, y, w, h = bbox
        pil_ann = Image.fromarray(annotated)
        draw = ImageDraw.Draw(pil_ann)
        draw.rectangle([x, y, x + w, y + h], outline=(16, 185, 129), width=max(2, w_img // 320))
        annotated = np.array(pil_ann)
    else:
        y0, y1 = int(0.05 * h_img), int(0.55 * h_img)
        x0, x1 = int(0.22 * w_img), int(0.78 * w_img)
        roi = rgb[y0:y1, x0:x1]
        if roi.size == 0:
            roi = rgb

    return roi, bbox, face_found, annotated


def _laplacian_np(gray: np.ndarray) -> np.ndarray:
    p = np.pad(gray, 1, mode="edge")
    return p[:-2, 1:-1] + p[2:, 1:-1] + p[1:-1, :-2] + p[1:-1, 2:] - 4.0 * p[1:-1, 1:-1]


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
    inner_lap = lap[28:100, 28:100]
    lap_ratio = float(inner_lap.var() / max(1e-3, lap.var()))

    fft_mag = np.log1p(np.abs(np.fft.fftshift(np.fft.fft2(rg))))
    yy, xx = np.ogrid[:128, :128]
    dist = np.sqrt((xx - 64) ** 2 + (yy - 64) ** 2)
    bands = np.array(
        [fft_mag[(dist >= r0) & (dist < r1)].mean() for r0, r1 in [(2, 10), (10, 24), (24, 44), (44, 64)]],
        dtype=np.float32,
    )
    band_ratios = (bands / max(1e-6, float(bands.sum()))).tolist()

    buf = io.BytesIO()
    pil_roi.save(buf, format="JPEG", quality=85)
    buf.seek(0)
    recomp_rgb = np.array(Image.open(buf).convert("RGB"), dtype=np.float32)
    ela_diff = np.abs(roi_128_rgb.astype(np.float32) - recomp_rgb)
    inner_ela = ela_diff[28:100, 28:100]
    ela_ratio = float(inner_ela.mean() / max(1e-3, ela_diff.mean()))
    ela_cv = float(ela_diff.std() / max(1e-3, ela_diff.mean()))

    ycrcb = np.array(pil_roi.convert("YCbCr"), dtype=np.float32)
    y_std = max(1.0, float(ycrcb[:, :, 0].std()))
    cb_ratio = float(ycrcb[:, :, 1].std() / y_std)
    cr_ratio = float(ycrcb[:, :, 2].std() / y_std)

    vec = np.array([lap_ratio, ela_ratio, ela_cv, cb_ratio, cr_ratio, *band_ratios], dtype=np.float32)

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


def _normalize_lighting_rgb(roi_128_rgb: np.ndarray) -> np.ndarray:
    pil_img = Image.fromarray(roi_128_rgb)
    auto = ImageOps.autocontrast(pil_img, cutoff=1)
    return np.array(Image.blend(pil_img, auto, alpha=0.45), dtype=np.float32)


def _predict_resnet_prob(roi_128_rgb: np.ndarray) -> float | None:
    norm_rgb = _normalize_lighting_rgb(roi_128_rgb)
    arr = np.transpose(norm_rgb / 255.0, (2, 0, 1))[None, ...]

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


def _classify_probability(
    fake_prob: float,
    face_found: bool,
    min_face_dim: int = 128,
    face_ratio: float = 0.15,
    raw_luma: float = 110.0,
) -> tuple[str, float]:
    # Very dark shadows (<45 luma) or dim distant shots (<65 luma & <6% width) lack reliable forensic detail
    severe_low_vis = (not face_found) or (raw_luma < 45.0) or (raw_luma < 65.0 and face_ratio < 0.06)
    mild_low_vis = (min_face_dim < 68) or (face_ratio < 0.055)
    if severe_low_vis:
        if fake_prob >= 0.88:
            verdict = "FAKE"
        elif fake_prob < 0.56:
            verdict = "REAL"
        else:
            verdict = "INCONCLUSIVE"
    elif mild_low_vis:
        if fake_prob >= 0.78:
            verdict = "FAKE"
        elif fake_prob < 0.54:
            verdict = "REAL"
        else:
            verdict = "INCONCLUSIVE"
    elif fake_prob >= FAKE_THRESHOLD:
        verdict = "FAKE"
    elif fake_prob < REAL_THRESHOLD:
        verdict = "REAL"
    else:
        verdict = "INCONCLUSIVE"

    if verdict == "FAKE":
        conf = fake_prob * 100.0
    elif verdict == "REAL":
        conf = (1.0 - fake_prob) * 100.0
    else:
        conf = max(fake_prob, 1.0 - fake_prob) * 100.0
    return verdict, round(conf, 2)


def analyze_image_rgb(rgb: np.ndarray) -> dict:
    roi, bbox, face_found, annotated_rgb = detect_largest_face_rgb(rgb)
    raw_face_px = min(bbox[2], bbox[3]) if bbox is not None else min(roi.shape[0], roi.shape[1])
    face_ratio = (bbox[2] / float(max(1, rgb.shape[1]))) if bbox is not None else 0.0
    roi_128_rgb = np.array(Image.fromarray(roi).resize((128, 128)))
    raw_luma = float(roi_128_rgb.mean())
    vec, metrics, ela_heat, fft_heat = _extract_forensic_features_rgb(roi_128_rgb)

    resnet_prob = _predict_resnet_prob(roi_128_rgb)
    clear_face = face_found and raw_face_px >= 68 and face_ratio >= 0.065 and raw_luma >= 60.0
    forensic_prob = _predict_forensic_mlp_prob(vec) if clear_face else None

    if resnet_prob is not None and forensic_prob is not None:
        fake_prob = 0.85 * resnet_prob + 0.15 * forensic_prob
    elif resnet_prob is not None:
        fake_prob = resnet_prob
    elif forensic_prob is not None:
        fake_prob = forensic_prob
    else:
        fake_prob = float(np.clip(0.5 + (metrics["ela_mean"] - 3.0) * 0.05, 0.05, 0.95))

    suspicion = int(np.clip(round(fake_prob * 100), 1, 99))
    label, confidence = _classify_probability(
        fake_prob, face_found, min_face_dim=raw_face_px, face_ratio=face_ratio, raw_luma=raw_luma
    )

    return {
        "label": label,
        "confidence": confidence,
        "suspicion_score": suspicion,
        "fake_probability": round(fake_prob * 100.0, 2),
        "resnet_fake_prob": round(resnet_prob * 100.0, 2) if resnet_prob is not None else None,
        "forensic_fake_prob": round(forensic_prob * 100.0, 2) if forensic_prob is not None else None,
        "face_detected": face_found,
        "min_face_dim": int(raw_face_px),
        "face_ratio": round(face_ratio, 4),
        "raw_luma": round(raw_luma, 1),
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

    localized = [r for r in frame_results if r["face_detected"]]
    eval_pool = localized if localized else frame_results
    has_localized = len(localized) > 0
    avg_dim = int(np.mean([r.get("min_face_dim", 128) for r in eval_pool]))
    avg_ratio = float(np.mean([r.get("face_ratio", 0.15) for r in eval_pool]))
    avg_luma = float(np.mean([r.get("raw_luma", 110.0) for r in eval_pool]))

    avg_fake = float(np.mean([r["fake_probability"] for r in eval_pool])) / 100.0
    fake_votes = sum(1 for r in eval_pool if r["label"] == "FAKE")
    real_votes = sum(1 for r in eval_pool if r["label"] == "REAL")
    verdict, confidence = _classify_probability(
        avg_fake, has_localized, min_face_dim=avg_dim, face_ratio=avg_ratio, raw_luma=avg_luma
    )
    suspicion = int(np.clip(round(avg_fake * 100.0), 1, 99))

    peak_frame = max(eval_pool, key=lambda r: r["suspicion_score"])
    return {
        "label": verdict,
        "confidence": confidence,
        "suspicion_score": suspicion,
        "frames_analyzed": len(frame_results),
        "localized_frames": len(localized),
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
