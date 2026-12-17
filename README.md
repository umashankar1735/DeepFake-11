# 🛡️ DeepFakeDetect++ (`DeepFake-11`) — Forensic Media Authenticity Suite

[![Live App](https://img.shields.io/badge/Live%20Demo-Streamlit%20Cloud-e11d48?style=for-the-badge&logo=streamlit&logoColor=white)](https://deepfake-11-sqr.streamlit.app/)
[![Python 3.9+](https://img.shields.io/badge/Python-3.9+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![ONNX Runtime](https://img.shields.io/badge/Inference-ONNX%20Runtime-2563eb?style=for-the-badge)](https://onnxruntime.ai/)
[![PyTorch](https://img.shields.io/badge/Training-PyTorch%20ResNet--18-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![FastAPI](https://img.shields.io/badge/API-FastAPI-059669?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)

**DeepFakeDetect++** (*Team Quantumania*, Ctrl+Alt+Compete Hackathon) is an end-to-end deepfake detection platform for verifying whether photos and video clips show real or manipulated facial media. It pairs multi-scale **UltraFace ONNX** localization and Haar eye/face checks with a fine-tuned **ResNet-18 (`deepfake_resnet18.onnx`)** classifier, brightness/scale-invariant **Error Level Analysis (ELA) & 2D FFT spectral forensics**, multi-frame video timeline voting, an interactive **Streamlit** dashboard (`app.py`), and a **FastAPI** inference service (`main.py`).

> 🚀 **Live Web App:** [deepfake-11-sqr.streamlit.app](https://deepfake-11-sqr.streamlit.app/)  
> 📦 **GitHub Repository:** [github.com/umashankar1735/DeepFake-11](https://github.com/umashankar1735/DeepFake-11)

---

## 🏗️ Detection Pipeline & Architecture

```text
Input Image / Video Frames (JPG, PNG, WEBP, MP4, MOV, AVI)
   │
   ▼
[1] Multi-Scale Face Localization (`detector.py`)
    ├── Pure-ONNX UltraFace (`models/ultraface_320.onnx`) across full frame + upper portrait zoom + top-head scan
    ├── Facial aspect-ratio filtering (`0.52 <= w/h <= 1.18`) & head-above-torso rejection
    └── OpenCV Haar face/eye verification (`_has_facial_features`) + fallback upper-portrait crop
   │
   ▼
[2] Aligned 128×128 Face ROI & Forensic Maps
    ├── Gentle contrast normalization (`_normalize_lighting_rgb`)
    ├── Error Level Analysis (JPEG q=85 compression residual heatmap)
    ├── 2D FFT Log-Magnitude Spectral Energy map & radial band ratios
    └── Dimensionless interior-vs-boundary Laplacian, ELA & YCbCr ratios
   │
   ▼
[3] Dual-Signal Scoring & Confidence Gating (`_classify_probability`)
    ├── ResNet-18 ONNX classifier (`models/deepfake_resnet18.onnx`, 11 MB quantized INT8)
    ├── Portable Neural Forensic MLP (`models/forensic_mlp.json`, gated to well-lit close faces)
    └── Low-visibility / distant-face protection (`FAKE` / `REAL` / `INCONCLUSIVE` + 1–100 Suspicion Rating)
```

---

## 🧠 Key Features & Engineering Safeguards

- **Interactive Forensic Dashboard (`app.py`):**
  - Test any of **154 labeled DFDC benchmark frames** (`extracted_frames/`: `77 REAL` / `77 FAKE`) with an optional **Reveal Ground Truth** toggle, or upload custom photos/videos (`JPG`, `PNG`, `WEBP`, `MP4`, `MOV`, `AVI`).
  - Displays a color-coded Verdict Banner (**`🚨 FAKE`**, **`✅ REAL`**, or **`⚠️ INCONCLUSIVE`**), **Suspicion Rating (`1–100`)**, **Confidence `%`**, **4 Visual Forensic Maps** (*Face Bounding Box*, *Aligned Face ROI*, *Error Level Analysis*, *2D FFT Spectral Energy*), an 8-metric **Signal Breakdown**, and an interactive Plotly **Video Frame Timeline**.
- **Cloud-Native Pure-ONNX Inference (`detector.py`):**
  - Ships quantized INT8 `ResNet-18` (`11 MB`), `UltraFace-320` (`1.2 MB`), and portable JSON MLP weights (`12 KB`) running in `onnxruntime` + pure Pillow/NumPy fallbacks so deployments on Streamlit Cloud require zero heavy PyTorch/CUDA packages and never fail if OpenCV submodules are missing.
- **False-Positive Resistance on Dark / Wide-Shot Footage:**
  - Rejects bare-torso/chest false detections using high-zoom upper-head scanning, head-above-torso geometric filtering, and Haar eye/face verification.
  - Uses dimensionless brightness/scale-invariant forensic ratios and gates extreme low-light (`raw_luma < 45`) or distant tiny faces (`raw_face_px < 68` or `face_ratio < 0.06`) to **`INCONCLUSIVE`** instead of issuing false `FAKE` accusations.
- **Shared FastAPI & CLI Ecosystem (`main.py`, `predict_frames.py`, `predict_multivideo.py`):**
  - All interfaces share `detector.py` for consistent predictions, clean temporary video cleanup, and safe error handling (`HTTP 422` on unreadable files).

---

## 📂 Repository Structure

```text
DeepFake-11/
├── .streamlit/
│   └── config.toml                # Dark cyber UI theme configuration
├── docs/
│   └── SUBMISSION_CHECKLIST.md    # Academic submission checklist
├── extracted_frames/              # 154 labeled DFDC sample frames (77 REAL / 77 FAKE)
├── models/
│   ├── ultraface_320.onnx         # Pure-ONNX facial bounding box detector (1.2 MB)
│   ├── deepfake_resnet18.onnx     # Quantized INT8 Face-ROI ResNet-18 classifier (11 MB)
│   └── forensic_mlp.json          # Portable dimensionless Spectral/ELA MLP weights
├── app.py                         # Streamlit interactive forensic web application
├── detector.py                    # Core UltraFace + ResNet-18 + ELA/FFT + video engine
├── main.py                        # FastAPI service (`GET /health`, `POST /predict/`)
├── train_model.py                 # PyTorch ResNet-18 transfer-learning training script
├── extract_frames.py              # Extracts labeled video frames using metadata.json
├── predict_frames.py              # Single-video CLI prediction tool
├── predict_multivideo.py          # Batch folder MP4 prediction script
├── metadata.json                  # DFDC-style source clip labels & metadata
├── requirements.txt               # Streamlit Cloud / runtime dependencies
├── requirements-api.txt           # Optional FastAPI + Uvicorn server dependencies
└── README.md
```

---

## 🛠️ Setup & Usage

### 1. Clone & Install Runtime Dependencies
Use **Python 3.9+** cleanly inside a virtual environment:

```bash
git clone https://github.com/umashankar1735/DeepFake-11.git
cd DeepFake-11
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Launch the Interactive Web App (Streamlit)
```bash
streamlit run app.py
```
Open `http://localhost:8501` in your browser to test benchmark frames or upload images/videos.

### 3. Run the FastAPI Backend (`main.py`)
Install the optional API server packages and launch Uvicorn:

```bash
pip install -r requirements-api.txt
uvicorn main:app --reload --port 8000
```

**Health Check:**
```bash
curl http://127.0.0.1:8000/health
```

**Predict Image or Video (`POST /predict/`):**
```bash
curl -X POST http://127.0.0.1:8000/predict/ \
  -F "file=@extracted_frames/aettqgevhz_FAKE.jpg"
```
Example JSON response:
```json
{
  "media_type": "image",
  "label": "FAKE",
  "confidence": 91.26,
  "suspicion_score": 91,
  "face_detected": true,
  "resnet_fake_prob": 99.67,
  "forensic_fake_prob": 60.11,
  "metrics": {
    "laplacian_var": 260.49,
    "ela_mean": 1.86,
    "high_freq_energy": 5.812
  }
}
```

### 4. CLI Video Prediction Scripts
```bash
# Single video
python predict_frames.py path/to/sample.mp4

# Batch predict all videos in test_videos/ (or pass a custom folder)
python predict_multivideo.py path/to/video_folder
```

### 5. Retrain ResNet-18 Locally (Optional)
If you want to retrain `deepfake_model.pth` locally using PyTorch (`torch`, `torchvision` required) on `extracted_frames/` or `data/extracted_frames/`:

```bash
python train_model.py
```

---

## 📊 Verification Benchmarks

Verified locally under headless cloud simulation (`cv2` disabled & `torch` absent):
- **154 DFDC Sample Frames:** `126` correct, `11` wrong, `17` inconclusive (**`92.0%` precision** on decided frames, **`143/154`** faces localized).
- **10 Extreme-Dark Real Faces (`luma = 9–34`):** **`0 / 10` false `FAKE` verdicts** (`8 REAL`, `2 INCONCLUSIVE`).

---

## 👥 Team Quantumania (Contributors)

- **Sai Uma Shankar Kesireddi**
- **Manideep Gadi**
- **Navaneeth Ratnala**
- **Gajula Ram Trilok Nadh**
- **Atike Shivakrishna**

Built originally at the **Ctrl+Alt+Compete Hackathon** (RV College of Engineering, Bengaluru) and expanded into a production-ready ONNX & Streamlit forensic suite.
