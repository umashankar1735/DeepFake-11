# 🔍 DeepFakeDetect++ (`DeepFake-11`)

[![Python 3.9+](https://img.shields.io/badge/Python-3.9+-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-ResNet--18-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-Web%20App-e11d48?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io/)
[![FastAPI](https://img.shields.io/badge/FastAPI-Backend-059669?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)

DeepFakeDetect++ (**Team Quantumania**) is an end-to-end facial media authenticity system combining OpenCV Haar Cascade face localization, a fine-tuned **PyTorch ResNet-18** classifier, **Error Level Analysis (ELA) & 2D FFT spectral forensics**, multi-frame video timeline aggregation, and both an interactive **Streamlit web interface** (`app.py`) and a **FastAPI `/predict/` endpoint** (`main.py`).

---

## 🧠 Key Features

- **Interactive Forensic Web App (`app.py`):** Dark-themed scanner supporting image (`JPG`, `PNG`, `WEBP`) and video (`MP4`, `MOV`, `AVI`) uploads plus **154 preloaded DFDC benchmark sample frames** (`extracted_frames/`).
- **Face-Localized ResNet-18 + Forensic Ensemble (`detector.py`):** Detects the primary facial bounding box, runs aligned `128×128` ResNet-18 inference alongside a GradientBoosting Spectral/ELA classifier, and outputs a **1–100 Suspicion Rating** and **Confidence %**.
- **Visual Forensic Evidence:** Displays **Face Bounding Box**, **Aligned Face ROI**, **Error Level Analysis (ELA) heatmap**, **2D FFT Frequency Spectrum**, and an interactive Plotly **Frame-by-Frame Suspicion Timeline** for uploaded videos.
- **FastAPI Backend (`main.py`):** Exposes `GET /health` and `POST /predict/` supporting both image and video uploads.

---

## 📂 Repository Structure

```text
DeepFake-11/
├── .streamlit/
│   └── config.toml                   # Dark cyber UI theme
├── models/
│   ├── deepfake_resnet18_fp16.pth    # Pre-trained Face-ROI ResNet-18 weights (21 MB)
│   └── forensic_gb.joblib            # Spectral/ELA GradientBoosting classifier
├── extracted_frames/                 # 154 labeled DFDC frames (77 REAL / 77 FAKE)
├── app.py                            # Streamlit forensic scanner web UI
├── detector.py                       # Shared ResNet-18 + ELA/FFT + video engine
├── main.py                           # FastAPI prediction service
├── train_model.py                    # ResNet-18 training pipeline
├── extract_frames.py                 # Video frame extractor from metadata.json
├── predict_frames.py                 # Single-video CLI predictor
├── predict_multivideo.py             # Batch folder video predictor
└── requirements.txt
```

---

## 🛠️ Run Locally

1. **Install dependencies (Python 3.9+):**
   ```bash
   git clone https://github.com/umashankar1735/DeepFake-11.git
   cd DeepFake-11
   python -m venv .venv
   source .venv/bin/activate     # Windows: .venv\Scripts\activate
   pip install -r requirements.txt
   ```

2. **Launch the Streamlit Web App:**
   ```bash
   streamlit run app.py
   ```

3. **Or run the FastAPI backend:**
   ```bash
   uvicorn main:app --reload
   ```
   Test with `GET /health` or `POST /predict/` (`multipart/form-data` with an image or video `file`).
