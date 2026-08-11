# DeepFake-11

DeepFake-11 is a Python deepfake-detection project built around frame extraction, transfer learning with ResNet-18, and video-level prediction by aggregating frame predictions. The repository contains the training and inference pipeline used for classifying media frames as `REAL` or `FAKE`.

The project is suitable for reviewers who want to inspect the complete workflow: dataset metadata, extracted frame samples, model training code, FastAPI inference code, and command-line prediction scripts.

## Features

- Extracts representative frames from videos using OpenCV.
- Builds labels from DeepFake Detection Challenge-style metadata.
- Trains a binary ResNet-18 classifier with PyTorch transfer learning.
- Saves the best checkpoint as `deepfake_model.pth`.
- Supports single-video and folder-based video prediction.
- Provides a FastAPI `/predict/` endpoint for uploaded videos.

## Repository Layout

```text
.
├── extracted_frames/        # Sample extracted frames named with REAL/FAKE labels
├── docs/
│   └── SUBMISSION_CHECKLIST.md
├── extract_frames.py        # Extract one frame per source video from metadata
├── main.py                  # FastAPI video prediction endpoint
├── metadata.json            # Source video metadata and labels
├── predict_frames.py        # Predict one video from sampled frames
├── predict_multivideo.py    # Predict every .mp4 in test_videos/
├── requirements.txt         # Python dependencies
└── train_model.py           # Train the ResNet-18 classifier
```

## Dataset Notes

The tracked `extracted_frames/` folder contains sample frames derived from labeled videos. The full training videos are intentionally not committed because video datasets and trained model files are large.

The scripts support either of these layouts:

```text
extracted_frames/
metadata.json
```

or:

```text
data/
├── extracted_frames/
├── metadata.json
└── train_sample_videos/
```

Use the second layout when you have the full video dataset locally and want to regenerate frames.

## Setup

Use Python 3.10 or newer.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

On Windows:

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

## Train the Model

Train from the sample frame dataset:

```bash
python train_model.py
```

The training script:

- reads frames from `extracted_frames/` or `data/extracted_frames/`;
- infers labels from filenames containing `REAL` or `FAKE`;
- fine-tunes the final ResNet-18 block and classifier head;
- writes the best checkpoint to `deepfake_model.pth`.

Model checkpoints are ignored by Git because they can be large. Keep the trained `deepfake_model.pth` locally or share it separately when required by a reviewer.

## Regenerate Frames

If you have the source videos locally, place them in:

```text
data/train_sample_videos/
```

and place the metadata at:

```text
data/metadata.json
```

Then run:

```bash
python extract_frames.py
```

The script writes labeled frames to `data/extracted_frames/`.

## Predict a Video

After training or placing a compatible `deepfake_model.pth` in the project root, call the helper from Python:

```python
from pathlib import Path
from predict_frames import predict_video

predict_video(Path("test_videos/sample.mp4"))
```

For batch prediction, place `.mp4` files in `test_videos/` and run:

```bash
python predict_multivideo.py
```

## Run the API

After a model checkpoint exists:

```bash
uvicorn main:app --reload
```

Send a video file to:

```text
POST /predict/
```

The response contains:

```json
{
  "label": "REAL",
  "confidence": 92.35
}
```

## Current Limitations

- The repository does not include the original video dataset or trained model checkpoint.
- The included frames are a compact sample suitable for code review and pipeline validation, not a production-scale dataset.
- Model quality depends on the training dataset size, class balance, and preprocessing choices.

## Team

- K. Sai Uma Shankar
- G. Ram Trilok
- A. Shiva Krishna
- R. Navaneeth
- G. Manideep
