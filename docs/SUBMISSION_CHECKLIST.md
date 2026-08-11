# TrainPlex Submission Checklist

Use this checklist before sending the repository for review.

## Ownership

- Confirm the repository is personal/student work and not employer or client code.
- Confirm every teammate listed in the README agrees to the submission terms.
- Do not submit private datasets, credentials, paid assets, or third-party files without rights to share them.

## Repository Quality

- README explains the actual code in the repository.
- Dependencies are listed in `requirements.txt`.
- Large files such as videos, checkpoints, virtual environments, and temporary outputs are ignored.
- The project can be inspected without requiring the original video dataset.

## What To Mention

- The project implements a deepfake detection workflow using frame extraction, PyTorch transfer learning, and video-level aggregation.
- The repository includes sample extracted frames and metadata for review.
- Trained model artifacts are intentionally excluded from Git and can be regenerated with `python train_model.py`.

## Suggested Submission Note

This is a personal academic ML project for deepfake detection. It includes frame extraction, labeled sample frames, ResNet-18 transfer-learning training code, video prediction scripts, and a FastAPI inference endpoint. Large source videos and trained checkpoints are not committed, but the workflow can regenerate the model from locally available data.
