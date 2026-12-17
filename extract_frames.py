from __future__ import annotations

import json
import os
from pathlib import Path

import cv2

BASE_DIR = Path(__file__).resolve().parent


def main():
    metadata_path = BASE_DIR / "data" / "metadata.json"
    if not metadata_path.exists():
        metadata_path = BASE_DIR / "metadata.json"

    dataset_dir = BASE_DIR / "data" / "train_sample_videos"
    output_dir = BASE_DIR / "data" / "extracted_frames"

    if not metadata_path.exists():
        print(f"ERROR: metadata.json not found at {metadata_path}")
        return 1

    if not dataset_dir.exists():
        print(f"ERROR: video dataset folder not found at {dataset_dir}")
        return 1

    os.makedirs(output_dir, exist_ok=True)
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))

    for video_file, info in metadata.items():
        label = info["label"]
        video_path = dataset_dir / video_file
        if not video_path.exists():
            print(f"Missing: {video_file}")
            continue

        cap = cv2.VideoCapture(str(video_path))
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
        target_frame = min(30, max(0, total // 2))
        cap.set(cv2.CAP_PROP_POS_FRAMES, target_frame)
        success, frame = cap.read()
        cap.release()

        if success and frame is not None:
            output_path = output_dir / f"{Path(video_file).stem}_{label}.jpg"
            cv2.imwrite(str(output_path), frame)
            print(f"Saved: {output_path}")
        else:
            print(f"Failed: {video_file}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
