from __future__ import annotations

from pathlib import Path
import sys

from detector import analyze_video_bytes

BASE_DIR = Path(__file__).resolve().parent
VIDEO_FOLDER = BASE_DIR / "test_videos"


def predict_video(video_path: Path, max_frames: int = 12):
    path = Path(video_path)
    res = analyze_video_bytes(path.read_bytes(), suffix=path.suffix or ".mp4", max_frames=max_frames)
    if "error" in res:
        return f"ERROR: {res['error']}", 0.0
    return res["label"], res["confidence"]


def run_batch(folder: Path = VIDEO_FOLDER):
    if not folder.exists():
        print(f"Test video folder not found: {folder}")
        return
    videos = sorted(p for p in folder.iterdir() if p.suffix.lower() in {".mp4", ".mov", ".avi", ".mkv"})
    if not videos:
        print(f"No video files found in {folder}")
        return
    for vp in videos:
        label, confidence = predict_video(vp)
        print(f"{vp.name}: {label} ({confidence:.2f}% confidence)")


if __name__ == "__main__":
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else VIDEO_FOLDER
    run_batch(target)
