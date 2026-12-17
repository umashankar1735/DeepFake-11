from __future__ import annotations

from pathlib import Path
import sys

from detector import analyze_video_bytes

BASE_DIR = Path(__file__).resolve().parent


def predict_video(video_path: Path, max_frames: int = 12):
    path = Path(video_path)
    if not path.exists():
        print(f"Video not found: {path}")
        return None

    res = analyze_video_bytes(path.read_bytes(), suffix=path.suffix or ".mp4", max_frames=max_frames)
    if "error" in res:
        print(f"Error analyzing {path.name}: {res['error']}")
        return res

    print(
        f"{path.name}: {res['label']} | Suspicion: {res['suspicion_score']}/100 | "
        f"Confidence: {res['confidence']:.2f}% ({res['localized_frames']}/{res['frames_analyzed']} face-localized frames)"
    )
    return res


if __name__ == "__main__":
    if len(sys.argv) > 1:
        predict_video(Path(sys.argv[1]))
    else:
        print("Usage: python predict_frames.py <path_to_video.mp4>")
