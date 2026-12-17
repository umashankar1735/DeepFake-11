from __future__ import annotations

from pathlib import Path
import uvicorn
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from detector import analyze_image_bytes, analyze_video_bytes, get_engine_status

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
VIDEO_EXTS = {".mp4", ".mov", ".avi", ".mkv", ".webm"}

app = FastAPI(title="DeepFakeDetect++ API", version="1.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
def health():
    return {"status": "ok", **get_engine_status()}


@app.post("/predict/")
async def predict(file: UploadFile = File(...)):
    ext = Path(file.filename or "upload.mp4").suffix.lower()
    raw = await file.read()
    if not raw:
        raise HTTPException(status_code=400, detail="Empty file uploaded.")

    if ext in IMAGE_EXTS:
        res = analyze_image_bytes(raw)
        if "error" in res:
            raise HTTPException(status_code=422, detail=res["error"])
        return {
            "media_type": "image",
            "label": res["label"],
            "confidence": res["confidence"],
            "suspicion_score": res["suspicion_score"],
            "face_detected": res["face_detected"],
            "resnet_fake_prob": res["resnet_fake_prob"],
            "forensic_fake_prob": res["forensic_fake_prob"],
            "metrics": res["metrics"],
        }

    if ext in VIDEO_EXTS or not ext:
        res = analyze_video_bytes(raw, suffix=ext or ".mp4")
        if "error" in res:
            raise HTTPException(status_code=422, detail=res["error"])
        return {
            "media_type": "video",
            "label": res["label"],
            "confidence": res["confidence"],
            "suspicion_score": res["suspicion_score"],
            "frames_analyzed": res["frames_analyzed"],
            "fake_frame_votes": res["fake_frame_votes"],
            "real_frame_votes": res["real_frame_votes"],
        }

    raise HTTPException(status_code=400, detail=f"Unsupported file format: {ext}")


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
