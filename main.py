import uvicorn
from fastapi import FastAPI, File, UploadFile
from fastapi.middleware.cors import CORSMiddleware
import torch
from torchvision import transforms
from PIL import Image
import cv2
import os
import shutil
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / "deepfake_model.pth"
LEGACY_MODEL_PATH = BASE_DIR / "deepfake_model.pkl"


def load_model():
    from torchvision import models

    model = models.resnet18(weights=None)
    model.fc = torch.nn.Linear(model.fc.in_features, 2)

    if MODEL_PATH.exists():
        model.load_state_dict(torch.load(MODEL_PATH, map_location=torch.device("cpu")))
    elif LEGACY_MODEL_PATH.exists():
        import joblib

        model = joblib.load(LEGACY_MODEL_PATH)
    else:
        raise FileNotFoundError(
            f"Model checkpoint not found. Train the model first or add {MODEL_PATH.name}."
        )

    model.eval()
    return model


model = load_model()

transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor()
])

app = FastAPI()

# Allow CORS for frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Replace * with your React app URL for security
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def extract_frame(video_path, frame_number=30):
    cap = cv2.VideoCapture(str(video_path))
    cap.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
    success, frame = cap.read()
    cap.release()
    if success:
        frame_path = BASE_DIR / "temp_frame.jpg"
        cv2.imwrite(str(frame_path), frame)
        return frame_path
    return None


def predict_image(image_path):
    image = Image.open(image_path).convert("RGB")
    image = transform(image).unsqueeze(0)
    with torch.no_grad():
        output = model(image)
        probabilities = torch.nn.functional.softmax(output, dim=1)
        prediction = torch.argmax(probabilities, dim=1).item()
        confidence = probabilities[0][prediction].item()
    return ("FAKE" if prediction == 1 else "REAL", confidence)


@app.post("/predict/")
async def predict(file: UploadFile = File(...)):
    temp_video_dir = BASE_DIR / "temp_videos"
    temp_video_dir.mkdir(exist_ok=True)
    
    video_path = temp_video_dir / file.filename
    with open(video_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    frame_path = extract_frame(video_path)
    if frame_path:
        label, confidence = predict_image(frame_path)
        os.remove(frame_path)
        os.remove(video_path)
        return {"label": label, "confidence": round(confidence * 100, 2)}
    else:
        return {"error": "Frame extraction failed"}


if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
