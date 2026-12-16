from pathlib import Path
from ultralytics import YOLO
from model.preprocess import preprocess

def load_model():
    model_path = Path(__file__).resolve().parent.parent / "best.pt"
    return YOLO(str(model_path))

def predict(model, image, conf=0.5):
    image = preprocess(image)
    result = model(image, conf=conf, verbose=False)
    return result[0]
