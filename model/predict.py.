from pathlib import Path
from ultralytics import YOLO
from model.preprocess import preprocess

def load_model():
    return YOLO(r"C:\ai__\Traffic-Light-Detection_pro\best.pt")


def predict(model, image, conf=0.1):
    image = preprocess(image)
    result = model(image, conf=conf, verbose=False)
    return result[0]
