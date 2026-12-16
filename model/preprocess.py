import numpy as np
import cv2
from PIL import Image


def preprocess(image):
    if isinstance(image, Image.Image):
        image = image.convert("RGB")
        image = np.array(image)
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    elif isinstance(image, np.ndarray):
        image = image
    return image
