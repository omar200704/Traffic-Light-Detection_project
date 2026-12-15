# Traffic Light Detection Using YOLOv8

## Project Overview
This project focuses on detecting and classifying traffic lights using Deep Learning and Computer Vision.

The model was trained using YOLOv8n and the LISA Traffic Light Dataset.

## Dataset
The dataset contains three classes:
- GREEN
- RED
- YELLOW

Dataset Source: [Roboflow - LISA Traffic Light](https://app.roboflow.com/omar-abass/lisa-traffic-light-y8v1p-nmdvn/1)

## Model
- Architecture: YOLOv8n
- Epochs: 50
- Image Size: 640
- Batch Size: 8

## Test Results

| Metric | Score |
|---|---:|
| Precision | 95.31% |
| Recall | 92.17% |
| mAP50 | 94.99% |
| mAP50-95 | 66.00% |

## Project Files
- `Traffic_Light_Detection.ipynb`: Data analysis, preprocessing, training, and evaluation.
- `best.pt`: Trained YOLOv8 model.

## Classes
The model detects:
- Green Traffic Light
- Red Traffic Light
- Yellow Traffic Light

