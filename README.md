# 🚦 Traffic Light Detection

## Project Overview
This project focuses on detecting and classifying traffic lights using Computer Vision Model.
The model was trained using YOLOv8n on the LISA Traffic Light Dataset to detect three traffic light classes: Green, Red, and Yellow.
The project also includes an  Streamlit application for detecting traffic lights in images, camera photos, and videos, with live webcam support.

## Dataset
The dataset contains three classes:
- GREEN
- RED
- YELLOW

Dataset Source: [Roboflow - LISA Traffic Light](https://app.roboflow.com/omar-abass/lisa-traffic-light-y8v1p-nmdvn/1)

## Model Training
- Architecture: YOLOv8n
- Epochs: 30
- Image Size: 640
- Batch Size: 8

## Test Results

| Metric | Score |
|---|---:|
| Precision | 95.31% |
| Recall | 92.17% |
| mAP50 | 94.99% |
| mAP50-95 | 66.00% |

## Application Features
- Image Upload Detection.
- Camera Photo Detection.
- Video Upload Detection.
- Live Webcam Detection.
- Confidence Score Display.
- Detection Results Table.
- Download Detection Images.
##  Demo

[Try the app here](https://traffic-light-detectionproject-ga3fzyr5bmrur5c9czwdv8.streamlit.app/)

## Application Screenshot

![Traffic Light Detection App](app_screenshot.png)

## Model Test image

![Traffic Light Detection App](test_model_img.png)

## Project Structure

```text
Traffic-Light-Detection/
│
├── app.py
├── best.pt
├── requirements.txt
├── README.md
├── CONTRIBUTIONS.md
├── traffic-light-detection-project.ipynb
├── test_demo.ipynb
│
├── model/
│   ├── __init__.py
│   ├── predict.py
│   └── preprocess.py
│
├── img/
│   └── traffic_light.jpg
│
└── .streamlit/
    └── config.toml
```

## Installation and Usage

1. Clone the repository:

```bash
git clone https://github.com/omar200704/Traffic-Light-Detection_project.git
```

2. Install the required libraries:

```bash
pip install -r requirements.txt
```

3. Run the Streamlit application:

```bash
streamlit run app.py
```

## Classes

The model detects:
- 🟢 Green Traffic Light
- 🔴 Red Traffic Light
- 🟡 Yellow Traffic Light

## Team Contributions

See [CONTRIBUTIONS.md](CONTRIBUTIONS.md) for team members' contributions.
