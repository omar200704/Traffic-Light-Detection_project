import cv2
import gradio as gr
from ultralytics import YOLO

model = YOLO("best (1).pt")

def detect_image(image):
    if image is None:
        return None
    bgr_image = image[:, :, ::-1]
    results = model.predict(source=bgr_image, conf=0.4)
    annotated_img = results[0].plot()
    return annotated_img[:, :, ::-1]

def detect_video(video_path):
    if video_path is None:
        return None
    cap = cv2.VideoCapture(video_path)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0

    output_path = "detected_traffic.mp4"
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    while cap.isOpened():
        ret, frame = cap.read()
        if not ret:
            break
        results = model.predict(source=frame, conf=0.4, verbose=False)
        annotated_frame = results[0].plot()
        out.write(annotated_frame)

    cap.release()
    out.release()
    return output_path

with gr.Blocks(title="Traffic Light Detection") as demo:
    gr.Markdown("# Traffic Light Detection System")
    gr.Markdown("Upload an image or video to detect traffic lights and their states.")

    with gr.Tab("Image"):
        with gr.Row():
            img_input = gr.Image(type="numpy", label="Input Image")
            img_output = gr.Image(type="numpy", label="Detected Result")
        img_btn = gr.Button("Detect Traffic Light", variant="primary")
        img_btn.click(fn=detect_image, inputs=img_input, outputs=img_output)

    with gr.Tab("Video"):
        with gr.Row():
            vid_input = gr.Video(label="Input Video")
            vid_output = gr.Video(label="Output Video")
        vid_btn = gr.Button("Run on Video", variant="primary")
        vid_btn.click(fn=detect_video, inputs=vid_input, outputs=vid_output)

demo.launch()
