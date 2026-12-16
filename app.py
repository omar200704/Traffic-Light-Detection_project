import cv2
import streamlit as st
from PIL import Image
import pandas as pd
import time
import tempfile
import os
from io import BytesIO
from streamlit_webrtc import webrtc_streamer
import av
from model.predict import load_model, predict

st.header("AI TRAFFIC LIGHT DETECTION APP")
st.caption("Detect Green, Red and Yellow Traffic Lights")
with st.sidebar:
    st.title("About App 🚦")
    st.image("img/isometric-traffic-light-on-background-free-vector.jpg", width=400)
    st.write("Traffic Light Detection project")
    st.divider()
    st.subheader("Traffic Light Classes")
    st.write("🟢 GREEN")
    st.write("🔴 RED")
    st.write("🟡 YELLOW")
    st.divider()
    st.subheader("Made by :")
    st.write("💠 Omar Abass")
    st.write("💠 Rawda Elnagar")

@st.cache_resource
def get_model():
    return load_model()

model = get_model()

mode = st.radio("Choose Input Type", ["Image Upload", "Camera Photo", "Video Upload", "Live Webcam"], horizontal=True)
conf = st.slider("Confidence", 0.1, 0.9, 0.1, 0.05)


if mode == "Image Upload":
    file = st.file_uploader("Upload Your Image", ["png", "jpg", "jpeg"])
    if file:
        try:
            img = Image.open(file)
            st.image(img)
            if st.button("Detect", key="image_detect"):
                start = time.time()
                with st.spinner("Detecting Traffic Lights..."):
                    r = predict(model, img, conf)
                end = time.time()
                img_r = cv2.cvtColor(r.plot(), cv2.COLOR_BGR2RGB)
                st.image(img_r)
                buf = BytesIO()
                Image.fromarray(img_r).save(buf, format="png")
                st.metric("Detected Traffic Lights 🚦", len(r.boxes))
                st.write(f"Time Of Process: {end-start:.2f} sec")

                if len(r.boxes) == 0:
                    st.warning("No Traffic Lights Detected!")
                else:
                    data = []
                    for n in range(len(r.boxes)):
                        data.append([n+1,r.names[int(r.boxes.cls[n])],round(r.boxes.conf[n].item()*100, 2)])
                    df = pd.DataFrame(data, columns=['Number','Color','Confidence'])
                    st.dataframe(df,hide_index=True)

                st.download_button(
                    label="Download Detection Image",
                    data=buf.getvalue(),
                    file_name="traffic_light_detection.png",
                    mime="image/png"
                )
        except Exception as e:
            st.error(f"Image Detection Error: {e}")


elif mode == "Camera Photo":
    camera_file = st.camera_input("Take a picture 📸")
    if camera_file:
        try:
            img = Image.open(camera_file)
            st.image(img)
            if st.button("Detect", key="camera_detect"):
                start = time.time()
                with st.spinner("Detecting Traffic Lights..."):
                    r = predict(model, img, conf)
                end = time.time()
                img_r = cv2.cvtColor(r.plot(), cv2.COLOR_BGR2RGB)
                st.image(img_r)
                buf = BytesIO()
                Image.fromarray(img_r).save(buf, format="png")
                st.metric("Detected Traffic Lights 🚦", len(r.boxes))
                st.write(f"Time Of Process: {end-start:.2f} sec")

                if len(r.boxes) == 0:
                    st.warning("No Traffic Lights Detected!")
                else:
                    data = []
                    for n in range(len(r.boxes)):
                        data.append([n+1,r.names[int(r.boxes.cls[n])],round(r.boxes.conf[n].item()*100, 2)])
                    df = pd.DataFrame(data, columns=['Number','Color','Confidence'])
                    st.dataframe(df,hide_index=True)

                st.download_button(
                    label="Download Detection Image",
                    data=buf.getvalue(),
                    file_name="traffic_light_detection.png",
                    mime="image/png"
                )
        except Exception as e:
            st.error(f"Camera Detection Error: {e}")


elif mode == "Video Upload":
    video_file = st.file_uploader("Upload Your Video", ["mp4", "avi", "mov"])
    if video_file:
        if st.button("Start Video Detection"):
            suffix = "." + video_file.name.split(".")[-1]
            with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temp:
                temp.write(video_file.read())
                video_path = temp.name
            cap = None
            try:
                cap = cv2.VideoCapture(video_path)
                if cap.isOpened():
                    video_display = st.empty()
                    progress_bar = st.progress(0)
                    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                    frame_count = 0
                    start = time.time()
                    with st.spinner("Processing Video..."):
                        while cap.isOpened():
                            ok, frame = cap.read()
                            if not ok:
                                break
                            r = predict(model, frame, conf)
                            img_r = cv2.cvtColor(r.plot(), cv2.COLOR_BGR2RGB)
                            video_display.image(img_r)
                            frame_count += 1
                            if total_frames > 0:
                                progress = min(frame_count / total_frames, 1.0)
                                progress_bar.progress(progress)
                    cap.release()
                    end = time.time()
                    progress_bar.progress(1.0)
                    st.success("Video Processing Completed!")
                    st.write(f"Video Processing Time: {end-start:.2f} sec")
                    st.write(f"Total Frames Processed: {frame_count}")
                else:
                    st.error("Cannot Open Video! Please Upload a Valid Video.")
            except Exception as e:
                st.error(f"Video Processing Error: {e}")
            finally:
                if cap is not None:
                    cap.release()
                if os.path.exists(video_path):
                    os.remove(video_path)


elif mode == "Live Webcam":
    st.subheader("Live Traffic Light Detection 📷")
    def video_frame_callback(frame):
        img = frame.to_ndarray(format="bgr24")
        r = predict(model, img, conf)
        result = r.plot()
        return av.VideoFrame.from_ndarray(result, format="bgr24")
    webrtc_streamer(key="traffic-light", video_frame_callback=video_frame_callback)
