import streamlit as st
from ultralytics import YOLO
from PIL import Image
import numpy as np
import cv2

st.set_page_config(page_title="Object Detection & Tracking", page_icon="👁️", layout="centered")

st.title("👁️ AI Object Detection & Tracking Tool")
st.write("CodeAlpha Artificial Intelligence Internship — Task 4")
st.caption("Upload an image to detect objects using YOLOv8.")

# Load YOLOv8 nano model (fast & lightweight)
@st.cache_resource
def load_model():
    return YOLO("yolov8n.pt")

model = load_model()

confidence = st.slider("Confidence Threshold", min_value=0.1, max_value=1.0, value=0.4, step=0.05)

uploaded_file = st.file_uploader("Upload an image (JPG, JPEG, PNG)", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    st.subheader("Original Image")
    st.image(image, use_container_width=True)

    if st.button("Detect Objects", type="primary"):
        with st.spinner("Detecting objects..."):
            img_array = np.array(image)
            results = model.predict(img_array, conf=confidence)
            
            # Plot bounding boxes on the image
            annotated_img = results[0].plot()
            annotated_img_rgb = cv2.cvtColor(annotated_img, cv2.COLOR_BGR2RGB)

            st.subheader("Detected Objects")
            st.image(annotated_img_rgb, use_container_width=True)

            # Display detected object counts
            boxes = results[0].boxes
            if len(boxes) > 0:
                class_ids = boxes.cls.cpu().numpy().astype(int)
                names = results[0].names
                counts = {}
                for cid in class_ids:
                    label = names[cid]
                    counts[label] = counts.get(label, 0) + 1

                st.subheader("Summary of Detections")
                for label, count in counts.items():
                    st.write(f"- **{label.capitalize()}**: {count}")
            else:
                st.info("No objects detected above the selected confidence threshold.")
