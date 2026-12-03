import os
import json
import time
import numpy as np
import streamlit as st
import tensorflow as tf
from PIL import Image
from src.gradcam import make_gradcam_heatmap, overlay_heatmap

st.set_page_config(page_title="Eye Disease AI Dashboard", page_icon="👁️", layout="wide")

@st.cache_resource
def load_models():
    with open("models/class_names.json", "r") as f:
        class_names = json.load(f)

    interpreter = tf.lite.Interpreter(model_path="models/model_quant.tflite")
    interpreter.allocate_tensors()

    keras_model = tf.keras.models.load_model("models/mobilenet_eye.keras")
    return interpreter, keras_model, class_names

interpreter, keras_model, class_names = load_models()
input_details = interpreter.get_input_details()
output_details = interpreter.get_output_details()

st.title("👁️ Eye Disease Classification & Edge Inference Dashboard")
st.caption("TFLite Quantized MobileNetV2 • Real-time Latency & Grad-CAM Explainability")

uploaded_file = st.file_uploader("Upload an Eye Image (JPG / PNG)", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file).convert("RGB")
    img_resized = image.resize((224, 224))
    img_rgb = np.array(img_resized)

    # Preprocess identically to MobileNetV2 training (-1 to +1 range)
    img_input = np.expand_dims((img_rgb.astype(np.float32) / 127.5) - 1.0, axis=0)

    # Fast TFLite Inference
    t0 = time.perf_counter()
    interpreter.set_tensor(input_details[0]["index"], img_input)
    interpreter.invoke()
    probs = interpreter.get_tensor(output_details[0]["index"])[0]
    latency_ms = (time.perf_counter() - t0) * 1000

    pred_idx = int(np.argmax(probs))
    pred_label = class_names[pred_idx]
    confidence = probs[pred_idx] * 100
    tflite_size_mb = os.path.getsize("models/model_quant.tflite") / (1024 * 1024)

    # Top Metrics Row
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Prediction", pred_label)
    col2.metric("Confidence", f"{confidence:.2f}%")
    col3.metric("Inference Latency", f"{latency_ms:.2f} ms")
    col4.metric("TFLite Model Size", f"{tflite_size_mb:.2f} MB")

    st.divider()

    # Side-by-Side Original Image & Grad-CAM Heatmap
    heatmap = make_gradcam_heatmap(img_input, keras_model, pred_idx)
    overlay_img = overlay_heatmap(img_rgb, heatmap)

    img_col1, img_col2 = st.columns(2)
    with img_col1:
        st.subheader("Uploaded Eye Image")
        st.image(img_rgb, use_container_width=True)
    with img_col2:
        st.subheader("Grad-CAM Attention Heatmap")
        st.image(overlay_img, use_container_width=True)

    # Probability Breakdown Across All 5 Classes
    st.subheader("Class Probability Breakdown")
    prob_dict = {class_names[i]: float(probs[i]) for i in range(len(class_names))}
    st.bar_chart(prob_dict)

    st.info("⚠️ Disclaimer: This tool is an educational AI prototype and must not be used for clinical diagnosis.")