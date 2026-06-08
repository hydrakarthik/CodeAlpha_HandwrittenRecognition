import streamlit as st
import cv2
import numpy as np
from tensorflow.keras.models import load_model
import os

# Load model with error handling
model_path = "digit_model.h5"
if not os.path.exists(model_path):
    st.error(f"Model file '{model_path}' not found. Please run train.py first to train the model.")
    st.stop()

model = load_model(model_path)

st.title("CodeAlpha_HandwrittenRecognition")
st.write("Upload an image of a handwritten digit to get predictions")

uploaded_file = st.file_uploader(
    "Upload a digit image",
    type=["png", "jpg", "jpeg"]
)

if uploaded_file is not None:

    file_bytes = np.asarray(
        bytearray(uploaded_file.read()),
        dtype=np.uint8
    )

    img = cv2.imdecode(file_bytes, cv2.IMREAD_GRAYSCALE)

    img = cv2.resize(img, (28, 28))
    img = cv2.bitwise_not(img)

    st.image(img, caption="Uploaded Image (Processed)")

    img = img / 255.0
    img = img.reshape(1, 28, 28, 1)

    prediction = model.predict(img)

    digit = np.argmax(prediction)
    confidence = np.max(prediction) * 100

    st.success(f"Predicted Digit: {digit}")
    st.info(f"Confidence: {confidence:.2f}%")