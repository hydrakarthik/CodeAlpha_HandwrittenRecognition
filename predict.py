import cv2
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.models import load_model
import os

# Load model
model_path = "digit_model.h5"
if not os.path.exists(model_path):
    print(f"Error: {model_path} not found. Please run train.py first.")
    exit(1)

model = load_model(model_path)

# Load and preprocess image
img_path = "SEE.png"
if not os.path.exists(img_path):
    print(f"Error: {img_path} not found.")
    exit(1)

img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)

img = cv2.resize(img, (28, 28))
img = 255 - img

img = img / 255.0
img = img.reshape(1, 28, 28, 1)

# Predict
prediction = model.predict(img)
digit = np.argmax(prediction)

# Display result
plt.imshow(img.reshape(28, 28), cmap="gray")
plt.title(f"Predicted Digit: {digit}")
plt.show()

print("Predicted Digit:", digit)