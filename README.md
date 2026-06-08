# CodeAlpha - Handwritten Digit Recognition

A machine learning project that recognizes handwritten digits using deep learning and provides an interactive web interface.

## 📋 Overview

This project implements a Convolutional Neural Network (CNN) to classify handwritten digits (0-9) using the MNIST dataset. It includes:
- **train.py** - Model training script using TensorFlow/Keras
- **predict.py** - Command-line prediction tool
- **app.py** - Interactive Streamlit web interface

## 🚀 Features

- Deep learning model trained on MNIST dataset (~99% accuracy)
- Convolutional Neural Network (CNN) architecture
- Real-time digit prediction
- Web-based user interface (Streamlit)
- Batch processing capability

## 📦 Requirements

- Python 3.8+
- TensorFlow 2.10+
- Streamlit
- OpenCV
- NumPy
- Matplotlib

## 🔧 Installation

1. Clone the repository:
```bash
git clone https://github.com/yourusername/CodeAlpha_HandwrittenRecognition.git
cd CodeAlpha_HandwrittenRecognition
```

2. Create a virtual environment:
```bash
python -m venv .venv
# On Windows
.venv\Scripts\activate
# On macOS/Linux
source .venv/bin/activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

4. Train the model (optional - downloads MNIST dataset):
```bash
python train.py
```

## 💻 Usage

### Web Interface (Recommended)
```bash
streamlit run app.py
```
Then upload an image of a handwritten digit to get predictions.

### Command Line
```bash
python predict.py
```
Predicts the digit in `SEE.png`

## 📊 Model Details

The CNN architecture includes:
- Conv2D layer (32 filters) + MaxPooling
- Conv2D layer (64 filters) + MaxPooling
- Flatten layer
- Dense layer (128 units, ReLU)
- Output layer (10 units, Softmax)

Trained with:
- Optimizer: Adam
- Loss: Sparse Categorical Crossentropy
- Epochs: 5

## 📝 Project Structure

```
.
├── train.py          # Model training script
├── predict.py        # Prediction script
├── app.py            # Streamlit web app
├── requirements.txt  # Python dependencies
├── README.md         # This file
└── .gitignore        # Git ignore rules
```

## 🎯 Next Steps

- [ ] Improve model accuracy with more epochs and data augmentation
- [ ] Add data augmentation for better generalization
- [ ] Deploy on cloud platform (Heroku, AWS, etc.)
- [ ] Add batch prediction functionality
- [ ] Create REST API endpoint

## 📄 License

MIT License

## 👨‍💻 Author

CodeAlpha

## 📧 Contact

For questions or issues, please open an issue on GitHub.
