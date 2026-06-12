import streamlit as st
import cv2
import numpy as np
from PIL import Image
import os
from ocr_handler import TextRecognizer

st.set_page_config(page_title="Text Recognition App", layout="wide")

st.title("📝 Text Recognition - Letters, Numbers & Symbols")
st.write("Upload an image containing text (digits, letters, symbols) to recognize it instantly!")

# Initialize OCR
@st.cache_resource
def load_recognizer():
    return TextRecognizer()

recognizer = load_recognizer()

# Create tabs
tab1, tab2 = st.tabs(["📸 Recognize Text", "ℹ️ About"])

with tab1:
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Upload Image")
        uploaded_file = st.file_uploader(
            "Choose an image with text",
            type=["png", "jpg", "jpeg"],
            help="Upload a clear image of handwritten or printed text"
        )
    
    with col2:
        st.subheader("Recognition Settings")
        recognition_type = st.radio(
            "What do you want to recognize?",
            ["Single Word", "Multiple Lines", "Paragraph"],
            help="Choose based on your image content"
        )
    
    if uploaded_file is not None:
        # Display uploaded image
        image = Image.open(uploaded_file)
        st.image(image, caption="Uploaded Image", use_column_width=True)
        
        # Save temp file for processing
        with open("temp_image.jpg", "wb") as f:
            f.write(uploaded_file.getbuffer())
        
        # Recognize text
        st.info("🔄 Processing image... Please wait")
        
        if recognition_type == "Single Word":
            recognized_text, confidence = recognizer.recognize_word("temp_image.jpg")
            
            col1, col2 = st.columns(2)
            with col1:
                st.success(f"**Recognized Text:**\n# {recognized_text}")
            with col2:
                st.metric("Confidence", f"{confidence*100:.1f}%")
            
        else:  # Multiple Lines or Paragraph
            results, full_text = recognizer.recognize_paragraph("temp_image.jpg")
            
            st.success(f"**Full Recognized Text:**")
            st.text_area("Recognized Content:", value=full_text, height=150, disabled=True)
            
            if results:
                st.subheader("Character-by-Character Breakdown:")
                breakdown_col1, breakdown_col2, breakdown_col3 = st.columns(3)
                
                for i, item in enumerate(results):
                    if i % 3 == 0:
                        breakdown_col1.metric(f"Text: {item['text']}", f"{item['confidence']*100:.1f}%")
                    elif i % 3 == 1:
                        breakdown_col2.metric(f"Text: {item['text']}", f"{item['confidence']*100:.1f}%")
                    else:
                        breakdown_col3.metric(f"Text: {item['text']}", f"{item['confidence']*100:.1f}%")
        
        # Clean up
        if os.path.exists("temp_image.jpg"):
            os.remove("temp_image.jpg")

with tab2:
    st.markdown("""
    ### About This App
    
    **Features:**
    - ✅ Recognizes **Letters** (A-Z, a-z)
    - ✅ Recognizes **Numbers** (0-9)
    - ✅ Recognizes **Symbols** (.,!?;: etc.)
    - ✅ Works with **handwritten** text
    - ✅ Works with **printed** text
    - ✅ Real-time processing
    
    ### How to Use:
    1. Upload an image containing text
    2. Choose recognition type (word/lines/paragraph)
    3. Click upload and wait for results
    4. View recognized text and confidence scores
    
    ### Supported Symbols:
    Punctuation: . , ! ? ; : ' " - ( ) [ ] { }
    Math: + - × ÷ = < >
    Special: @ # $ % & * / \\ ~
    
    ### Tips for Best Results:
    - Use clear, high-contrast images
    - Ensure text is well-lit
    - Avoid blurry photos
    - For handwritten text, write clearly
    
    ### Technology:
    - **Model:** EasyOCR (Pre-trained)
    - **Framework:** TensorFlow + Streamlit
    - **Support:** English text
    
    ### Coming Soon:
    - Multi-language support (Hindi, Spanish, etc.)
    - Spell-check and auto-correction
    - Batch processing
    - API endpoint
    """)
    
    st.divider()
    st.info("Made with ❤️ by CodeAlpha")