import easyocr
import cv2
import numpy as np
from PIL import Image
import os

class TextRecognizer:
    def __init__(self):
        """Initialize EasyOCR reader for English text"""
        print("Loading OCR model...")
        self.reader = easyocr.Reader(['en'], gpu=False)
        print("OCR model loaded successfully!")
    
    def recognize_word(self, image_path_or_array):
        """
        Recognize text from image
        Returns: (recognized_text, average_confidence)
        """
        try:
            # Handle both file path and numpy array
            if isinstance(image_path_or_array, str):
                img = cv2.imread(image_path_or_array)
            else:
                img = image_path_or_array
            
            if img is None:
                return "Error: Could not read image", 0
            
            # Recognize text
            results = self.reader.readtext(img)
            
            if not results:
                return "No text detected", 0
            
            # Extract text and confidence
            recognized_text = ""
            total_confidence = 0
            
            for detection in results:
                text = detection[1]
                confidence = detection[2]
                recognized_text += text + " "
                total_confidence += confidence
            
            avg_confidence = total_confidence / len(results) if results else 0
            
            return recognized_text.strip(), avg_confidence
        
        except Exception as e:
            return f"Error: {str(e)}", 0
    
    def recognize_paragraph(self, image_path_or_array):
        """
        Recognize full paragraph with detailed info
        """
        try:
            if isinstance(image_path_or_array, str):
                img = cv2.imread(image_path_or_array)
            else:
                img = image_path_or_array
            
            if img is None:
                return [], "Error: Could not read image"
            
            # Recognize text
            results = self.reader.readtext(img)
            
            if not results:
                return [], "No text detected"
            
            # Format results with confidence
            formatted_results = []
            full_text = ""
            
            for detection in results:
                text = detection[1]
                confidence = detection[2]
                bbox = detection[0]
                
                formatted_results.append({
                    'text': text,
                    'confidence': confidence,
                    'bbox': bbox
                })
                full_text += text + " "
            
            return formatted_results, full_text.strip()
        
        except Exception as e:
            return [], f"Error: {str(e)}"
