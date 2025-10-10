import cv2
import numpy as np
import os
import joblib

from feature_extraction_pipeline import LettuceFeatureExtractor

IMG_SIZE = 128
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
MODELS_DIR = os.path.join(PROJECT_ROOT, "models")
MODEL_PATH = os.path.join(MODELS_DIR, "feature_based_classifier.pkl")
EXTRACTOR_PATH = os.path.join(MODELS_DIR, "feature_extractor.pkl")

class_names = ["Fresh Water", "Contaminated"]

# Path to a test image (change this to any image you want to test)
test_img_path = os.path.join(PROJECT_ROOT, "data", "fresh_water", "h3.jpg")

# Load artifacts
model = joblib.load(MODEL_PATH)
extractor = joblib.load(EXTRACTOR_PATH)

# Read and prepare image
img = cv2.imread(test_img_path)
img = cv2.cvtColor(cv2.resize(img, (IMG_SIZE, IMG_SIZE)), cv2.COLOR_BGR2RGB)

# Extract features and predict
features = extractor.extract_all_features(img).reshape(1, -1)
probs = model.predict_proba(features)[0]
class_idx = int(np.argmax(probs))

print(f"Prediction: {class_names[class_idx]} (Confidence: {probs[class_idx]:.2f})")