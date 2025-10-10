# 🥬 AI-Powered Lettuce Water Quality Detection (Feature-Based Workflow)

## 📋 Project Overview

This project detects whether lettuce was grown with fresh or contaminated water using image-derived features and a traditional machine learning classifier (Random Forest). The pipeline extracts interpretable features (color, texture, edge, shape) from each image and classifies them into two classes.

## 🎯 Why Feature-Based?

- **Interpretability**: Clear feature importance (which signals matter)
- **Small Data Friendly**: Robust performance without large datasets
- **Speed & Memory**: Faster training/inference, smaller artifacts
- **Explainable**: Easier to justify decisions for research/thesis

> The previous CNN/transfer-learning workflow is preserved under `src/legacy_cnn/` for reference.

## 🏗️ Architecture

- **Feature Extractor**: 24 features (RGB/HSV stats, Haralick-like texture, edge density, ratios, compactness)
- **Classifier**: RandomForestClassifier
- **Input**: 128×128 RGB images (resized for consistent features)
- **Output**: Binary classification (Fresh Water / Contaminated)
- **Interface**: Streamlit web application

## 📁 Project Structure

```
lettuce_contamination_project/
├── data/
│   ├── fresh_water/
│   ├── contaminated/
│   ├── aug_fresh_water/
│   └── aug_contaminated/
├── models/
│   ├── feature_based_classifier.pkl
│   ├── feature_extractor.pkl
│   └── feature_based_confusion_matrix.png
├── src/
│   ├── feature_extraction_pipeline.py
│   ├── train_feature_model.py
│   ├── evaluate_feature_model.py
│   ├── predict_lettuce_image.py        # uses feature-based model
│   ├── lettuce_predict_app.py          # Streamlit (feature-based)
│   ├── augment_lettuce_images.py
│   ├── image_vs_feature_comparison.py
│   ├── feature_explanation.py
│   └── legacy_cnn/                     # preserved CNN workflow
│       ├── train_lettuce_classifier.py
│       ├── train_lettuce_transfer.py
│       ├── batch_evaluate_lettuce_model.py
│       ├── plot_training_curves.py
│       └── gradcam_visualization.py
├── README.md
├── requirements.txt
└── IMAGE_TO_FEATURE_VECTOR_GUIDE.md
```

## 🚀 Quick Start

### 1) Environment
- Python 3.10 or 3.11 recommended
- Create and activate venv, then install deps:

```bash
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 2) Data Setup
- Place raw images:
  - `data/fresh_water/`
  - `data/contaminated/`
- (Optional) Augment:

```bash
cd src
python augment_lettuce_images.py
```

### 3) Train Feature-Based Model
```bash
cd src
python train_feature_model.py
```
Artifacts saved under `models/`:
- `feature_based_classifier.pkl`
- `feature_extractor.pkl`
- `feature_based_confusion_matrix.png`

### 4) Evaluate
```bash
cd src
python evaluate_feature_model.py
```
Outputs accuracy, report, and saves a confusion matrix image to `models/`.

### 5) Predict (CLI)
```bash
cd src
python predict_lettuce_image.py
```

### 6) Web App (Streamlit)
```bash
cd src
streamlit run lettuce_predict_app.py
```
Open `http://localhost:8501` in your browser.

## 🔍 Features Used (24 total)
- **Color (RGB/HSV)**: Means, standard deviations
- **Texture (grayscale)**: Energy, contrast, correlation (Haralick-inspired)
- **Edges**: Edge density (Canny)
- **Advanced**: Color variance, brightness mean, contrast ratio, green/red ratio, blue/red ratio, color entropy
- **Shape**: Compactness, area/perimeter ratio

## 📊 Interpreting Results
- Check `models/feature_based_confusion_matrix.png` after training
- Feature importance is printed during training; higher importance = bigger influence

## 🧩 Legacy CNN Workflow
The original deep learning approach (MobileNetV2 transfer learning, Grad-CAM, training curves) is preserved under:
- `src/legacy_cnn/`

Use this only for reference or reproduction of earlier results. The feature-based pipeline is the recommended default.

## 📚 References & Guides
- See `IMAGE_TO_FEATURE_VECTOR_GUIDE.md` for motivations and comparisons
- See `COMPLETE_IMAGE_PROCESSING_GUIDE.md` for end-to-end pipeline details

## 🛠️ Notes
- Use absolute paths implicitly handled by the code (no need to `cd` to specific folders)
- Ensure dataset folders exist and contain images before training

## 📄 License
MIT (see `LICENSE`) 