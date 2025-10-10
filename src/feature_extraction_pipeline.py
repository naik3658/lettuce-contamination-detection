"""
FEATURE EXTRACTION PIPELINE
===========================

This script extracts specific features from lettuce images and uses them
as input instead of raw pixel data. This approach focuses on meaningful
features rather than pixel-level information.
"""

import cv2
import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import seaborn as sns
import os

# Resolve project root for robust absolute paths
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

class LettuceFeatureExtractor:
    """
    Feature extractor for lettuce water quality detection
    """
    
    def __init__(self):
        self.feature_names = [
            'mean_red', 'mean_green', 'mean_blue',
            'std_red', 'std_green', 'std_blue',
            'mean_hue', 'mean_saturation', 'mean_value',
            'std_hue', 'std_saturation', 'std_value',
            'texture_energy', 'texture_contrast', 'texture_correlation',
            'edge_density', 'color_variance', 'brightness_mean',
            'contrast_ratio', 'green_red_ratio', 'blue_red_ratio',
            'color_entropy', 'shape_compactness', 'area_perimeter_ratio'
        ]
    
    def extract_color_features(self, img):
        """
        Extract color-based features
        """
        # RGB features
        red_channel = img[:, :, 0]
        green_channel = img[:, :, 1]
        blue_channel = img[:, :, 2]
        
        features = []
        
        # Mean RGB values
        features.append(np.mean(red_channel))
        features.append(np.mean(green_channel))
        features.append(np.mean(blue_channel))
        
        # Standard deviation RGB values
        features.append(np.std(red_channel))
        features.append(np.std(green_channel))
        features.append(np.std(blue_channel))
        
        # HSV features
        hsv_img = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
        h_channel = hsv_img[:, :, 0]
        s_channel = hsv_img[:, :, 1]
        v_channel = hsv_img[:, :, 2]
        
        # Mean HSV values
        features.append(np.mean(h_channel))
        features.append(np.mean(s_channel))
        features.append(np.mean(v_channel))
        
        # Standard deviation HSV values
        features.append(np.std(h_channel))
        features.append(np.std(s_channel))
        features.append(np.std(v_channel))
        
        return features
    
    def extract_texture_features(self, img):
        """
        Extract texture-based features using GLCM-like approach
        """
        # Convert to grayscale for texture analysis
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        
        # Calculate texture features
        # Energy (sum of squared elements)
        energy = np.sum(gray.astype(np.float32) ** 2) / (gray.shape[0] * gray.shape[1])
        
        # Contrast (variance)
        contrast = np.var(gray)
        
        # Correlation (normalized cross-correlation)
        mean_val = np.mean(gray)
        std_val = np.std(gray)
        if std_val > 0:
            correlation = np.mean(((gray - mean_val) / std_val) ** 2)
        else:
            correlation = 0
        
        return [energy, contrast, correlation]
    
    def extract_edge_features(self, img):
        """
        Extract edge-based features
        """
        # Convert to grayscale
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        
        # Apply Canny edge detection
        edges = cv2.Canny(gray, 50, 150)
        
        # Edge density (percentage of edge pixels)
        edge_density = np.sum(edges > 0) / (edges.shape[0] * edges.shape[1])
        
        return [edge_density]
    
    def extract_advanced_features(self, img):
        """
        Extract advanced features including ratios and entropy
        """
        # Color variance
        color_variance = np.var(img, axis=(0, 1))
        color_variance_mean = np.mean(color_variance)
        
        # Brightness mean
        brightness_mean = np.mean(cv2.cvtColor(img, cv2.COLOR_RGB2GRAY))
        
        # Contrast ratio
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        contrast_ratio = np.std(gray) / (np.mean(gray) + 1e-8)
        
        # Color ratios
        red_mean = np.mean(img[:, :, 0])
        green_mean = np.mean(img[:, :, 1])
        blue_mean = np.mean(img[:, :, 2])
        
        green_red_ratio = green_mean / (red_mean + 1e-8)
        blue_red_ratio = blue_mean / (red_mean + 1e-8)
        
        # Color entropy
        hist = cv2.calcHist([img], [0, 1, 2], None, [8, 8, 8], [0, 256, 0, 256, 0, 256])
        hist = hist.flatten()
        hist = hist / np.sum(hist)
        color_entropy = -np.sum(hist * np.log2(hist + 1e-8))
        
        # Shape features (simplified)
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        _, binary = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        
        if contours:
            # Find largest contour
            largest_contour = max(contours, key=cv2.contourArea)
            area = cv2.contourArea(largest_contour)
            perimeter = cv2.arcLength(largest_contour, True)
            
            # Shape compactness
            shape_compactness = (perimeter ** 2) / (4 * np.pi * area) if area > 0 else 0
            
            # Area to perimeter ratio
            area_perimeter_ratio = area / (perimeter + 1e-8)
        else:
            shape_compactness = 0
            area_perimeter_ratio = 0
        
        return [color_variance_mean, brightness_mean, contrast_ratio, 
                green_red_ratio, blue_red_ratio, color_entropy,
                shape_compactness, area_perimeter_ratio]
    
    def extract_all_features(self, img):
        """
        Extract all features from an image
        """
        # Resize image to standard size
        img = cv2.resize(img, (128, 128))
        
        # Extract different feature types
        color_features = self.extract_color_features(img)
        texture_features = self.extract_texture_features(img)
        edge_features = self.extract_edge_features(img)
        advanced_features = self.extract_advanced_features(img)
        
        # Combine all features
        all_features = color_features + texture_features + edge_features + advanced_features
        
        return np.array(all_features)
    
    def extract_features_from_folder(self, folder_path, label):
        """
        Extract features from all images in a folder
        """
        features_list = []
        labels_list = []
        
        for filename in os.listdir(folder_path):
            if filename.lower().endswith(('.png', '.jpg', '.jpeg')):
                img_path = os.path.join(folder_path, filename)
                img = cv2.imread(img_path)
                
                if img is not None:
                    # Convert BGR to RGB
                    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                    
                    # Extract features
                    features = self.extract_all_features(img)
                    features_list.append(features)
                    labels_list.append(label)
        
        return np.array(features_list), np.array(labels_list)

def train_feature_based_model():
    """
    Train a model using extracted features instead of raw images
    """
    print("🔍 FEATURE-BASED MODEL TRAINING")
    print("=" * 50)
    
    # Initialize feature extractor
    extractor = LettuceFeatureExtractor()
    
    # Extract features from both classes
    print("📊 Extracting features from fresh water images...")
    fresh_dir = os.path.join(PROJECT_ROOT, "data", "aug_fresh_water")
    fresh_features, fresh_labels = extractor.extract_features_from_folder(
        fresh_dir, 0
    )
    
    print("📊 Extracting features from contaminated images...")
    contaminated_dir = os.path.join(PROJECT_ROOT, "data", "aug_contaminated")
    contaminated_features, contaminated_labels = extractor.extract_features_from_folder(
        contaminated_dir, 1
    )
    
    # Combine features and labels
    X = np.vstack([fresh_features, contaminated_features])
    y = np.hstack([fresh_labels, contaminated_labels])
    
    print(f"📈 Dataset shape: {X.shape}")
    print(f"📊 Feature names: {extractor.feature_names}")
    print(f"🎯 Number of features: {len(extractor.feature_names)}")
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Train Random Forest model
    print("\n🌲 Training Random Forest model...")
    rf_model = RandomForestClassifier(n_estimators=100, random_state=42)
    rf_model.fit(X_train, y_train)
    
    # Make predictions
    y_pred = rf_model.predict(X_test)
    y_pred_proba = rf_model.predict_proba(X_test)
    
    # Evaluate model
    accuracy = accuracy_score(y_test, y_pred)
    print(f"\n📊 Model Performance:")
    print(f"Accuracy: {accuracy:.3f} ({accuracy*100:.1f}%)")
    
    # Feature importance
    feature_importance = rf_model.feature_importances_
    print(f"\n🔍 Top 10 Most Important Features:")
    for i in range(min(10, len(extractor.feature_names))):
        idx = np.argsort(feature_importance)[::-1][i]
        print(f"{i+1:2d}. {extractor.feature_names[idx]:25s}: {feature_importance[idx]:.4f}")
    
    # Classification report
    print(f"\n📋 Classification Report:")
    print(classification_report(y_test, y_pred, 
                              target_names=['Fresh Water', 'Contaminated']))
    
    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=['Fresh Water', 'Contaminated'],
                yticklabels=['Fresh Water', 'Contaminated'])
    plt.title('Confusion Matrix - Feature-Based Model')
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.tight_layout()
    plt.savefig(os.path.join(PROJECT_ROOT, 'models', 'feature_based_confusion_matrix.png'), dpi=300, bbox_inches='tight')
    plt.show()
    
    return rf_model, extractor

def demonstrate_feature_vector():
    """
    Demonstrate how feature vectors work compared to image input
    """
    print("\n🎯 FEATURE VECTOR vs IMAGE INPUT COMPARISON")
    print("=" * 50)
    
    # Load a sample image
    sample_img_path = os.path.join(PROJECT_ROOT, "data", "aug_fresh_water", "h1.jpg")
    img = cv2.imread(sample_img_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    
    # Initialize feature extractor
    extractor = LettuceFeatureExtractor()
    
    # Extract features
    features = extractor.extract_all_features(img)
    
    print("📊 FEATURE VECTOR ANALYSIS:")
    print("-" * 30)
    
    # Show feature values
    for i, (name, value) in enumerate(zip(extractor.feature_names, features)):
        print(f"{i+1:2d}. {name:25s}: {value:.4f}")
    
    print(f"\n📈 Feature Vector Summary:")
    print(f"Number of features: {len(features)}")
    print(f"Feature vector shape: {features.shape}")
    print(f"Data type: {features.dtype}")
    
    # Compare with image input
    img_resized = cv2.resize(img, (128, 128))
    print(f"\n🖼️  Image Input Summary:")
    print(f"Image shape: {img_resized.shape}")
    print(f"Number of pixels: {img_resized.size}")
    print(f"Data type: {img_resized.dtype}")
    
    # Memory comparison
    feature_memory = features.nbytes
    image_memory = img_resized.nbytes
    memory_reduction = ((image_memory - feature_memory) / image_memory) * 100
    
    print(f"\n💾 Memory Comparison:")
    print(f"Feature vector memory: {feature_memory:,} bytes")
    print(f"Image memory: {image_memory:,} bytes")
    print(f"Memory reduction: {memory_reduction:.1f}%")
    
    # Create visualization
    plt.figure(figsize=(15, 5))
    
    # Original image
    plt.subplot(1, 3, 1)
    plt.imshow(img_resized)
    plt.title(f"Original Image\n{img_resized.shape}\n{image_memory:,} bytes")
    plt.axis('off')
    
    # Feature vector
    plt.subplot(1, 3, 2)
    plt.bar(range(len(features)), features, alpha=0.7)
    plt.title(f"Feature Vector\n{len(features)} features\n{feature_memory:,} bytes")
    plt.xlabel("Feature Index")
    plt.ylabel("Feature Value")
    
    # Feature importance (simulated)
    plt.subplot(1, 3, 3)
    importance = np.random.rand(len(features))  # Simulated importance
    plt.bar(range(len(features)), importance, alpha=0.7, color='orange')
    plt.title("Feature Importance\n(Simulated)")
    plt.xlabel("Feature Index")
    plt.ylabel("Importance")
    
    plt.tight_layout()
    plt.savefig(os.path.join(PROJECT_ROOT, 'models', 'feature_vector_comparison.png'), dpi=300, bbox_inches='tight')
    plt.show()

def create_feature_based_classifier():
    """
    Create a complete feature-based classification system
    """
    print("\n🚀 CREATING FEATURE-BASED CLASSIFIER")
    print("=" * 50)
    
    # Train the model
    model, extractor = train_feature_based_model()
    
    # Demonstrate feature vectors
    demonstrate_feature_vector()
    
    # Save the model
    import joblib
    models_dir = os.path.join(PROJECT_ROOT, 'models')
    os.makedirs(models_dir, exist_ok=True)
    joblib.dump(model, os.path.join(models_dir, 'feature_based_classifier.pkl'))
    joblib.dump(extractor, os.path.join(models_dir, 'feature_extractor.pkl'))
    
    print("\n✅ Feature-based classifier created and saved!")
    print("📁 Models saved:")
    print(f"   - {os.path.join(models_dir, 'feature_based_classifier.pkl')}")
    print(f"   - {os.path.join(models_dir, 'feature_extractor.pkl')}")
    
    return model, extractor

if __name__ == "__main__":
    print("🔍 FEATURE-BASED LETTUCE CLASSIFICATION")
    print("=" * 50)
    
    # Create feature-based classifier
    model, extractor = create_feature_based_classifier()
    
    print("\n" + "=" * 50)
    print("✅ FEATURE-BASED CLASSIFICATION COMPLETE")
    print("=" * 50) 