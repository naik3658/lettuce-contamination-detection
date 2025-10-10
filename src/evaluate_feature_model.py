"""
Evaluate the saved feature-based lettuce classifier on a held-out split.

Reuses the feature extraction pipeline to regenerate features and report metrics.
"""

import os
import joblib
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt

from feature_extraction_pipeline import LettuceFeatureExtractor, PROJECT_ROOT


def main() -> None:
    models_dir = os.path.join(PROJECT_ROOT, "models")
    model_path = os.path.join(models_dir, "feature_based_classifier.pkl")
    extractor_path = os.path.join(models_dir, "feature_extractor.pkl")

    if not (os.path.exists(model_path) and os.path.exists(extractor_path)):
        print("Model or extractor not found. Run train_feature_model.py first.")
        return

    model = joblib.load(model_path)
    extractor: LettuceFeatureExtractor = joblib.load(extractor_path)

    fresh_dir = os.path.join(PROJECT_ROOT, "data", "aug_fresh_water")
    contaminated_dir = os.path.join(PROJECT_ROOT, "data", "aug_contaminated")

    fresh_features, fresh_labels = extractor.extract_features_from_folder(fresh_dir, 0)
    contaminated_features, contaminated_labels = extractor.extract_features_from_folder(contaminated_dir, 1)

    X = np.vstack([fresh_features, contaminated_features])
    y = np.hstack([fresh_labels, contaminated_labels])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    y_pred = model.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    print(f"Accuracy: {acc:.3f}")
    print("\nClassification Report:\n", classification_report(y_test, y_pred, target_names=["Fresh Water", "Contaminated"]))

    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=["Fresh Water", "Contaminated"], yticklabels=["Fresh Water", "Contaminated"])
    plt.title('Confusion Matrix - Feature-Based Model (Eval)')
    plt.xlabel('Predicted')
    plt.ylabel('Actual')
    plt.tight_layout()
    plt.savefig(os.path.join(models_dir, 'feature_based_confusion_matrix_eval.png'), dpi=300, bbox_inches='tight')
    plt.show()


if __name__ == "__main__":
    main()


