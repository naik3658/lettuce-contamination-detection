"""
Train the feature-based lettuce classifier and save artifacts under models/.

This is a thin entrypoint over the existing pipeline.
"""

import os
from feature_extraction_pipeline import create_feature_based_classifier


def main() -> None:
    # Ensure models dir exists relative to project root
    project_root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    models_dir = os.path.join(project_root, "models")
    os.makedirs(models_dir, exist_ok=True)

    # Train and save artifacts
    create_feature_based_classifier()


if __name__ == "__main__":
    main()


