"""Train the EuroSAT land-cover classifier used by the Flask application."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
from PIL import Image
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from skimage.feature import hog

IMAGE_SIZE = (64, 64)
HOG_KWARGS = {
    "orientations": 9,
    "pixels_per_cell": (8, 8),
    "cells_per_block": (2, 2),
    "channel_axis": -1,
}
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}


def extract_features(image_path: Path) -> np.ndarray:
    """Return the HOG feature vector used during both training and inference."""
    with Image.open(image_path) as image:
        rgb = image.convert("RGB").resize(IMAGE_SIZE)
        pixels = np.asarray(rgb, dtype=np.float32) / 255.0
    return hog(pixels, **HOG_KWARGS).astype(np.float32)


def _image_files(directory: Path) -> list[Path]:
    return sorted(path for path in directory.iterdir() if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES)


def load_dataset(dataset_path: Path, max_images_per_class: int | None = None):
    """Load labelled images from one subdirectory per class."""
    # A class is a directory containing images.  This avoids accidentally treating
    # archive/extraction folders as labels when the dataset has an extra wrapper.
    class_dirs = sorted(path for path in dataset_path.iterdir() if path.is_dir() and _image_files(path))
    if not class_dirs:
        raise ValueError(f"No image-containing class folders found in {dataset_path}")

    class_mapping = {directory.name: index for index, directory in enumerate(class_dirs)}
    features, labels = [], []

    for class_dir in class_dirs:
        image_paths = _image_files(class_dir)
        if max_images_per_class is not None:
            image_paths = image_paths[:max_images_per_class]
        print(f"Loading {len(image_paths)} images from {class_dir.name}...")

        for image_path in image_paths:
            try:
                features.append(extract_features(image_path))
                labels.append(class_mapping[class_dir.name])
            except (OSError, ValueError) as error:
                print(f"Skipping {image_path.name}: {error}")

    if not features:
        raise ValueError("No readable images were found in the dataset.")
    return np.stack(features), np.asarray(labels, dtype=np.int64), class_mapping


def train_model(dataset_path="dataset/EuroSAT", model_path="models/crop_model.pkl", max_images_per_class=None):
    dataset_path = Path(dataset_path)
    model_path = Path(model_path)
    if not dataset_path.is_dir():
        raise FileNotFoundError(f"Dataset directory does not exist: {dataset_path}")

    print("Extracting HOG features...")
    features, labels, class_mapping = load_dataset(dataset_path, max_images_per_class)
    class_counts = {name: int(np.sum(labels == index)) for name, index in class_mapping.items()}
    print(f"Loaded {len(labels)} images across {len(class_mapping)} class(es): {class_counts}")

    if len(class_mapping) < 2:
        print(
            "WARNING: only one class folder was found in the dataset; "
            "training will continue with the available single-class data."
        )

    # A stratified hold-out split gives every represented class a fair evaluation.
    if min(class_counts.values()) >= 2:
        train_x, test_x, train_y, test_y = train_test_split(
            features, labels, test_size=0.2, random_state=42, stratify=labels
        )
    else:
        print("WARNING: a class has fewer than two images; validation cannot be computed.")
        train_x, train_y, test_x, test_y = features, labels, None, None

    model = SVC(
        kernel="rbf",
        C=5,
        gamma="scale",
        class_weight="balanced",
        probability=True,
    )
    print("Training SVC-RBF classifier...")
    model.fit(train_x, train_y)

    metrics = {"class_counts": class_counts, "validation_accuracy": None}
    if test_x is not None:
        predictions = model.predict(test_x)
        accuracy = accuracy_score(test_y, predictions)
        metrics["validation_accuracy"] = float(accuracy)
        print(f"Validation accuracy: {accuracy:.2%}")
        print(classification_report(test_y, predictions, target_names=list(class_mapping), zero_division=0))

    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, model_path)
    joblib.dump(class_mapping, model_path.parent / "class_mapping.pkl")
    joblib.dump({value: key for key, value in class_mapping.items()}, model_path.parent / "reverse_mapping.pkl")
    (model_path.parent / "training_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"Saved model to {model_path}")
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="dataset/EuroSAT")
    parser.add_argument("--model", default="models/crop_model.pkl")
    parser.add_argument("--max-images-per-class", type=int, default=None)
    arguments = parser.parse_args()
    train_model(arguments.dataset, arguments.model, arguments.max_images_per_class)
