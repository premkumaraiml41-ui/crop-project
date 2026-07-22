"""Inference helpers for the trained crop classifier."""

from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
from PIL import Image
from skimage.measure import shannon_entropy

from train_model import extract_features

MODEL_DIR = Path(__file__).resolve().parent.parent / "models"


@lru_cache(maxsize=1)
def _load_artifacts():
    model_path = MODEL_DIR / "crop_model.pkl"
    mapping_path = MODEL_DIR / "reverse_mapping.pkl"
    if not model_path.is_file() or not mapping_path.is_file():
        raise FileNotFoundError("Trained model artifacts are missing. Run train_model.py first.")
    model = joblib.load(model_path)
    reverse_mapping = joblib.load(mapping_path)
    classes = getattr(model, "classes_", [])

    if not reverse_mapping:
        raise RuntimeError("The installed model mapping is empty.")

    if len(classes) < 2:
        raise RuntimeError(
            "The trained model is incomplete: it has only one class available. "
            "Add more labelled classes to the dataset and retrain the model before prediction."
        )

    return model, reverse_mapping


def _is_invalid_input_image(image_path: Path) -> bool:
    """Reject obviously non-land-cover uploads before model inference."""
    with Image.open(image_path) as image:
        rgb = image.convert("RGB")
        array = np.asarray(rgb, dtype=np.float32)

    std = float(np.std(array))
    entropy = float(shannon_entropy(array))
    return std < 8.0 or entropy < 3.0


def predict_image(image_path):
    """Predict a class label and probability for an uploaded image."""
    image_path = Path(image_path)

    if _is_invalid_input_image(image_path):
        raise RuntimeError(
            "The uploaded image does not look like a valid land-cover photo. "
            "Please upload a realistic crop or landscape image."
        )

    model, reverse_mapping = _load_artifacts()
    features = extract_features(image_path).reshape(1, -1)
    class_id = int(model.predict(features)[0])
    probability = float(np.max(model.predict_proba(features)[0]))
    return reverse_mapping[class_id], probability
