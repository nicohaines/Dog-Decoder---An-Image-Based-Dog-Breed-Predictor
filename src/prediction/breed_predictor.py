
import cv2
import numpy as np
import joblib

from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import (
    preprocess_input
)

from .model_config import (
    MODEL_PATH,
    FEATURE_EXTRACTOR_PARAMS,
    IMG_SIZE,
    TOP_K
)

# Load MobileNetV2 feature extractor
feature_extractor = MobileNetV2(
    **FEATURE_EXTRACTOR_PARAMS
)

# Load the trained KNN pipeline
classifier = joblib.load(MODEL_PATH)


def prepare_image(image_bytes):
    """
    Convert an uploaded image into the format
    required by MobileNetV2.
    """

    image_array = np.frombuffer(
        image_bytes,
        dtype=np.uint8
    )

    image = cv2.imdecode(
        image_array,
        cv2.IMREAD_COLOR
    )

    if image is None:
        raise ValueError("Invalid image file.")

    # Convert BGR to RGB
    image = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2RGB
    )

    # Resize image
    image = cv2.resize(
        image,
        (IMG_SIZE, IMG_SIZE)
    )

    # Convert to floating point
    image = image.astype(np.float32)

    # Add batch dimension
    image = np.expand_dims(image, axis=0)

    # Apply MobileNetV2 preprocessing
    return preprocess_input(image)


def predict_breed(image_bytes, top_k=TOP_K):
    """
    Accept an uploaded image and return the
    highest-ranked breed predictions.
    """

    # Prepare uploaded image
    image = prepare_image(image_bytes)

    # Extract 1280-dimensional feature vector
    features = feature_extractor.predict(
        image,
        verbose=0
    )

    # Generate prediction scores
    probabilities = classifier.predict_proba(
        features
    )[0]

    classes = classifier.classes_

    # Sort predictions from highest to lowest
    sorted_indices = np.argsort(
        -probabilities,
        kind="stable"
    )

    predictions = []

    for index in sorted_indices:

        # Exclude breeds receiving no neighbor votes
        if probabilities[index] <= 0:
            continue

        predictions.append({
            "breed": str(classes[index])
                .replace("_", " ")
                .replace("-", " ")
                .title(),

            "score": round(
                float(probabilities[index]) * 100,
                2
            )
        })

        if len(predictions) == top_k:
            break

    return {
        "predicted_breed": predictions[0]["breed"],
        "prediction_score": predictions[0]["score"],
        "predictions": predictions
    }
