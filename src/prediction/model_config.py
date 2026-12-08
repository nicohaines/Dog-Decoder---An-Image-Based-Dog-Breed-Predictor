from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

MODEL_PATH = (
    PROJECT_ROOT / "models" / "mobilenet_knn_120.joblib"
)

# MobileNetV2 configuration
FEATURE_EXTRACTOR_PARAMS = {
    "weights": "imagenet",
    "include_top": False,
    "pooling": "avg",
    "input_shape": (224, 224, 3)
}

# Optimal KNN configuration
OPTIMAL_KNN_PARAMS = {
    "n_neighbors": 9,
    "metric": "cosine",
    "weights": "distance"
}

NORMALIZATION_PARAMS = {
    "norm": "l2"
}

# General model configuration
IMG_SIZE = 224
FEATURE_DIMENSIONS = 1280
NUM_BREEDS = 120
TOP_K = 5