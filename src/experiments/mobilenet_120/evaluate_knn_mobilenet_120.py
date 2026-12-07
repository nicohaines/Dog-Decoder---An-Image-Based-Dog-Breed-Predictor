from pathlib import Path
import numpy as np
import joblib
import matplotlib.pyplot as plt
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    top_k_accuracy_score,
    confusion_matrix
)

PROJECT_ROOT = Path(__file__).resolve().parents[3]

FEATURES_PATH = (
    PROJECT_ROOT / "Data" / "processed"
    / "dog_features_mobilenet_120.npz"
)

MODEL_PATH = (
    PROJECT_ROOT / "models"
    / "mobilenet_knn_120.joblib"
)

# Load extracted features
data = np.load(FEATURES_PATH)

X = data["X"]
y = data["y"]

# Load the optimized model
model = joblib.load(MODEL_PATH)

print("Model loaded successfully!")

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Testing images:", len(X_test))

print("\nMaking predictions...")

# Predicted breed
y_pred = model.predict(X_test)

# Voting scores for all 120 breeds
y_proba = model.predict_proba(X_test)

# Breed names in probability column order
classes = model.classes_

print("Prediction dimensions:", y_pred.shape)
print("Probability dimensions:", y_proba.shape)

# Top-1 accuracy
top1 = accuracy_score(y_test, y_pred)

# Top-3 accuracy
top3 = top_k_accuracy_score(
    y_test,
    y_proba,
    k=3,
    labels=classes
)

# Top-5 accuracy
top5 = top_k_accuracy_score(
    y_test,
    y_proba,
    k=5,
    labels=classes
)

print("\nTop-K Accuracy Results")
print("----------------------")
print(f"Top-1 Accuracy: {top1 * 100:.2f}%")
print(f"Top-3 Accuracy: {top3 * 100:.2f}%")
print(f"Top-5 Accuracy: {top5 * 100:.2f}%")

# Create directory for evaluation results
RESULTS_PATH = (
    PROJECT_ROOT / "results" / "mobilenet_120"
)

RESULTS_PATH.mkdir(parents=True, exist_ok=True)

# Generate confusion matrix
cm = confusion_matrix(
    y_test,
    y_pred,
    labels=classes
)

print("\nConfusion Matrix Shape:", cm.shape)

# Convert matrix into a labeled DataFrame
cm_df = pd.DataFrame(
    cm,
    index=classes,
    columns=classes
)

# Save confusion matrix as a CSV
cm_df.to_csv(
    RESULTS_PATH / "confusion_matrix.csv"
)

print("Confusion matrix CSV saved!")

# Plot confusion matrix
fig, ax = plt.subplots(figsize=(30, 28))

im = ax.imshow(
    cm,
    cmap="Blues",
    interpolation="nearest"
)

fig.colorbar(im, ax=ax)

ax.set_title(
    "MobileNetV2 + Optimized KNN Confusion Matrix",
    fontsize=20
)

ax.set_xlabel("Predicted Breed", fontsize=16)
ax.set_ylabel("Actual Breed", fontsize=16)

ax.set_xticks(np.arange(len(classes)))
ax.set_yticks(np.arange(len(classes)))

ax.set_xticklabels(
    classes,
    rotation=90,
    fontsize=6
)

ax.set_yticklabels(
    classes,
    fontsize=6
)

plt.tight_layout()

plt.savefig(
    RESULTS_PATH / "confusion_matrix.png",
    dpi=200,
    bbox_inches="tight"
)

plt.close(fig)

print("Confusion matrix image saved!")

# Copy matrix so original remains unchanged
errors = cm.copy()

# Remove correct predictions
np.fill_diagonal(errors, 0)

# Store misclassification information
confused_pairs = []

for i in range(len(classes)):
    for j in range(len(classes)):

        if errors[i, j] > 0:

            confused_pairs.append({
                "Actual Breed": classes[i],
                "Predicted Breed": classes[j],
                "Misclassifications": errors[i, j]
            })

# Convert results into a DataFrame
confused_df = pd.DataFrame(confused_pairs)

# Sort from most frequent to least frequent
confused_df = confused_df.sort_values(
    by="Misclassifications",
    ascending=False
)

# Save all misclassification pairs
confused_df.to_csv(
    RESULTS_PATH / "misclassifications.csv",
    index=False
)

# Display the 15 most frequent mistakes
print("\nTop 15 Most Common Misclassifications")
print("--------------------------------------")

print(confused_df.head(15).to_string(index=False))