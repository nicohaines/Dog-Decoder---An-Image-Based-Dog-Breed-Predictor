from pathlib import Path
import numpy as np
import joblib
import time

from sklearn.model_selection import (
    train_test_split,
    StratifiedKFold,
    GridSearchCV
)

from sklearn.preprocessing import StandardScaler, Normalizer
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report

PROJECT_ROOT = Path(__file__).resolve().parents[3]

FEATURES_PATH = (
    PROJECT_ROOT / "Data" / "processed"
    / "dog_features_mobilenet_120.npz"
)

data = np.load(FEATURES_PATH)

X = data["X"]
y = data["y"]

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("Training images:", len(X_train))
print("Testing images:", len(X_test))
print("Number of breeds:", len(np.unique(y)))

pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("knn", KNeighborsClassifier())
])

param_grid = {
    "scaler": [
        StandardScaler(),
        Normalizer(norm="l2"),
        "passthrough"
    ],
    "knn__n_neighbors": [1, 3, 5, 7, 9],
    "knn__metric": ["euclidean", "cosine"],
    "knn__weights": ["uniform", "distance"]
}

cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)

grid_search = GridSearchCV(
    estimator=pipeline,
    param_grid=param_grid,
    cv=cv,
    scoring="accuracy",
    n_jobs=1,
    verbose=2,
    refit=True
)

print("\nStarting KNN optimization...")

start_time = time.time()

grid_search.fit(X_train, y_train)

elapsed_time = time.time() - start_time

print("\nOptimization complete!")
print("Best parameters:", grid_search.best_params_)
print(f"Best CV accuracy: {grid_search.best_score_ * 100:.2f}%")
print(f"Optimization time: {elapsed_time / 60:.2f} minutes")

# Retrieve the best trained pipeline
best_model = grid_search.best_estimator_

# Predict using the testing dataset
y_pred = best_model.predict(X_test)

# Calculate final accuracy
accuracy = accuracy_score(y_test, y_pred)

print(f"\nOptimized Test Accuracy: {accuracy * 100:.2f}%")

# Display classification report
print("\nClassification Report:")
print(classification_report(y_test, y_pred, zero_division=0))

# Compare against baseline
baseline_accuracy = 0.7770
improvement = (accuracy - baseline_accuracy) * 100

print(f"\nBaseline Accuracy: {baseline_accuracy * 100:.2f}%")
print(f"Optimized Accuracy: {accuracy * 100:.2f}%")
print(f"Improvement: {improvement:+.2f} percentage points")

MODEL_PATH = (
    PROJECT_ROOT / "models" / "mobilenet_knn_120.joblib"
)

MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)

joblib.dump(best_model, MODEL_PATH)

print("\nModel saved to:", MODEL_PATH)