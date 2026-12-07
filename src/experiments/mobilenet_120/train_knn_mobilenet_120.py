from pathlib import Path
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score, classification_report
from sklearn.pipeline import Pipeline

# Locate the extracted features
PROJECT_ROOT = Path(__file__).resolve().parents[3]

FEATURES_PATH = (
    PROJECT_ROOT / "Data" / "processed"
    / "dog_features_mobilenet_120.npz"
)

# Load features and labels
data = np.load(FEATURES_PATH)

X = data["X"]
y = data["y"]

print("Feature dimensions:", X.shape)
print("Label dimensions:", y.shape)
print("Number of breeds:", len(np.unique(y)))

# Split dataset into 80% training and 20% testing
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTraining images:", len(X_train))
print("Testing images:", len(X_test))

print("\nTraining KNN with k=5...")

# Scale features and train KNN
pipeline = Pipeline([
    ("scaler", StandardScaler()),
    ("knn", KNeighborsClassifier(n_neighbors=5))
])

pipeline.fit(X_train, y_train)

print("Training complete!")

# Predict breeds for the testing images
print("\nMaking predictions...")

y_pred = pipeline.predict(X_test)

# Calculate accuracy
accuracy = accuracy_score(y_test, y_pred)

print(f"\nTest Accuracy: {accuracy * 100:.2f}%")

# Display classification results
print("\nClassification Report:")

print(classification_report(y_test, y_pred, zero_division=0))