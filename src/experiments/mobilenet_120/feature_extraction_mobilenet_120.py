from pathlib import Path
import pandas as pd
import numpy as np
import cv2

from tensorflow.keras.applications import MobileNetV2
from tensorflow.keras.applications.mobilenet_v2 import preprocess_input

PROJECT_ROOT = Path(__file__).resolve().parents[3]

DATASET_PATH = PROJECT_ROOT / "Data" / "Dog_Breed_Identification"

LABELS_PATH = DATASET_PATH / "labels.csv"
TRAIN_PATH = DATASET_PATH / "train"
OUTPUT_PATH = PROJECT_ROOT / "Data" / "processed" / "dog_features_mobilenet_120.npz"

IMG_SIZE = 224
BATCH_SIZE = 32

dogbreedData = pd.read_csv(LABELS_PATH)

dogbreedData["file_path"] = dogbreedData["id"].apply(
    lambda image_id: str(TRAIN_PATH / f"{image_id}.jpg")
)

print("Dataset shape:", dogbreedData.shape)
print("Total images:", len(dogbreedData))
print("Number of breeds:", dogbreedData["breed"].nunique())

print("\nFirst five entries:")
print(dogbreedData.head())

missing = dogbreedData["file_path"].apply(
    lambda path: not Path(path).is_file()
).sum()

print("\nMissing images:", missing)

# Load pretrained MobileNetV2 model
print("\nLoading MobileNetV2...")

model = MobileNetV2(
    weights="imagenet",
    include_top=False,
    pooling="avg",
    input_shape=(IMG_SIZE, IMG_SIZE, 3)
)

print("MobileNetV2 loaded successfully!")
print("Model output shape:", model.output_shape)

# Store extracted features and corresponding labels
features = []
labels = []
filenames = []

# Temporarily store images for batch processing
batch_images = []
batch_labels = []
batch_filenames = []

def process_batch():
    # Skip if there are no images to process
    if not batch_images:
        return

    # Convert images into a NumPy array
    images = np.array(batch_images, dtype=np.float32)

    # Normalize images for MobileNetV2
    images = preprocess_input(images)

    # Extract 1280 features from each image
    batch_features = model.predict(images, verbose=0)

    # Store extracted features and corresponding labels
    features.extend(batch_features)
    labels.extend(batch_labels)
    filenames.extend(batch_filenames)

    # Clear temporary lists for the next batch
    batch_images.clear()
    batch_labels.clear()
    batch_filenames.clear()

print("\nStarting feature extraction...")

skipped = 0

for index, row in dogbreedData.iterrows():

    # Get information from the CSV
    image_path = row["file_path"]
    breed = row["breed"]
    image_id = row["id"]

    # Load image
    image = cv2.imread(image_path)

    # Skip unreadable images
    if image is None:
        print("Could not read:", image_path)
        skipped += 1
        continue

    # Convert BGR to RGB
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    # Resize for MobileNetV2
    image = cv2.resize(image, (IMG_SIZE, IMG_SIZE))

    # Add image and its information to the batch
    batch_images.append(image)
    batch_labels.append(breed)
    batch_filenames.append(image_id)

    # Process once the batch is full
    if len(batch_images) == BATCH_SIZE:
        process_batch()

    # Display progress
    if (index + 1) % 100 == 0:
        print(f"Read {index + 1}/{len(dogbreedData)} images")

print(f"Skipped {skipped} images.")

# Process any remaining images
process_batch()

# Convert results into NumPy arrays
X = np.array(features)
y = np.array(labels)
image_ids = np.array(filenames)

# Ensure the output directory exists
OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

# Save extracted features
np.savez(
    OUTPUT_PATH,
    X=X,
    y=y,
    filenames=image_ids
)

# Display final results
print("\nFeature extraction complete!")
print("Images processed:", len(X))
print("Images skipped:", skipped)
print("Feature dimensions:", X.shape)
print("Label dimensions:", y.shape)
print("Number of breeds:", len(np.unique(y)))
print("Saved to:", OUTPUT_PATH)