# Dog Decoder — An Image-Based Dog Breed Predictor

Dog Decoder identifies dog breeds from uploaded images using MobileNetV2 feature extraction and a K-Nearest Neighbors (KNN) classifier. The application supports 120 dog breeds.

**Developers:** Mackenzie Levitt and Nicolas Haines  
**Institution:** SUNY New Paltz

## 1. Setup

Clone the repository:

```bash
git clone https://github.com/nicohaines/Dog-Decoder---An-Image-Based-Dog-Breed-Predictor.git
cd Dog-Decoder---An-Image-Based-Dog-Breed-Predictor
```

Create a Python 3.11 virtual environment and install dependencies:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements_mobilenet.txt
```

On Windows, activate the environment using `.venv\Scripts\activate` instead. The requirements were generated on macOS, so other platforms may require compatible package versions.

Run all commands below from the repository root with the environment activated.

## 2. Run the Website

```bash
python -u app/server.py
```

Open [http://127.0.0.1:8000/app/](http://127.0.0.1:8000/app/) and upload a JPG, JPEG, or PNG image.

Keep the terminal running while using the website, even if no startup message appears. Press Ctrl+C to stop the server.

## 3. Run the Model Without the Website

The trained model is saved in `models/mobilenet_knn_120.joblib`. Retraining and downloading the dataset are not required for predictions. MobileNetV2 may download pretrained weights on its first run.

```bash
python -u test_prediction.py
```

When prompted, enter the path to a dog image. The program returns the predicted breed and ranked alternative matches.

The prediction function can also be imported into other Python files:

```python
from src.prediction.breed_predictor import predict_breed

with open("test_images/dog.jpg", "rb") as file:
    results = predict_breed(file.read())

print(results)
```

## 4. Prepare the Dataset

This step is only required for feature extraction, evaluation, or retraining.

Download the labeled training images and `labels.csv` from the [Kaggle Dog Breed Identification dataset](https://www.kaggle.com/competitions/dog-breed-identification/data).

Organize the files as follows:

```text
Data/
├── raw/
│   └── dog-breed-identification/
│       ├── labels.csv
│       └── train/
└── processed/
```

Generate the MobileNetV2 features:

```bash
mkdir -p Data/processed
python -u src/experiments/mobilenet_120/feature_extraction_mobilenet_120.py
```

Skip feature extraction if `Data/processed/dog_features_mobilenet_120.npz` already exists and matches the saved model's original dataset and feature ordering.

## 5. Generate Confusion Matrices

### Full Confusion Matrix (120 Breeds)

```bash
python -u src/experiments/mobilenet_120/evaluate_knn_mobilenet_120.py
```

### Reduced Confusion Matrix (Three Confused Breed Pairs)

After generating the full confusion matrix, run:

```bash
python -u src/experiments/mobilenet_120/confusion_matrix_pairs.py
```

This script selects three non-overlapping breed pairs based on combined misclassifications in both directions and generates a 6 × 6 confusion matrix. Predictions outside the selected breeds are excluded.

Results are saved in `results/mobilenet_120/`:

- `confusion_matrix.png` and `confusion_matrix.csv`
- `misclassifications.csv`
- `confusion_matrix_pairs.png` and `confusion_matrix_pairs.csv`
- `top3_confused_pairs.csv`

## 6. Optional: Retrain the Model

After generating the features, run the baseline training and optimization scripts:

```bash
python -u src/experiments/mobilenet_120/train_knn_mobilenet_120.py
python -u src/experiments/mobilenet_120/optimize_knn_mobilenet_120.py
```

Optimization may overwrite the saved model. Back it up first if you want to preserve it.

## Limitations

The model is limited to its 120 supported breeds and may incorrectly classify mixed breeds, unsupported breeds, or non-dog images. The website server is intended for local testing.
