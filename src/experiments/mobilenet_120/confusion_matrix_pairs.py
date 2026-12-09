
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Define file paths
PROJECT_ROOT = Path(__file__).resolve().parents[3]

RESULTS_PATH = PROJECT_ROOT / "results" / "mobilenet_120"

MATRIX_PATH = RESULTS_PATH / "confusion_matrix.csv"

# Load the existing 120 x 120 confusion matrix
cm = pd.read_csv(MATRIX_PATH, index_col=0)

# Ensure rows and columns follow the same breed ordering
cm = cm.loc[cm.index, cm.index]

# Calculate combined misclassifications between breed pairs
breed_pairs = []

for i in range(len(cm)):
    for j in range(i + 1, len(cm)):

        total_errors = cm.iloc[i, j] + cm.iloc[j, i]

        breed_pairs.append((
            cm.index[i],
            cm.index[j],
            total_errors
        ))

# Sort breed pairs by combined misclassification counts
breed_pairs.sort(key=lambda x: x[2], reverse=True)

# Select three pairs containing six unique breeds
top_pairs = []
top_6 = []

for breed1, breed2, errors in breed_pairs:

    if breed1 not in top_6 and breed2 not in top_6:

        top_pairs.append((breed1, breed2, errors))
        top_6.extend([breed1, breed2])

    if len(top_pairs) == 3:
        break

# Display selected breed pairs
print("\nTop 3 Confused Breed Pairs")
print("------------------------------------------")

for breed1, breed2, errors in top_pairs:

    name1 = breed1.replace("_", " ").replace("-", " ").title()
    name2 = breed2.replace("_", " ").replace("-", " ").title()

    print(f"{name1} <-> {name2}: {errors} combined errors")
    print(f"  {name1} -> {name2}: {cm.loc[breed1, breed2]}")
    print(f"  {name2} -> {name1}: {cm.loc[breed2, breed1]}")

# Extract the corresponding rows and columns
cm_top6 = cm.loc[top_6, top_6]

# Format breed names for readability
labels = [
    breed.replace("_", " ").replace("-", " ").title()
    for breed in top_6
]

# Create the confusion matrix visualization
fig, ax = plt.subplots(figsize=(10, 8))

image = ax.imshow(cm_top6.values, cmap="Blues")

fig.colorbar(image, ax=ax, label="Number of Images")

ax.set_xticks(range(6))
ax.set_yticks(range(6))

ax.set_xticklabels(labels, rotation=45, ha="right")
ax.set_yticklabels(labels)

# Display numerical values inside each cell
threshold = cm_top6.values.max() / 2

for i in range(6):
    for j in range(6):

        value = cm_top6.iloc[i, j]

        ax.text(
            j, i, str(value),
            ha="center",
            va="center",
            color="white" if value > threshold else "black"
        )

# Add title and axis labels
ax.set_title(
    "Confusion Matrix: Top 3 Confused Breed Pairs",
    fontsize=14,
    fontweight="bold",
    pad=20
)

ax.set_xlabel("Predicted Breed")
ax.set_ylabel("Actual Breed")

plt.tight_layout()

# Save the visualization
plt.savefig(
    RESULTS_PATH / "confusion_matrix_pairs.png",
    dpi=300,
    bbox_inches="tight"
)

# Save the numerical confusion matrix
cm_top6.to_csv(
    RESULTS_PATH / "confusion_matrix_pairs.csv"
)

# Save combined misclassification counts
pd.DataFrame(
    top_pairs,
    columns=["Breed 1", "Breed 2", "Combined Errors"]
).to_csv(
    RESULTS_PATH / "top3_confused_pairs.csv",
    index=False
)

print("\nConfusion matrix successfully generated!")

plt.show()
