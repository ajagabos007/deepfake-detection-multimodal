"""
Evaluate Image Deepfake Detection Model

Runs inference on all images inside:

test/
├── real/
└── deepfakes/

and reports overall accuracy.

Author: Malik Alfred Lasisi
"""

from pathlib import Path
import sys

BASE_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE_DIR))

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
)

import pandas as pd

from models.image_model.inference import predict_image

# ---------------------------------------------------
# Paths
# ---------------------------------------------------

BASE_DIR = Path(__file__).resolve().parents[1]

TEST_DIR = BASE_DIR / "test"

REAL_DIR = TEST_DIR / "real"

FAKE_DIR = TEST_DIR / "deepfakes"


IMAGE_EXTENSIONS = (
    ".jpg",
    ".jpeg",
    ".png",
    ".bmp",
    ".webp"
)


# ---------------------------------------------------
# Evaluation
# ---------------------------------------------------

results = []

correct = 0

total = 0


def evaluate_folder(folder, expected_label):

    global correct
    global total

    for image_path in folder.iterdir():

        if image_path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue

        prediction = predict_image(str(image_path))

        predicted_label = prediction["prediction"]

        is_correct = predicted_label == expected_label

        if is_correct:
            correct += 1

        total += 1

        results.append({

            "file": image_path.name,

            "expected": expected_label,

            "predicted": predicted_label,

            "confidence": prediction["confidence"],

            "real_probability": prediction["real_probability"],

            "fake_probability": prediction["fake_probability"],

            "correct": is_correct

        })


print("\nEvaluating REAL images...")
evaluate_folder(REAL_DIR, "Real")

print("Evaluating FAKE images...")
evaluate_folder(FAKE_DIR, "Fake")


# ---------------------------------------------------
# Results
# ---------------------------------------------------

df = pd.DataFrame(results)

print("\n==============================")
print("RESULTS")
print("==============================")

print(df)


accuracy = (correct / total) * 100

print("\nOverall Accuracy: {:.2f}%".format(accuracy))


print("\nClassification Report\n")

print(

    classification_report(

        df["expected"],

        df["predicted"]

    )

)


print("\nConfusion Matrix\n")

print(

    confusion_matrix(

        df["expected"],

        df["predicted"]

    )

)


# ---------------------------------------------------
# Save CSV
# ---------------------------------------------------

output_file = TEST_DIR / "image_evaluation_results.csv"

df.to_csv(

    output_file,

    index=False

)

print(f"\nResults saved to:\n{output_file}")