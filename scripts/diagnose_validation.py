import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
from sklearn.metrics import confusion_matrix, classification_report

from src.config import CLASS_NAMES, DATASET_DIR, MODEL_DIR
from src.dataset import create_dataset
from src.model_cnn import build_cnn


def main():
    print("Loading CNN model...")

    model = build_cnn()

    weights_path = MODEL_DIR / "driverguard_cnn_best.weights.h5"
    model.load_weights(weights_path)

    print("Loading validation dataset...")

    validation_path = DATASET_DIR / "validation.csv"
    dataset = create_dataset(validation_path, training=False)

    true_labels = []
    predicted_labels = []

    for images, labels in dataset:
        predictions = model.predict(images, verbose=0)

        true_labels.extend(labels.numpy())
        predicted_labels.extend(np.argmax(predictions, axis=1))

    true_labels = np.array(true_labels)
    predicted_labels = np.array(predicted_labels)

    print("\n========== PREDICTION COUNTS ==========")

    for index, class_name in enumerate(CLASS_NAMES):
        actual = np.sum(true_labels == index)
        predicted = np.sum(predicted_labels == index)

        print(
            f"{class_name:10s} | "
            f"Actual: {actual:3d} | "
            f"Predicted: {predicted:3d}"
        )

    print("\n========== CONFUSION MATRIX ==========")
    print("Rows = Actual, Columns = Predicted")
    print(confusion_matrix(
        true_labels,
        predicted_labels,
        labels=range(len(CLASS_NAMES))
    ))

    print("\n========== CLASSIFICATION REPORT ==========")
    print(classification_report(
        true_labels,
        predicted_labels,
        labels=range(len(CLASS_NAMES)),
        target_names=CLASS_NAMES,
        zero_division=0
    ))


if __name__ == "__main__":
    main()