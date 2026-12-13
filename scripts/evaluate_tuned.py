import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    accuracy_score
)

from src.config import BASE_DIR, MODEL_DIR, PLOT_DIR, REPORT_DIR
from src.dataset import create_dataset
from src.model_binary import build_binary_cnn


TASKS = {
    "eye": {
        "name": "Eye State CNN",
        "classes": ["Closed", "Open"],
        "threshold": 0.65
    },
    "yawn": {
        "name": "Yawn Detection CNN",
        "classes": ["no_yawn", "yawn"],
        "threshold": 0.40
    }
}


def evaluate_task(task_name, config):
    print("\n" + "=" * 55)
    print(f"FINAL TEST: {config['name']}")
    print(f"Threshold: {config['threshold']}")
    print("=" * 55)

    dataset_dir = BASE_DIR / "dataset" / "binary" / task_name

    test_dataset = create_dataset(
        dataset_dir / "test.csv",
        training=False
    )

    model = build_binary_cnn(
        model_name=f"DriverGuard_{task_name}"
    )

    model.load_weights(
        MODEL_DIR / f"driverguard_{task_name}.weights.h5"
    )

    true_labels = []
    probabilities = []

    for images, labels in test_dataset:
        predictions = model.predict(images, verbose=0)

        true_labels.extend(labels.numpy())
        probabilities.extend(predictions.flatten())

    true_labels = np.array(true_labels)
    probabilities = np.array(probabilities)

    threshold = config["threshold"]

    predicted_labels = (
        probabilities >= threshold
    ).astype(int)

    accuracy = accuracy_score(
        true_labels,
        predicted_labels
    )

    print(f"\nTest accuracy: {accuracy:.4f}")

    print("\nCLASSIFICATION REPORT")

    print(classification_report(
        true_labels,
        predicted_labels,
        labels=[0, 1],
        target_names=config["classes"],
        zero_division=0,
        digits=4
    ))

    cm = confusion_matrix(
        true_labels,
        predicted_labels,
        labels=[0, 1]
    )

    print("\nCONFUSION MATRIX")
    print("Rows = Actual, Columns = Predicted")
    print(cm)

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=config["classes"]
    )

    display.plot(cmap="Blues", values_format="d")
    plt.title(
        f"{config['name']} - Tuned Test Confusion Matrix"
    )
    plt.tight_layout()

    plt.savefig(
        PLOT_DIR / f"{task_name}_tuned_test_confusion_matrix.png",
        dpi=300
    )

    plt.close()

    # Save final predictions
    test_df = pd.read_csv(
        dataset_dir / "test.csv"
    )

    results = test_df.copy()

    results["probability_positive"] = probabilities
    results["threshold"] = threshold
    results["predicted_label"] = predicted_labels

    results["predicted_class"] = [
        config["classes"][label]
        for label in predicted_labels
    ]

    results.to_csv(
        REPORT_DIR / f"{task_name}_tuned_test_predictions.csv",
        index=False
    )

    print(f"\nSaved tuned test results for {task_name}.")


def main():
    for task_name, config in TASKS.items():
        evaluate_task(task_name, config)

    print("\nTUNED TEST EVALUATION COMPLETED!")


if __name__ == "__main__":
    main()