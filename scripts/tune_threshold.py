import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
from sklearn.metrics import precision_score, recall_score, f1_score

from src.config import BASE_DIR, MODEL_DIR
from src.dataset import create_dataset
from src.model_binary import build_binary_cnn


def get_predictions(task_name):
    dataset_dir = BASE_DIR / "dataset" / "binary" / task_name

    dataset = create_dataset(
        dataset_dir / "validation.csv",
        training=False
    )

    model = build_binary_cnn(f"DriverGuard_{task_name}")

    model.load_weights(
        MODEL_DIR / f"driverguard_{task_name}.weights.h5"
    )

    true_labels = []
    probabilities = []

    for images, labels in dataset:
        predictions = model.predict(images, verbose=0)

        true_labels.extend(labels.numpy())
        probabilities.extend(predictions.flatten())

    return np.array(true_labels), np.array(probabilities)


def tune_task(task_name):
    print("\n" + "=" * 60)
    print(f"THRESHOLD ANALYSIS: {task_name.upper()}")
    print("=" * 60)

    y_true, probabilities = get_predictions(task_name)

    thresholds = [0.30, 0.35, 0.40, 0.45, 0.50, 0.55, 0.60, 0.65, 0.70]

    print(
        f"{'Threshold':<12}"
        f"{'Precision':<12}"
        f"{'Recall':<12}"
        f"{'F1-score':<12}"
    )

    for threshold in thresholds:
        y_pred = (probabilities >= threshold).astype(int)

        precision = precision_score(
            y_true, y_pred, zero_division=0
        )
        recall = recall_score(
            y_true, y_pred, zero_division=0
        )
        f1 = f1_score(
            y_true, y_pred, zero_division=0
        )

        print(
            f"{threshold:<12.2f}"
            f"{precision:<12.4f}"
            f"{recall:<12.4f}"
            f"{f1:<12.4f}"
        )


def main():
    tune_task("eye")
    tune_task("yawn")


if __name__ == "__main__":
    main()