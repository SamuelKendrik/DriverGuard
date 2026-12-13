import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import tensorflow as tf
import matplotlib.pyplot as plt
import pandas as pd

from src.config import (
    DATASET_DIR,
    MODEL_DIR,
    PLOT_DIR,
    REPORT_DIR,
    EPOCHS
)

from src.dataset import create_dataset
from src.model_cnn import build_cnn


def main():
    tf.keras.utils.set_random_seed(42)

    print("Loading datasets...")

    train_dataset = create_dataset(
        DATASET_DIR / "train.csv",
        training=True
    )

    validation_dataset = create_dataset(
        DATASET_DIR / "validation.csv"
    )

    print("Building CNN model...")

    model = build_cnn()
    model.summary()

    callbacks = [
        tf.keras.callbacks.EarlyStopping(
            monitor="val_loss",
            patience=5,
            restore_best_weights=True,
            verbose=1
        ),

        tf.keras.callbacks.ReduceLROnPlateau(
            monitor="val_loss",
            factor=0.5,
            patience=2,
            min_lr=0.00001,
            verbose=1
        )
    ]

    print("\nStarting CNN training...")

    history = model.fit(
        train_dataset,
        validation_data=validation_dataset,
        epochs=EPOCHS,
        callbacks=callbacks,
        verbose=1,
        shuffle=False
    )

    # Save the best restored model weights
    weights_path = MODEL_DIR / "driverguard_cnn_best.weights.h5"

    model.save_weights(weights_path)

    print(f"\nBest model weights saved: {weights_path}")

    # Save training history
    history_df = pd.DataFrame(history.history)

    history_df.to_csv(
        REPORT_DIR / "training_history.csv",
        index_label="epoch"
    )

    # Accuracy graph
    plt.figure(figsize=(9, 5))

    plt.plot(history.history["accuracy"], label="Training Accuracy")
    plt.plot(history.history["val_accuracy"], label="Validation Accuracy")

    plt.title("DriverGuard CNN - Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.grid(True)

    plt.savefig(
        PLOT_DIR / "training_accuracy.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    # Loss graph
    plt.figure(figsize=(9, 5))

    plt.plot(history.history["loss"], label="Training Loss")
    plt.plot(history.history["val_loss"], label="Validation Loss")

    plt.title("DriverGuard CNN - Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(True)

    plt.savefig(
        PLOT_DIR / "training_loss.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print("\nTraining completed!")
    print("Training graphs saved in outputs/plots/")
    print("Training history saved in outputs/reports/")


if __name__ == "__main__":
    main()