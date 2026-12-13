import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import tensorflow as tf
import pandas as pd
import matplotlib.pyplot as plt

from src.config import (
    BASE_DIR,
    MODEL_DIR,
    PLOT_DIR,
    REPORT_DIR,
    IMG_HEIGHT,
    IMG_WIDTH,
    BATCH_SIZE,
    EPOCHS
)

from src.dataset import create_dataset
from src.model_binary import build_binary_cnn


TASKS = {
    "eye": {
        "name": "Eye State CNN",
        "directory": BASE_DIR / "dataset" / "binary" / "eye"
    },
    "yawn": {
        "name": "Yawn Detection CNN",
        "directory": BASE_DIR / "dataset" / "binary" / "yawn"
    }
}


def train_task(task_name, config):
    print("\n" + "=" * 50)
    print(f"TRAINING: {config['name']}")
    print("=" * 50)

    dataset_dir = config["directory"]

    train_dataset = create_dataset(
        dataset_dir / "train.csv",
        training=True
    )

    validation_dataset = create_dataset(
        dataset_dir / "validation.csv"
    )

    model = build_binary_cnn(
        model_name=f"DriverGuard_{task_name}"
    )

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

    print(f"\nStarting {task_name} training...")

    history = model.fit(
        train_dataset,
        validation_data=validation_dataset,
        epochs=EPOCHS,
        callbacks=callbacks,
        verbose=1
    )

    # Save weights
    weights_path = MODEL_DIR / f"driverguard_{task_name}.weights.h5"
    model.save_weights(weights_path)

    print(f"\nWeights saved: {weights_path}")

    # Save history
    history_df = pd.DataFrame(history.history)

    history_path = REPORT_DIR / f"{task_name}_history.csv"
    history_df.to_csv(history_path, index_label="epoch")

    # Plot accuracy
    plt.figure(figsize=(9, 5))

    plt.plot(history.history["accuracy"], label="Training")
    plt.plot(history.history["val_accuracy"], label="Validation")

    plt.title(f"DriverGuard - {config['name']} Accuracy")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.legend()
    plt.grid(True)

    plt.savefig(
        PLOT_DIR / f"{task_name}_accuracy.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    # Plot loss
    plt.figure(figsize=(9, 5))

    plt.plot(history.history["loss"], label="Training")
    plt.plot(history.history["val_loss"], label="Validation")

    plt.title(f"DriverGuard - {config['name']} Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(True)

    plt.savefig(
        PLOT_DIR / f"{task_name}_loss.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print(f"\n{config['name']} training completed!")

    return model


def main():
    tf.keras.utils.set_random_seed(42)

    for task_name, config in TASKS.items():
        train_task(task_name, config)

    print("\n====================================")
    print("ALL BINARY MODELS TRAINED!")
    print("====================================")


if __name__ == "__main__":
    main()