import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
import tensorflow as tf

from src.config import CLASS_NAMES, DATASET_DIR, MODEL_DIR
from src.model_cnn import build_cnn


def inspect_split(model, filename):
    df = pd.read_csv(DATASET_DIR / filename)

    paths = df["filepath"].astype(str).values
    labels = df["label"].astype("int32").values

    images = []

    for path in paths:
        image = tf.io.read_file(path)
        image = tf.io.decode_image(
            image, channels=3, expand_animations=False
        )
        image.set_shape([None, None, 3])
        image = tf.image.resize(image, [64, 64])
        image = tf.cast(image, tf.float32) / 255.0
        images.append(image.numpy())

    images = np.array(images)

    probabilities = model.predict(images, batch_size=32, verbose=0)
    predictions = np.argmax(probabilities, axis=1)

    print(f"\n========== {filename.upper()} ==========")
    print("Accuracy:", np.mean(predictions == labels))
    print("Image pixel range:", images.min(), "to", images.max())
    print("Average pixel value:", images.mean())
    print("Prediction counts:")

    for index, name in enumerate(CLASS_NAMES):
        print(
            f"{name:10s}: "
            f"{np.sum(predictions == index)} predictions"
        )

    print("\nAverage prediction probability per class:")

    for index, name in enumerate(CLASS_NAMES):
        print(
            f"{name:10s}: "
            f"{probabilities[:, index].mean():.4f}"
        )


def main():
    model = build_cnn()
    model.load_weights(
        MODEL_DIR / "driverguard_cnn_best.weights.h5"
    )

    inspect_split(model, "train.csv")
    inspect_split(model, "validation.csv")


if __name__ == "__main__":
    main()