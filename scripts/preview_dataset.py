import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import matplotlib.pyplot as plt
from PIL import Image

from src.config import DATASET_DIR, CLASS_NAMES

df = pd.read_csv(DATASET_DIR / "train.csv")

fig, axes = plt.subplots(4, 5, figsize=(12, 10))

for class_index, class_name in enumerate(CLASS_NAMES):
    samples = df[df["class_name"] == class_name].sample(
        n=5, random_state=42
    )

    for column, (_, row) in enumerate(samples.iterrows()):
        image = Image.open(row["filepath"]).convert("RGB")

        ax = axes[class_index, column]
        ax.imshow(image)
        ax.axis("off")
        ax.set_title(class_name)

plt.tight_layout()

output = PROJECT_ROOT / "outputs" / "plots" / "dataset_preview.png"
plt.savefig(output, dpi=150)
plt.close()

print(f"Preview saved: {output}")