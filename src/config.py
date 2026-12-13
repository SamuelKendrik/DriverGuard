
from pathlib import Path

# Project directories
BASE_DIR = Path(__file__).resolve().parent.parent

DATASET_DIR = BASE_DIR / "dataset" / "processed"
MODEL_DIR = BASE_DIR / "models"
OUTPUT_DIR = BASE_DIR / "outputs"
PLOT_DIR = OUTPUT_DIR / "plots"
REPORT_DIR = OUTPUT_DIR / "reports"

# Dataset configuration
CLASS_NAMES = ["Closed", "Open", "no_yawn", "yawn"]
NUM_CLASSES = len(CLASS_NAMES)

IMG_HEIGHT = 64
IMG_WIDTH = 64
CHANNELS = 3

# Training configuration
BATCH_SIZE = 32
EPOCHS = 20
LEARNING_RATE = 0.001
RANDOM_SEED = 42

# Create output directories
for directory in [
    MODEL_DIR,
    PLOT_DIR,
    REPORT_DIR
]:
    directory.mkdir(parents=True, exist_ok=True)