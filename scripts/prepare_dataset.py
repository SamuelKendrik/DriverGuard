from pathlib import Path
import pandas as pd

from PIL import Image
from sklearn.model_selection import train_test_split

# Project configuration
BASE_DIR = Path(__file__).resolve().parent.parent
SOURCE_DIR = BASE_DIR / "train"
OUTPUT_DIR = BASE_DIR / "dataset" / "processed"

CLASSES = ["Closed", "Open", "no_yawn", "yawn"]
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}

RANDOM_STATE = 42
TEST_SIZE = 0.15
VALIDATION_SIZE = 0.15


def collect_images():
    records = []

    print("Scanning dataset...")

    for label, class_name in enumerate(CLASSES):
        class_dir = SOURCE_DIR / class_name

        if not class_dir.exists():
            raise FileNotFoundError(
                f"Missing class folder: {class_dir}"
            )

        valid_count = 0
        invalid_count = 0

        for image_path in class_dir.iterdir():
            if not image_path.is_file():
                continue

            if image_path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue

            try:
                with Image.open(image_path) as image:
                    image.verify()

                records.append({
                    "filepath": str(image_path.resolve()),
                    "class_name": class_name,
                    "label": label
                })

                valid_count += 1

            except Exception as error:
                invalid_count += 1
                print(f"Invalid image: {image_path.name} ({error})")

        print(
            f"{class_name}: {valid_count} valid, "
            f"{invalid_count} invalid"
        )

    if not records:
        raise ValueError("No valid images found!")

    return pd.DataFrame(records)


def split_dataset(df):
    # First split: training + validation versus testing
    train_val, test = train_test_split(
        df,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=df["label"]
    )

    # Second split: training versus validation
    relative_val_size = VALIDATION_SIZE / (1 - TEST_SIZE)

    train, validation = train_test_split(
        train_val,
        test_size=relative_val_size,
        random_state=RANDOM_STATE,
        stratify=train_val["label"]
    )

    return train, validation, test


def save_splits(train, validation, test):
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    splits = {
        "train.csv": train,
        "validation.csv": validation,
        "test.csv": test
    }

    for filename, dataframe in splits.items():
        output_path = OUTPUT_DIR / filename

        dataframe.to_csv(output_path, index=False)

        print(f"Saved: {output_path}")
        print(f"Images: {len(dataframe)}")


def print_summary(train, validation, test):
    print("\n========== DATASET SUMMARY ==========")

    for name, dataframe in [
        ("TRAINING", train),
        ("VALIDATION", validation),
        ("TESTING", test)
    ]:
        print(f"\n{name}: {len(dataframe)} images")

        print(
            dataframe["class_name"]
            .value_counts()
            .reindex(CLASSES, fill_value=0)
        )

    print("\nTotal images:", len(train) + len(validation) + len(test))
    print("=====================================")


def main():
    df = collect_images()

    print(f"\nTotal valid images: {len(df)}")

    train, validation, test = split_dataset(df)

    save_splits(train, validation, test)

    print_summary(train, validation, test)

    print("\nDataset preparation completed!")


if __name__ == "__main__":
    main()