import pandas as pd
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

SOURCE_DIR = BASE_DIR / "dataset" / "processed"
OUTPUT_DIR = BASE_DIR / "dataset" / "binary"

SPLITS = ["train", "validation", "test"]

TASKS = {
    "eye": {
        "classes": {
            "Closed": 0,
            "Open": 1
        }
    },
    "yawn": {
        "classes": {
            "no_yawn": 0,
            "yawn": 1
        }
    }
}


def main():
    print("Preparing binary datasets...")

    for task_name, config in TASKS.items():
        task_dir = OUTPUT_DIR / task_name
        task_dir.mkdir(parents=True, exist_ok=True)

        print(f"\n========== {task_name.upper()} ==========")

        for split in SPLITS:
            source_path = SOURCE_DIR / f"{split}.csv"

            df = pd.read_csv(source_path)

            filtered = df[
                df["class_name"].isin(config["classes"])
            ].copy()

            filtered["label"] = filtered["class_name"].map(
                config["classes"]
            )

            filtered.to_csv(
                task_dir / f"{split}.csv",
                index=False
            )

            print(f"\n{split}: {len(filtered)} images")
            print(
                filtered["class_name"]
                .value_counts()
                .sort_index()
            )

    print("\nBinary datasets prepared successfully!")


if __name__ == "__main__":
    main()