
from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
LABELS_FILE = DATA_DIR / "labels.csv"

REQUIRED_COLUMNS = {
    "image_path",
    "label",
    "group_id",
    "source",
}

ALLOWED_LABELS = {"genuine", "manipulated"}


def load_and_validate_dataset():
    if not LABELS_FILE.is_file():
        raise FileNotFoundError(
            f"Dataset CSV not found: {LABELS_FILE}"
        )

    df = pd.read_csv(LABELS_FILE, dtype=str).fillna("")

    missing_columns = REQUIRED_COLUMNS - set(df.columns)
    if missing_columns:
        raise ValueError(
            f"Missing CSV columns: {sorted(missing_columns)}"
        )

    if df.empty:
        raise ValueError("The dataset CSV contains no examples.")

    for column in REQUIRED_COLUMNS:
        if (df[column].str.strip() == "").any():
            raise ValueError(
                f"Column '{column}' contains empty values."
            )

    invalid_labels = set(df["label"]) - ALLOWED_LABELS
    if invalid_labels:
        raise ValueError(
            f"Invalid labels: {sorted(invalid_labels)}. "
            "Use 'genuine' or 'manipulated'."
        )

    resolved_paths = []

    for relative_path in df["image_path"]:
        path = (DATA_DIR / relative_path).resolve()

        # Ensure paths stay within the data folder.
        if not path.is_relative_to(DATA_DIR.resolve()):
            raise ValueError(
                f"Image path must stay inside data/: {relative_path}"
            )

        if not path.is_file():
            raise FileNotFoundError(
                f"Image file not found: {path}"
            )

        resolved_paths.append(path)

    df["resolved_path"] = resolved_paths

    duplicate_paths = df["image_path"].duplicated()
    if duplicate_paths.any():
        raise ValueError(
            "Duplicate image paths found in labels.csv."
        )

    print(f"Total labelled images: {len(df)}")
    print("\nLabel counts:")
    print(df["label"].value_counts().to_string())

    print(
        f"\nUnique document groups: {df['group_id'].nunique()}"
    )

    if df["label"].nunique() != 2:
        raise ValueError(
            "Both classes must be present before training."
        )

    if df["group_id"].nunique() < 2:
        raise ValueError(
            "At least two document groups are required."
        )

    return df


if __name__ == "__main__":
    dataset = load_and_validate_dataset()
    print("\nDataset validation passed.")
