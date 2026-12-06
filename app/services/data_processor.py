
from pathlib import Path

import pandas as pd


REQUIRED_COLUMNS = ["feedback_id", "text"]
SUPPORTED_EXTENSIONS = [".csv", ".xlsx"]


def load_feedback_file(file_path: str) -> pd.DataFrame:
    """
    Load customer feedback from CSV or XLSX files.
    """

    path = Path(file_path)

    if not path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")

    if not path.is_file():
        raise ValueError("The provided path is not a file.")

    extension = path.suffix.lower()

    if extension not in SUPPORTED_EXTENSIONS:
        raise ValueError(
            f"Unsupported file format: {extension}. "
            f"Supported formats: {SUPPORTED_EXTENSIONS}"
        )

    if extension == ".csv":
        try:
            df = pd.read_csv(
                path,
                encoding="utf-8-sig",
                dtype={"feedback_id": "string"}
            )
        except UnicodeDecodeError:
            # Fallback for CSV files saved with a Windows encoding.
            df = pd.read_csv(
                path,
                encoding="cp1252",
                dtype={"feedback_id": "string"}
            )

    else:
        df = pd.read_excel(
            path,
            dtype={"feedback_id": "string"}
        )

    return df


def validate_feedback_columns(df: pd.DataFrame) -> None:
    """
    Check whether all required columns exist.
    """

    if not isinstance(df, pd.DataFrame):
        raise TypeError("Input must be a pandas DataFrame.")

    missing_columns = [
        column
        for column in REQUIRED_COLUMNS
        if column not in df.columns
    ]

    if missing_columns:
        raise ValueError(
            f"Missing required columns: {missing_columns}"
        )


def clean_feedback_data(
    df: pd.DataFrame
) -> tuple[pd.DataFrame, dict]:
    """
    Clean and validate customer feedback data.

    Removes:
    - Rows with missing IDs or feedback text
    - Rows with empty IDs or feedback text
    - Duplicate feedback IDs

    Keeps the first occurrence of duplicate IDs.
    """

    validate_feedback_columns(df)

    original_count = len(df)

    # Work on a copy to avoid modifying the original DataFrame.
    df = df[REQUIRED_COLUMNS].copy()

    # Normalize values while preserving missing values.
    df["feedback_id"] = (
        df["feedback_id"]
        .astype("string")
        .str.strip()
    )

    df["text"] = (
        df["text"]
        .astype("string")
        .str.strip()
    )

    # Remove rows with missing values.
    missing_mask = df[REQUIRED_COLUMNS].isna().any(axis=1)
    missing_removed = int(missing_mask.sum())

    df = df.loc[~missing_mask].copy()

    # Remove rows with empty IDs or empty feedback text.
    empty_mask = (
        (df["feedback_id"] == "")
        | (df["text"] == "")
    )

    empty_removed = int(empty_mask.sum())

    df = df.loc[~empty_mask].copy()

    # Remove duplicate feedback IDs.
    duplicate_count = int(
        df.duplicated(subset=["feedback_id"]).sum()
    )

    df = df.drop_duplicates(
        subset=["feedback_id"],
        keep="first"
    )

    cleaned_count = len(df)

    statistics = {
        "original_rows": original_count,
        "cleaned_rows": cleaned_count,
        "removed_rows": original_count - cleaned_count,
        "missing_values_removed": missing_removed,
        "empty_values_removed": empty_removed,
        "duplicate_ids_removed": duplicate_count,
    }

    return df.reset_index(drop=True), statistics


def prepare_feedback_items(
    df: pd.DataFrame
) -> list[dict[str, str]]:
    """
    Convert a cleaned DataFrame into FeedbackIQ input format.
    """

    validate_feedback_columns(df)

    feedback_items = []

    for row in df.itertuples(index=False):
        feedback_id = str(row.feedback_id).strip()
        text = str(row.text).strip()

        if not feedback_id or not text:
            raise ValueError(
                "Feedback ID and text cannot be empty."
            )

        feedback_items.append({
            "feedback_id": feedback_id,
            "text": text
        })

    return feedback_items
