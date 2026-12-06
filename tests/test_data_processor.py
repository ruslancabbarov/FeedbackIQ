
import pandas as pd
import pytest

from app.services.data_processor import (
    load_feedback_file,
    validate_feedback_columns,
    clean_feedback_data,
    prepare_feedback_items
)


def test_validate_feedback_columns():

    df = pd.DataFrame({
        "feedback_id": ["FB001"],
        "text": ["Great product!"]
    })

    validate_feedback_columns(df)


def test_missing_columns():

    df = pd.DataFrame({
        "customer_name": ["John"]
    })

    with pytest.raises(ValueError):
        validate_feedback_columns(df)


def test_clean_feedback_data():

    df = pd.DataFrame({
        "feedback_id": [
            "FB001",
            "FB002",
            "FB002",
            None,
            "FB004"
        ],
        "text": [
            "Great product!",
            "Slow delivery.",
            "Duplicate review.",
            "Empty ID.",
            "   "
        ]
    })

    cleaned_df, stats = clean_feedback_data(df)

    assert len(cleaned_df) == 2
    assert stats["original_rows"] == 5
    assert stats["cleaned_rows"] == 2
    assert stats["removed_rows"] == 3
    assert stats["duplicate_ids_removed"] == 1


def test_prepare_feedback_items():

    df = pd.DataFrame({
        "feedback_id": ["FB001", "FB002"],
        "text": ["Great product!", "Slow delivery."]
    })

    items = prepare_feedback_items(df)

    assert len(items) == 2
    assert items[0]["feedback_id"] == "FB001"
    assert items[1]["text"] == "Slow delivery."


def test_load_csv_file(tmp_path):

    df = pd.DataFrame({
        "feedback_id": ["FB001"],
        "text": ["Excellent service!"]
    })

    file_path = tmp_path / "feedback.csv"

    df.to_csv(file_path, index=False)

    loaded_df = load_feedback_file(str(file_path))

    assert len(loaded_df) == 1
    assert loaded_df.iloc[0]["feedback_id"] == "FB001"


def test_unsupported_file_format(tmp_path):

    file_path = tmp_path / "feedback.txt"
    file_path.write_text("Sample feedback")

    with pytest.raises(ValueError):
        load_feedback_file(str(file_path))


def test_file_not_found():

    with pytest.raises(FileNotFoundError):
        load_feedback_file("nonexistent.csv")
