
import pandas as pd
import pytest

from app.services import report_generator
from app.schemas.feedback import (
    BatchFeedbackAnalysis,
    FeedbackAnalysis,
    Sentiment,
    Topic
)


# Mock AI analysis function
# Real OpenAI API çağırışı etmədən test nəticəsi yaradır.
def fake_analyze_batch(items):

    return BatchFeedbackAnalysis(
        analyses=[
            FeedbackAnalysis(
                feedback_id=item["feedback_id"],
                text=item["text"],
                sentiment=Sentiment.POSITIVE,
                topics=[Topic.QUALITY],
                is_sarcastic=False,
                explanation="Positive feedback.",
                confidence=0.90,
                needs_human_review=False
            )
            for item in items
        ]
    )


# TEST 1: Large dataset batch processing
def test_large_dataset_batch_processing(monkeypatch):

    processed_batch_sizes = []

    def mock_analyze_batch(items):

        processed_batch_sizes.append(len(items))
        return fake_analyze_batch(items)

    monkeypatch.setattr(
        report_generator,
        "analyze_batch",
        mock_analyze_batch
    )

    feedback_items = [
        {
            "feedback_id": f"FB{i:03d}",
            "text": f"Customer feedback number {i}"
        }
        for i in range(1, 24)
    ]

    report = report_generator.generate_report(feedback_items)

    assert processed_batch_sizes == [10, 10, 3]
    assert report["summary"]["total_feedback"] == 23
    assert report["processing"]["total_batches"] == 3
    assert report["processing"]["total_processed"] == 23
    assert len(report["feedback_analyses"]) == 23


# TEST 2: Empty dataset validation
def test_empty_dataset():

    with pytest.raises(ValueError):
        report_generator.generate_report([])


# TEST 3: Duplicate IDs validation
def test_duplicate_ids_across_dataset():

    feedback_items = [
        {
            "feedback_id": "FB001",
            "text": "Great quality!"
        },
        {
            "feedback_id": "FB001",
            "text": "Poor delivery!"
        }
    ]

    with pytest.raises(ValueError):
        report_generator.generate_report(feedback_items)


# TEST 4: CSV file report generation
def test_generate_report_from_csv(tmp_path, monkeypatch):

    # Create a sample CSV dataset
    df = pd.DataFrame({
        "feedback_id": [
            "FB001",
            "FB002",
            "FB002",
            None,
            "FB004"
        ],
        "text": [
            "Excellent quality!",
            "Fast delivery!",
            "Duplicate feedback.",
            "Missing ID.",
            "   "
        ]
    })

    file_path = tmp_path / "customer_feedback.csv"

    df.to_csv(file_path, index=False)

    # Mock AI analysis to avoid real API calls
    def mock_analyze_batch(items):
        return fake_analyze_batch(items)

    monkeypatch.setattr(
        report_generator,
        "analyze_batch",
        mock_analyze_batch
    )

    # Generate report from CSV
    report = report_generator.generate_report_from_file(
        str(file_path)
    )

    # Verify report results
    assert report["summary"]["total_feedback"] == 2

    assert report["processing"]["total_processed"] == 2

    # Verify data cleaning statistics
    assert report["data_quality"]["original_rows"] == 5

    assert report["data_quality"]["cleaned_rows"] == 2

    assert report["data_quality"]["removed_rows"] == 3

    assert report["data_quality"]["duplicate_ids_removed"] == 1


# TEST 5: Excel file report generation
def test_generate_report_from_excel(tmp_path, monkeypatch):

    # Create a sample Excel dataset
    df = pd.DataFrame({
        "feedback_id": [
            "FB101",
            "FB102",
            "FB103"
        ],
        "text": [
            "Excellent product quality!",
            "Delivery was very fast.",
            "Customer service was helpful."
        ]
    })

    file_path = tmp_path / "customer_feedback.xlsx"

    df.to_excel(file_path, index=False)

    # Mock AI analysis
    def mock_analyze_batch(items):
        return fake_analyze_batch(items)

    monkeypatch.setattr(
        report_generator,
        "analyze_batch",
        mock_analyze_batch
    )

    # Generate report from Excel
    report = report_generator.generate_report_from_file(
        str(file_path)
    )

    # Verify results
    assert report["summary"]["total_feedback"] == 3

    assert report["processing"]["total_processed"] == 3

    assert report["data_quality"]["original_rows"] == 3

    assert report["data_quality"]["cleaned_rows"] == 3

    assert report["data_quality"]["removed_rows"] == 0
