
import pytest

from app.services.batch_analyzer import analyze_batch


def test_empty_batch():
    with pytest.raises(ValueError):
        analyze_batch([])


def test_batch_exceeds_limit():
    feedback_items = [
        {
            "feedback_id": f"FB{i}",
            "text": f"Feedback number {i}"
        }
        for i in range(11)
    ]

    with pytest.raises(ValueError):
        analyze_batch(feedback_items)


def test_duplicate_feedback_ids():
    feedback_items = [
        {
            "feedback_id": "FB001",
            "text": "Good product"
        },
        {
            "feedback_id": "FB001",
            "text": "Bad delivery"
        }
    ]

    with pytest.raises(ValueError):
        analyze_batch(feedback_items)


def test_empty_feedback_text():
    feedback_items = [
        {
            "feedback_id": "FB001",
            "text": "   "
        }
    ]

    with pytest.raises(ValueError):
        analyze_batch(feedback_items)
