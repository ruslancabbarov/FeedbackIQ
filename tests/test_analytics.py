
from app.services.analytics import calculate_analytics
from app.schemas.feedback import (
    BatchFeedbackAnalysis,
    FeedbackAnalysis,
    Sentiment,
    Topic
)


def test_calculate_analytics():

    batch = BatchFeedbackAnalysis(
        analyses=[
            FeedbackAnalysis(
                feedback_id="FB001",
                text="Excellent quality!",
                sentiment=Sentiment.POSITIVE,
                topics=[Topic.QUALITY],
                is_sarcastic=False,
                explanation="Positive feedback.",
                confidence=0.95,
                needs_human_review=False
            ),
            FeedbackAnalysis(
                feedback_id="FB002",
                text="Delivery was late.",
                sentiment=Sentiment.NEGATIVE,
                topics=[Topic.DELIVERY],
                is_sarcastic=False,
                explanation="Negative feedback.",
                confidence=0.90,
                needs_human_review=True
            ),
            FeedbackAnalysis(
                feedback_id="FB003",
                text="Good price, but poor service.",
                sentiment=Sentiment.NEUTRAL,
                topics=[Topic.PRICE, Topic.SERVICE],
                is_sarcastic=True,
                explanation="Mixed feedback.",
                confidence=0.80,
                needs_human_review=False
            )
        ]
    )

    result = calculate_analytics(batch)

    assert result["total_feedback"] == 3

    assert result["sentiment_distribution"]["Positive"]["count"] == 1
    assert result["sentiment_distribution"]["Negative"]["count"] == 1
    assert result["sentiment_distribution"]["Neutral"]["count"] == 1

    assert result["topic_distribution"]["Quality"]["count"] == 1
    assert result["topic_distribution"]["Delivery"]["count"] == 1

    assert result["most_discussed_topic"] == "Quality"

    assert result["sarcastic_feedback_count"] == 1
    assert result["human_review_count"] == 1

    assert result["average_model_confidence"] == 0.883


def test_empty_analytics():

    batch = BatchFeedbackAnalysis(analyses=[])

    try:
        calculate_analytics(batch)
        assert False, "Expected ValueError for empty batch."
    except ValueError:
        pass
