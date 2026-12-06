
from app.schemas.feedback import (
    FeedbackAnalysis,
    BatchFeedbackAnalysis,
    Sentiment,
    Topic
)


def test_feedback_schema():

    feedback = FeedbackAnalysis(
        feedback_id="FB001",
        text="Great product, but delivery was slow.",
        sentiment=Sentiment.NEUTRAL,
        topics=[Topic.QUALITY, Topic.DELIVERY],
        is_sarcastic=False,
        explanation="Positive product quality but negative delivery experience.",
        confidence=0.90,
        needs_human_review=False
    )

    assert feedback.feedback_id == "FB001"
    assert feedback.sentiment == Sentiment.NEUTRAL
    assert len(feedback.topics) == 2
    assert 0 <= feedback.confidence <= 1


def test_batch_feedback_schema():

    feedback1 = FeedbackAnalysis(
        feedback_id="FB002",
        text="Great product!",
        sentiment=Sentiment.POSITIVE,
        topics=[Topic.QUALITY],
        is_sarcastic=False,
        explanation="The customer is satisfied with the product.",
        confidence=0.95,
        needs_human_review=False
    )

    feedback2 = FeedbackAnalysis(
        feedback_id="FB003",
        text="Delivery was very late.",
        sentiment=Sentiment.NEGATIVE,
        topics=[Topic.DELIVERY],
        is_sarcastic=False,
        explanation="The customer is unhappy with delivery.",
        confidence=0.90,
        needs_human_review=False
    )

    batch = BatchFeedbackAnalysis(
        analyses=[feedback1, feedback2]
    )

    assert len(batch.analyses) == 2

    assert batch.analyses[0].feedback_id == "FB002"
    assert batch.analyses[0].sentiment == Sentiment.POSITIVE

    assert batch.analyses[1].feedback_id == "FB003"
    assert batch.analyses[1].sentiment == Sentiment.NEGATIVE
