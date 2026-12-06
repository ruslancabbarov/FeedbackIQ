
from collections import Counter

from app.schemas.feedback import BatchFeedbackAnalysis


def calculate_analytics(
    batch: BatchFeedbackAnalysis
) -> dict:

    analyses = batch.analyses

    if not analyses:
        raise ValueError("Cannot calculate analytics for an empty batch.")

    total_feedback = len(analyses)

    # 1. Sentiment distribution
    sentiment_counts = Counter(
        analysis.sentiment.value
        for analysis in analyses
    )

    sentiment_distribution = {
        sentiment: {
            "count": sentiment_counts.get(sentiment, 0),
            "percentage": round(
                sentiment_counts.get(sentiment, 0)
                / total_feedback * 100,
                2
            )
        }
        for sentiment in ["Positive", "Neutral", "Negative"]
    }

    # 2. Topic distribution (multi-label)
    topic_counts = Counter(
        topic.value
        for analysis in analyses
        for topic in analysis.topics
    )

    topic_distribution = {
        topic: {
            "count": topic_counts.get(topic, 0),
            "percentage": round(
                topic_counts.get(topic, 0)
                / total_feedback * 100,
                2
            )
        }
        for topic in ["Price", "Service", "Quality", "Delivery"]
    }

    # 3. Sarcasm statistics
    sarcastic_count = sum(
        analysis.is_sarcastic
        for analysis in analyses
    )

    # 4. Human review statistics
    human_review_count = sum(
        analysis.needs_human_review
        for analysis in analyses
    )

    # 5. Most discussed topic
    most_discussed_topic = (
        topic_counts.most_common(1)[0][0]
        if topic_counts
        else None
    )

    # 6. Average model-estimated confidence
    average_confidence = round(
        sum(analysis.confidence for analysis in analyses)
        / total_feedback,
        3
    )

    return {
        "total_feedback": total_feedback,
        "sentiment_distribution": sentiment_distribution,
        "topic_distribution": topic_distribution,
        "most_discussed_topic": most_discussed_topic,
        "sarcastic_feedback_count": sarcastic_count,
        "human_review_count": human_review_count,
        "average_model_confidence": average_confidence
    }
