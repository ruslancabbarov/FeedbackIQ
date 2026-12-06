
from enum import Enum
from typing import List

from pydantic import BaseModel, Field


class Sentiment(str, Enum):
    POSITIVE = "Positive"
    NEUTRAL = "Neutral"
    NEGATIVE = "Negative"


class Topic(str, Enum):
    PRICE = "Price"
    SERVICE = "Service"
    QUALITY = "Quality"
    DELIVERY = "Delivery"


class FeedbackAnalysis(BaseModel):
    feedback_id: str = Field(
        description="Unique identifier of the feedback"
    )

    text: str = Field(
        description="Original customer feedback text"
    )

    sentiment: Sentiment

    topics: List[Topic] = Field(
        description="All relevant topics mentioned in the feedback"
    )

    is_sarcastic: bool

    explanation: str = Field(
        description="Short explanation of the classification"
    )

    confidence: float = Field(
        ge=0.0,
        le=1.0,
        description="Model-estimated confidence score"
    )

    needs_human_review: bool = Field(
        description="Whether this feedback should be reviewed by a human"
    )

class BatchFeedbackAnalysis(BaseModel):
    analyses: List[FeedbackAnalysis] = Field(
        description="Analysis results for all submitted customer feedback entries"
    )
