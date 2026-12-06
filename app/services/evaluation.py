
import argparse
import ast
import json
from pathlib import Path

import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    confusion_matrix,
    classification_report,
    f1_score,
)
from sklearn.preprocessing import MultiLabelBinarizer


# ============================================================
# PROJECT PATHS
# ============================================================

DEFAULT_DATASET_PATH = Path(
    "data/evaluation/noisy_300_dataset_revised_annotations.csv"
)

DEFAULT_PREDICTIONS_PATH = Path(
    "data/evaluation/results/noisy_300_predictions.csv"
)

RESULTS_DIR = Path("data/evaluation/results")

SENTIMENT_LABELS = ["Positive", "Neutral", "Negative"]
TOPIC_LABELS = ["Price", "Service", "Quality", "Delivery"]


# ============================================================
# DATA LOADING AND VALIDATION
# ============================================================

def load_gold_dataset(dataset_path: Path) -> pd.DataFrame:
    """Load and validate revised manually labelled dataset."""

    if not dataset_path.exists():
        raise FileNotFoundError(
            f"Gold dataset not found: {dataset_path}"
        )

    df = pd.read_csv(
        dataset_path,
        dtype={"feedback_id": "string"}
    )

    required_columns = [
        "feedback_id",
        "text",
        "language",
        "gold_sentiment",
        "gold_topics",
        "gold_is_sarcastic",
    ]

    missing = [
        column for column in required_columns
        if column not in df.columns
    ]

    if missing:
        raise ValueError(f"Missing Gold Dataset columns: {missing}")

    if df.empty:
        raise ValueError("Gold Dataset is empty.")

    df["feedback_id"] = df["feedback_id"].str.strip()

    if df["feedback_id"].isnull().any():
        raise ValueError("Gold feedback IDs cannot be empty.")

    if df["feedback_id"].duplicated().any():
        raise ValueError("Duplicate Gold feedback IDs found.")

    non_nullable = [
        "text",
        "language",
        "gold_sentiment",
        "gold_is_sarcastic",
    ]

    if df[non_nullable].isnull().any().any():
        raise ValueError("Required Gold Dataset values cannot be empty.")

    for column in ["text", "language", "gold_sentiment"]:
        df[column] = df[column].astype(str).str.strip()

    if (df["text"] == "").any():
        raise ValueError("Feedback text cannot be empty.")

    invalid_sentiments = (
        set(df["gold_sentiment"]) - set(SENTIMENT_LABELS)
    )

    if invalid_sentiments:
        raise ValueError(
            f"Invalid Gold sentiment labels: {invalid_sentiments}"
        )

    df["gold_topics"] = df["gold_topics"].fillna("")

    return df


def parse_topics(value) -> list[str]:
    """Parse pipe-separated or Python-list topic values."""

    if value is None:
        return []

    if isinstance(value, list):
        topics = value

    elif pd.isna(value) or str(value).strip() == "":
        return []

    else:
        raw = str(value).strip()

        if raw.startswith("[") and raw.endswith("]"):
            try:
                topics = ast.literal_eval(raw)
            except (ValueError, SyntaxError):
                raise ValueError(
                    f"Invalid topic format: {value}"
                )
        else:
            topics = raw.split("|")

    if not isinstance(topics, list):
        raise ValueError(f"Topics must be a list: {value}")

    topics = [
        str(topic).strip()
        for topic in topics
        if str(topic).strip()
    ]

    invalid_topics = set(topics) - set(TOPIC_LABELS)

    if invalid_topics:
        raise ValueError(f"Invalid topics: {invalid_topics}")

    if len(topics) != len(set(topics)):
        raise ValueError(f"Duplicate topics found: {topics}")

    return topics


def parse_boolean(value) -> bool:
    """Convert CSV boolean representations into Python booleans."""

    if isinstance(value, bool):
        return value

    if pd.isna(value):
        raise ValueError("Boolean value cannot be empty.")

    value = str(value).strip().lower()

    if value in ["true", "1", "yes"]:
        return True

    if value in ["false", "0", "no"]:
        return False

    raise ValueError(f"Invalid boolean value: {value}")


# ============================================================
# LOAD EXISTING MODEL PREDICTIONS
# ============================================================

def load_existing_predictions(
    predictions_path: Path
) -> pd.DataFrame:
    """Load existing predictions without making API calls."""

    if not predictions_path.exists():
        raise FileNotFoundError(
            f"Predictions file not found: {predictions_path}"
        )

    df = pd.read_csv(
        predictions_path,
        dtype={"feedback_id": "string"}
    )

    required_columns = [
        "feedback_id",
        "pred_sentiment",
        "pred_topics",
        "pred_is_sarcastic",
        "confidence",
        "needs_human_review",
    ]

    missing = [
        column for column in required_columns
        if column not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing prediction columns: {missing}"
        )

    if df.empty:
        raise ValueError("Predictions file is empty.")

    df["feedback_id"] = df["feedback_id"].str.strip()

    if df["feedback_id"].isnull().any():
        raise ValueError("Prediction IDs cannot be empty.")

    if df["feedback_id"].duplicated().any():
        raise ValueError("Duplicate prediction IDs found.")

    df["pred_sentiment"] = (
        df["pred_sentiment"].astype(str).str.strip()
    )

    invalid_sentiments = (
        set(df["pred_sentiment"]) - set(SENTIMENT_LABELS)
    )

    if invalid_sentiments:
        raise ValueError(
            f"Invalid predicted sentiments: {invalid_sentiments}"
        )

    df["pred_topics"] = df["pred_topics"].apply(parse_topics)

    df["pred_is_sarcastic"] = (
        df["pred_is_sarcastic"].apply(parse_boolean)
    )

    df["needs_human_review"] = (
        df["needs_human_review"].apply(parse_boolean)
    )

    df["confidence"] = pd.to_numeric(
        df["confidence"],
        errors="raise"
    )

    if not df["confidence"].between(0, 1).all():
        raise ValueError(
            "Confidence values must be between 0 and 1."
        )

    return df


# ============================================================
# SENTIMENT EVALUATION
# ============================================================

def evaluate_sentiment(df: pd.DataFrame) -> dict:
    """Calculate sentiment classification metrics."""

    y_true = df["gold_sentiment"].tolist()
    y_pred = df["pred_sentiment"].tolist()

    precision, recall, macro_f1, _ = (
        precision_recall_fscore_support(
            y_true,
            y_pred,
            labels=SENTIMENT_LABELS,
            average="macro",
            zero_division=0,
        )
    )

    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_precision": float(precision),
        "macro_recall": float(recall),
        "macro_f1": float(macro_f1),

        "confusion_matrix": confusion_matrix(
            y_true,
            y_pred,
            labels=SENTIMENT_LABELS,
        ).tolist(),

        "classification_report": classification_report(
            y_true,
            y_pred,
            labels=SENTIMENT_LABELS,
            zero_division=0,
            output_dict=True,
        ),
    }


# ============================================================
# TOPIC EVALUATION
# ============================================================

def evaluate_topics(df: pd.DataFrame) -> dict:
    """Calculate multi-label topic classification metrics."""

    mlb = MultiLabelBinarizer(classes=TOPIC_LABELS)

    y_true = mlb.fit_transform(df["gold_topics"])
    y_pred = mlb.transform(df["pred_topics"])

    precision, recall, macro_f1, _ = (
        precision_recall_fscore_support(
            y_true,
            y_pred,
            average="macro",
            zero_division=0,
        )
    )

    exact_match = float(
        (y_true == y_pred).all(axis=1).mean()
    )

    return {
        "micro_f1": float(
            f1_score(
                y_true,
                y_pred,
                average="micro",
                zero_division=0,
            )
        ),

        "macro_f1": float(macro_f1),
        "macro_precision": float(precision),
        "macro_recall": float(recall),
        "exact_match": exact_match,

        "per_topic": classification_report(
            y_true,
            y_pred,
            target_names=TOPIC_LABELS,
            zero_division=0,
            output_dict=True,
        ),
    }


# ============================================================
# SARCASM EVALUATION
# ============================================================

def evaluate_sarcasm(df: pd.DataFrame) -> dict:
    """Calculate sarcasm detection metrics."""

    y_true = df["gold_is_sarcastic"].tolist()
    y_pred = df["pred_is_sarcastic"].tolist()

    precision, recall, f1, _ = (
        precision_recall_fscore_support(
            y_true,
            y_pred,
            average="binary",
            zero_division=0,
        )
    )

    return {
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "accuracy": float(accuracy_score(y_true, y_pred)),
    }


# ============================================================
# LANGUAGE EVALUATION
# ============================================================

def evaluate_by_language(df: pd.DataFrame) -> dict:
    """Calculate metrics separately for each language."""

    results = {}

    for language in sorted(df["language"].unique()):

        subset = df[df["language"] == language]

        results[language] = {
            "sample_count": len(subset),
            "sentiment": evaluate_sentiment(subset),
            "topics": evaluate_topics(subset),
            "sarcasm": evaluate_sarcasm(subset),
        }

    return results


# ============================================================
# NOISE VARIANT EVALUATION
# ============================================================

def evaluate_by_noise_variant(df: pd.DataFrame) -> dict:
    """Compare model performance across noise variants."""

    if "noise_variant" not in df.columns:
        return {}

    results = {}

    for variant in sorted(
        df["noise_variant"].dropna().unique()
    ):

        subset = df[df["noise_variant"] == variant]

        sentiment = evaluate_sentiment(subset)
        topics = evaluate_topics(subset)
        sarcasm = evaluate_sarcasm(subset)

        results[str(variant)] = {
            "sample_count": len(subset),
            "sentiment_accuracy": sentiment["accuracy"],
            "sentiment_macro_f1": sentiment["macro_f1"],
            "topic_micro_f1": topics["micro_f1"],
            "topic_macro_f1": topics["macro_f1"],
            "topic_exact_match": topics["exact_match"],
            "sarcasm_f1": sarcasm["f1"],
        }

    return results


# ============================================================
# ERROR ANALYSIS
# ============================================================

def create_error_report(df: pd.DataFrame) -> pd.DataFrame:
    """Identify incorrect sentiment, topic and sarcasm predictions."""

    df = df.copy()

    df["sentiment_correct"] = (
        df["gold_sentiment"] == df["pred_sentiment"]
    )

    df["topics_correct"] = df.apply(
        lambda row: set(row["gold_topics"])
        == set(row["pred_topics"]),
        axis=1,
    )

    df["sarcasm_correct"] = (
        df["gold_is_sarcastic"]
        == df["pred_is_sarcastic"]
    )

    errors = df[
        ~df["sentiment_correct"]
        | ~df["topics_correct"]
        | ~df["sarcasm_correct"]
    ].copy()

    return errors


# ============================================================
# MAIN EVALUATION PIPELINE
# ============================================================

def run_evaluation(
    dataset_path: Path = DEFAULT_DATASET_PATH,
    predictions_path: Path = DEFAULT_PREDICTIONS_PATH,
    output_prefix: str = "noisy_300_revised_annotations",
) -> dict:

    """Evaluate existing predictions against revised gold annotations."""

    dataset_path = Path(dataset_path)
    predictions_path = Path(predictions_path)

    print("\n========== FEEDBACKIQ REVISED EVALUATION ==========\n")

    print("Gold dataset:", dataset_path)
    print("Existing predictions:", predictions_path)

    # Load both datasets.
    gold_df = load_gold_dataset(dataset_path)
    predictions_df = load_existing_predictions(predictions_path)

    print("\nGold dataset loaded:", len(gold_df), "reviews")
    print("Predictions loaded:", len(predictions_df), "reviews")

    # Normalize labels.
    gold_df["gold_topics"] = (
        gold_df["gold_topics"].apply(parse_topics)
    )

    gold_df["gold_is_sarcastic"] = (
        gold_df["gold_is_sarcastic"].apply(parse_boolean)
    )

    # Verify exact ID matching.
    gold_ids = set(gold_df["feedback_id"])
    prediction_ids = set(predictions_df["feedback_id"])

    missing_predictions = gold_ids - prediction_ids
    extra_predictions = prediction_ids - gold_ids

    if missing_predictions or extra_predictions:
        raise ValueError(
            "Feedback ID mismatch.\n"
            f"Missing predictions: {sorted(missing_predictions)[:10]}\n"
            f"Extra predictions: {sorted(extra_predictions)[:10]}"
        )

    # Keep only prediction columns needed for evaluation.
    prediction_columns = [
        "feedback_id",
        "pred_sentiment",
        "pred_topics",
        "pred_is_sarcastic",
        "confidence",
        "needs_human_review",
    ]

    predictions_df = predictions_df[prediction_columns].copy()

    # Merge revised gold annotations with predictions by feedback_id.
    evaluation_df = gold_df.merge(
        predictions_df,
        on="feedback_id",
        how="inner",
        validate="one_to_one",
    )

    # Calculate overall metrics.
    sentiment_metrics = evaluate_sentiment(evaluation_df)
    topic_metrics = evaluate_topics(evaluation_df)
    sarcasm_metrics = evaluate_sarcasm(evaluation_df)

    language_metrics = evaluate_by_language(evaluation_df)
    noise_metrics = evaluate_by_noise_variant(evaluation_df)

    # Generate error report.
    errors_df = create_error_report(evaluation_df)

    # Prepare results.
    results = {
        "dataset_name": dataset_path.name,
        "predictions_file": predictions_path.name,
        "dataset_size": len(evaluation_df),

        "sentiment": sentiment_metrics,
        "topics": topic_metrics,
        "sarcasm": sarcasm_metrics,

        "language_comparison": language_metrics,
        "noise_variant_comparison": noise_metrics,

        "diagnostics": {
            "average_model_confidence": float(
                evaluation_df["confidence"].mean()
            ),

            "human_review_count": int(
                evaluation_df["needs_human_review"].sum()
            ),

            "human_review_percentage": float(
                evaluation_df["needs_human_review"].mean() * 100
            ),

            "feedback_id_match": True,
            "api_calls_made": 0,
        },
    }

    # Save output files.
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    results_path = (
        RESULTS_DIR / f"{output_prefix}_evaluation_results.json"
    )

    evaluation_path = (
        RESULTS_DIR / f"{output_prefix}_predictions.csv"
    )

    errors_path = (
        RESULTS_DIR / f"{output_prefix}_errors.csv"
    )

    with open(results_path, "w", encoding="utf-8") as file:
        json.dump(
            results,
            file,
            indent=4,
            ensure_ascii=False,
        )

    evaluation_df.to_csv(
        evaluation_path,
        index=False,
        encoding="utf-8-sig",
    )

    errors_df.to_csv(
        errors_path,
        index=False,
        encoding="utf-8-sig",
    )

    # Print summary.
    print("\n========== SENTIMENT METRICS ==========")

    print("Accuracy:", round(sentiment_metrics["accuracy"], 4))
    print("Macro Precision:", round(sentiment_metrics["macro_precision"], 4))
    print("Macro Recall:", round(sentiment_metrics["macro_recall"], 4))
    print("Macro F1:", round(sentiment_metrics["macro_f1"], 4))

    print("\n========== TOPIC METRICS ==========")

    print("Micro F1:", round(topic_metrics["micro_f1"], 4))
    print("Macro F1:", round(topic_metrics["macro_f1"], 4))
    print("Exact Match:", round(topic_metrics["exact_match"], 4))

    print("\nPer-topic metrics:")

    for topic, metrics in topic_metrics["per_topic"].items():

        if topic in TOPIC_LABELS:
            print(
                f"{topic}: "
                f"Precision={metrics['precision']:.4f}, "
                f"Recall={metrics['recall']:.4f}, "
                f"F1={metrics['f1-score']:.4f}"
            )

    print("\n========== SARCASM METRICS ==========")

    print("Precision:", round(sarcasm_metrics["precision"], 4))
    print("Recall:", round(sarcasm_metrics["recall"], 4))
    print("F1:", round(sarcasm_metrics["f1"], 4))
    print("Accuracy:", round(sarcasm_metrics["accuracy"], 4))

    print("\n========== LANGUAGE COMPARISON ==========")

    for language, metrics in language_metrics.items():

        print(
            f"{language}: "
            f"Samples={metrics['sample_count']}, "
            f"Sentiment Accuracy="
            f"{metrics['sentiment']['accuracy']:.4f}, "
            f"Sentiment Macro F1="
            f"{metrics['sentiment']['macro_f1']:.4f}, "
            f"Topic Micro F1="
            f"{metrics['topics']['micro_f1']:.4f}, "
            f"Sarcasm F1="
            f"{metrics['sarcasm']['f1']:.4f}"
        )

    print("\n========== NOISE VARIANT COMPARISON ==========")

    for variant, metrics in noise_metrics.items():

        print(
            f"{variant}: "
            f"Samples={metrics['sample_count']}, "
            f"Sentiment F1={metrics['sentiment_macro_f1']:.4f}, "
            f"Topic Micro F1={metrics['topic_micro_f1']:.4f}, "
            f"Topic Exact Match={metrics['topic_exact_match']:.4f}"
        )

    print("\n========== DIAGNOSTICS ==========")

    print(
        "Average confidence:",
        round(results["diagnostics"]["average_model_confidence"], 4),
    )

    print(
        "Human review count:",
        results["diagnostics"]["human_review_count"],
    )

    print(
        "Human review percentage:",
        round(results["diagnostics"]["human_review_percentage"], 2),
        "%",
    )

    print("Incorrect feedback rows:", len(errors_df))
    print("API calls made: 0")

    print("\n========== OUTPUT FILES ==========")

    print("Evaluation results:", results_path)
    print("Evaluation predictions:", evaluation_path)
    print("Error report:", errors_path)

    return results


# ============================================================
# COMMAND LINE INTERFACE
# ============================================================

if __name__ == "__main__":

    parser = argparse.ArgumentParser(
        description=(
            "Evaluate existing FeedbackIQ predictions "
            "against revised annotations."
        )
    )

    parser.add_argument(
        "--dataset",
        type=str,
        default=str(DEFAULT_DATASET_PATH),
        help="Path to the revised Gold Dataset.",
    )

    parser.add_argument(
        "--predictions",
        type=str,
        default=str(DEFAULT_PREDICTIONS_PATH),
        help="Path to existing model predictions.",
    )

    parser.add_argument(
        "--output-prefix",
        type=str,
        default="noisy_300_revised_annotations",
        help="Prefix for evaluation output files.",
    )

    args = parser.parse_args()

    run_evaluation(
        dataset_path=Path(args.dataset),
        predictions_path=Path(args.predictions),
        output_prefix=args.output_prefix,
    )
