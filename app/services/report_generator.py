
from app.services.batch_analyzer import (
    analyze_batch,
    MAX_BATCH_SIZE
)

from app.services.analytics import calculate_analytics

from app.services.data_processor import (
    load_feedback_file,
    clean_feedback_data,
    prepare_feedback_items
)

from app.schemas.feedback import BatchFeedbackAnalysis


def generate_report(
    feedback_items: list[dict[str, str]]
) -> dict:

    # 1. Validate the complete dataset
    if not feedback_items:
        raise ValueError("Feedback dataset cannot be empty.")

    all_feedback_ids = []

    for item in feedback_items:

        feedback_id = item.get("feedback_id")
        text = item.get("text")

        if not isinstance(feedback_id, str) or not feedback_id.strip():
            raise ValueError("Every feedback must have a valid ID.")

        if not isinstance(text, str) or not text.strip():
            raise ValueError(
                f"Feedback text cannot be empty: {feedback_id}"
            )

        all_feedback_ids.append(feedback_id.strip())

    # Check duplicate IDs across the entire dataset
    if len(all_feedback_ids) != len(set(all_feedback_ids)):
        raise ValueError(
            "Dataset contains duplicate feedback IDs."
        )

    # 2. Split dataset into batches
    batches = [
        feedback_items[i:i + MAX_BATCH_SIZE]
        for i in range(0, len(feedback_items), MAX_BATCH_SIZE)
    ]

    all_analyses = []

    # 3. Analyze each batch
    for batch_number, batch in enumerate(batches, start=1):

        print(
            f"Processing batch {batch_number}/{len(batches)} "
            f"({len(batch)} feedback entries)..."
        )

        batch_results = analyze_batch(batch)

        all_analyses.extend(batch_results.analyses)

    # 4. Combine all analyses
    combined_results = BatchFeedbackAnalysis(
        analyses=all_analyses
    )

    # 5. Calculate complete dataset analytics
    analytics_results = calculate_analytics(combined_results)

    # 6. Build final report
    return {
        "summary": analytics_results,
        "processing": {
            "total_batches": len(batches),
            "batch_size": MAX_BATCH_SIZE,
            "total_processed": len(all_analyses)
        },
        "feedback_analyses": [
            analysis.model_dump(mode="json")
            for analysis in combined_results.analyses
        ]
    }


def generate_report_from_file(file_path: str) -> dict:

    # 1. Load CSV or Excel file
    raw_df = load_feedback_file(file_path)

    # 2. Clean and validate data
    cleaned_df, cleaning_stats = clean_feedback_data(raw_df)

    if cleaned_df.empty:
        raise ValueError(
            "No valid feedback entries found in the file."
        )

    # 3. Convert DataFrame to FeedbackIQ input format
    feedback_items = prepare_feedback_items(cleaned_df)

    # 4. Generate AI report
    report = generate_report(feedback_items)

    # 5. Add data cleaning statistics
    report["data_quality"] = cleaning_stats

    return report
