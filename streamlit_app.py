
import io

import httpx
import pandas as pd
import plotly.express as px
import streamlit as st


# ============================================================
# CONFIGURATION
# ============================================================

API_URL = "http://127.0.0.1:8000/analyze/file"

try:
    API_URL = st.secrets["API_URL"]
except Exception:
    pass

REQUEST_TIMEOUT = 300
MAX_FILE_SIZE = 10 * 1024 * 1024  # 10 MB

st.set_page_config(
    page_title="FeedbackIQ | Customer Intelligence",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ============================================================
# CUSTOM STYLING
# ============================================================

st.markdown(
    """
    <style>
    .main {
        background-color: #0E1117;
    }

    [data-testid="stMetric"] {
        background-color: #1B202B;
        padding: 18px;
        border-radius: 12px;
        border: 1px solid #303746;
    }

    .stMetric label {
        color: #AAB4C3 !important;
    }

    h1, h2, h3 {
        color: #F1F5F9;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def get_percentage(distribution, sentiment):
    return distribution.get(sentiment, {}).get("percentage", 0)


def get_count(distribution, sentiment):
    return distribution.get(sentiment, {}).get("count", 0)


def build_dataframe(feedback_analyses):
    """Convert API feedback results into a display-friendly DataFrame."""

    rows = []

    for item in feedback_analyses:
        rows.append({
            "Feedback ID": item.get("feedback_id", ""),
            "Feedback": item.get("text", ""),
            "Sentiment": item.get("sentiment", "Unknown"),
            "Topics": ", ".join(item.get("topics", []))
            if isinstance(item.get("topics"), list)
            else str(item.get("topics", "")),
            "Sarcastic": item.get("is_sarcastic", False),
            "Confidence": item.get("confidence", 0),
            "Human Review": item.get("needs_human_review", False),
            "Explanation": item.get("explanation", ""),
        })

    return pd.DataFrame(rows)


def read_uploaded_file(uploaded_file):
    """Read CSV or Excel files into a DataFrame."""

    file_bytes = uploaded_file.getvalue()

    if not file_bytes:
        raise ValueError("The uploaded file is empty.")

    if len(file_bytes) > MAX_FILE_SIZE:
        raise ValueError("File size exceeds the 10 MB limit.")

    if uploaded_file.name.lower().endswith(".csv"):
        try:
            df = pd.read_csv(
                io.BytesIO(file_bytes),
                encoding="utf-8-sig",
            )
        except UnicodeDecodeError:
            df = pd.read_csv(
                io.BytesIO(file_bytes),
                encoding="cp1252",
            )

    elif uploaded_file.name.lower().endswith(".xlsx"):
        df = pd.read_excel(io.BytesIO(file_bytes))

    else:
        raise ValueError("Unsupported file format.")

    if df.empty:
        raise ValueError("The uploaded dataset contains no records.")

    if len(df.columns) == 0:
        raise ValueError("The uploaded file contains no columns.")

    if not df.columns.is_unique:
        raise ValueError(
            "The uploaded file contains duplicate column names. "
            "Please rename the columns and upload it again."
        )

    return df


def detect_text_column(columns):
    """Suggest a likely feedback text column."""

    candidates = [
        "text",
        "feedback",
        "review",
        "comment",
        "customer_feedback",
        "review_text",
        "message",
        "customer_review",
        "feedback_text",
        "description",
    ]

    normalized_columns = {
        str(column).strip().lower(): column
        for column in columns
    }

    for candidate in candidates:
        if candidate in normalized_columns:
            return normalized_columns[candidate]

    return columns[0]


def prepare_api_dataframe(df, text_column, id_column):
    """
    Convert company datasets into FeedbackIQ's standard API format.

    Required output:
    - feedback_id
    - text
    """

    if text_column not in df.columns:
        raise ValueError("Selected feedback column does not exist.")

    if id_column != "Auto-generate IDs" and id_column not in df.columns:
        raise ValueError("Selected ID column does not exist.")

    if id_column == text_column:
        raise ValueError(
            "Feedback text and ID columns cannot be the same."
        )

    result = pd.DataFrame()

    # Normalize feedback text.
    result["text"] = (
        df[text_column]
        .astype("string")
        .str.strip()
    )

    # Remove missing and empty feedback.
    valid_text_mask = (
        result["text"].notna()
        & result["text"].ne("")
    )

    removed_empty = int((~valid_text_mask).sum())

    result = result.loc[valid_text_mask].copy()

    if result.empty:
        raise ValueError(
            "No valid feedback text was found in the selected column."
        )

    # Use existing IDs or generate new ones.
    if id_column == "Auto-generate IDs":

        result["feedback_id"] = [
            f"FB{i:06d}"
            for i in range(1, len(result) + 1)
        ]

    else:

        result["feedback_id"] = (
            df.loc[result.index, id_column]
            .astype("string")
            .str.strip()
        )

        # Generate IDs for missing or empty ID values.
        used_ids = set(
            result["feedback_id"]
            .dropna()
            .loc[lambda values: values.ne("")]
            .tolist()
        )

        missing_id_mask = (
            result["feedback_id"].isna()
            | result["feedback_id"].eq("")
        )

        generated_count = 0

        for index in result.index[missing_id_mask]:

            generated_count += 1
            candidate = f"FB_AUTO_{generated_count:06d}"

            while candidate in used_ids:
                generated_count += 1
                candidate = f"FB_AUTO_{generated_count:06d}"

            result.loc[index, "feedback_id"] = candidate
            used_ids.add(candidate)

    # Convert IDs to clean strings.
    result["feedback_id"] = result["feedback_id"].astype("string")

    # Check duplicate IDs before sending to the API.
    duplicate_count = int(
        result["feedback_id"].duplicated().sum()
    )

    if duplicate_count > 0:
        raise ValueError(
            f"Found {duplicate_count} duplicate feedback IDs. "
            "Please correct the ID column or select Auto-generate IDs."
        )

    result = result[["feedback_id", "text"]].reset_index(drop=True)

    statistics = {
        "uploaded_rows": len(df),
        "valid_feedback_rows": len(result),
        "empty_feedback_removed": removed_empty,
    }

    return result, statistics


# ============================================================
# HEADER
# ============================================================

st.title("📊 FeedbackIQ")
st.caption("AI-POWERED CUSTOMER FEEDBACK INTELLIGENCE PLATFORM")

st.markdown(
    "Analyze customer feedback, discover sentiment patterns, "
    "identify business issues, and support data-driven decisions."
)


# ============================================================
# SIDEBAR - DATA UPLOAD AND MAPPING
# ============================================================

uploaded_df = None
upload_error = None
text_column = None
id_column_choice = None
analyze_button = False
file_bytes = None

with st.sidebar:

    st.title("FeedbackIQ")
    st.caption("CUSTOMER INTELLIGENCE")

    st.divider()

    st.subheader("Upload Dataset")

    uploaded_file = st.file_uploader(
        "Choose CSV or Excel file",
        type=["csv", "xlsx"],
        help="Upload a dataset containing customer feedback.",
    )

    if uploaded_file is not None:

        try:

            file_bytes = uploaded_file.getvalue()

            if len(file_bytes) > MAX_FILE_SIZE:
                raise ValueError(
                    "File size exceeds the 10 MB limit."
                )

            uploaded_df = read_uploaded_file(uploaded_file)

            st.success(
                f"Dataset loaded: {len(uploaded_df):,} rows"
            )

            columns = list(uploaded_df.columns)

            detected_column = detect_text_column(columns)

            text_column = st.selectbox(
                "Select feedback text column",
                options=columns,
                index=columns.index(detected_column),
                help="Choose the column containing customer reviews or feedback.",
            )

            id_options = ["Auto-generate IDs"] + columns

            default_id = (
                "feedback_id"
                if "feedback_id" in columns
                else "Auto-generate IDs"
            )

            id_column_choice = st.selectbox(
                "Select ID column",
                options=id_options,
                index=id_options.index(default_id),
                help=(
                    "Choose an existing unique ID column "
                    "or let FeedbackIQ generate IDs."
                ),
            )

        except Exception as error:
            upload_error = str(error)

    st.divider()

    analyze_button = st.button(
        "🚀 Analyze Feedback",
        type="primary",
        use_container_width=True,
        disabled=(
            uploaded_file is None
            or uploaded_df is None
            or upload_error is not None
        ),
    )

    st.divider()

    st.caption("Backend API")
    st.code("FastAPI")

    st.caption("Supported formats: CSV, XLSX")
    st.caption("Maximum file size: 10 MB")


# ============================================================
# UPLOAD STATUS AND DATA PREVIEW
# ============================================================

if upload_error:
    st.error(f"Upload Error: {upload_error}")

if uploaded_df is not None and upload_error is None:

    st.divider()
    st.subheader("Dataset Preview")

    st.caption(
        f"Showing the first 5 rows of "
        f"{len(uploaded_df):,} uploaded records."
    )

    st.dataframe(
        uploaded_df.head(),
        use_container_width=True,
        hide_index=True,
    )

    st.caption(
        f"Selected feedback column: {text_column} | "
        f"Selected ID column: {id_column_choice}"
    )


# ============================================================
# API ANALYSIS
# ============================================================

if analyze_button and uploaded_file is not None:

    try:

        if uploaded_df is None:
            raise ValueError("No valid dataset is available.")

        with st.spinner("Preparing your dataset..."):

            api_df, preparation_stats = prepare_api_dataframe(
                uploaded_df,
                text_column,
                id_column_choice,
            )

            csv_bytes = api_df.to_csv(
                index=False
            ).encode("utf-8-sig")

        st.info(
            f"Prepared {preparation_stats['valid_feedback_rows']:,} "
            "valid feedback records for analysis."
        )

        if preparation_stats["empty_feedback_removed"] > 0:
            st.warning(
                f"Removed "
                f"{preparation_stats['empty_feedback_removed']:,} "
                "rows with missing or empty feedback text."
            )

        with st.spinner(
            "Analyzing customer feedback... Please wait."
        ):

            response = httpx.post(
                API_URL,
                files={
                    "file": (
                        "feedbackiq_standardized.csv",
                        csv_bytes,
                        "text/csv",
                    )
                },
                timeout=REQUEST_TIMEOUT,
            )

        if response.status_code == 200:

            result = response.json()

            if result.get("status") != "success":

                st.error(
                    "The API returned an unsuccessful result."
                )

            else:

                st.session_state["feedback_report"] = result["report"]

                st.session_state["uploaded_filename"] = (
                    uploaded_file.name
                )

                st.session_state["preparation_stats"] = (
                    preparation_stats
                )

                st.success(
                    "Feedback analysis completed successfully!"
                )

        else:

            try:
                error_detail = response.json().get(
                    "detail",
                    response.text,
                )
            except ValueError:
                error_detail = response.text

            st.error(
                f"API Error ({response.status_code}): {error_detail}"
            )

    except httpx.ConnectError:

        st.error(
            "Cannot connect to FastAPI. "
            "Please check whether the backend is available."
        )

    except httpx.TimeoutException:

        st.error(
            "The analysis took too long. "
            "Please try again with a smaller dataset."
        )

    except Exception as error:

        st.error(f"Analysis Error: {error}")


# ============================================================
# DASHBOARD
# ============================================================

if "feedback_report" in st.session_state:

    report = st.session_state["feedback_report"]

    summary = report.get("summary", {})
    processing = report.get("processing", {})
    data_quality = report.get("data_quality", {})

    feedback_analyses = report.get("feedback_analyses", [])

    sentiment = summary.get("sentiment_distribution", {})
    topics = summary.get("topic_distribution", {})

    st.divider()

    st.subheader("Executive Overview")

    st.caption(
        f"Dataset: {st.session_state.get('uploaded_filename', 'Unknown')}"
    )

    preparation_stats = st.session_state.get(
        "preparation_stats",
        {},
    )

    if preparation_stats:

        st.caption(
            f"Uploaded rows: {preparation_stats.get('uploaded_rows', 0):,} | "
            f"Analyzed rows: {preparation_stats.get('valid_feedback_rows', 0):,} | "
            f"Empty feedback removed: "
            f"{preparation_stats.get('empty_feedback_removed', 0):,}"
        )

    # --------------------------------------------------------
    # KPI CARDS
    # --------------------------------------------------------

    col1, col2, col3, col4 = st.columns(4)

    col1.metric(
        "Total Feedback",
        summary.get("total_feedback", 0),
    )

    col2.metric(
        "Positive Feedback",
        f"{get_percentage(sentiment, 'Positive')}%",
    )

    col3.metric(
        "Negative Feedback",
        f"{get_percentage(sentiment, 'Negative')}%",
    )

    col4.metric(
        "Human Review",
        summary.get("human_review_count", 0),
    )

    col5, col6, col7, col8 = st.columns(4)

    col5.metric(
        "Neutral Feedback",
        f"{get_percentage(sentiment, 'Neutral')}%",
    )

    col6.metric(
        "Average Confidence",
        f"{summary.get('average_model_confidence', 0):.1%}",
    )

    col7.metric(
        "Sarcastic Feedback",
        summary.get("sarcastic_feedback_count", 0),
    )

    col8.metric(
        "Most Discussed Topic",
        summary.get("most_discussed_topic") or "N/A",
    )

    # --------------------------------------------------------
    # SENTIMENT ANALYSIS
    # --------------------------------------------------------

    st.divider()
    st.subheader("Sentiment Analysis")

    chart_col1, chart_col2 = st.columns(2)

    sentiment_df = pd.DataFrame([
        {
            "Sentiment": name,
            "Count": get_count(sentiment, name),
            "Percentage": get_percentage(sentiment, name),
        }
        for name in ["Positive", "Neutral", "Negative"]
    ])

    with chart_col1:

        fig = px.pie(
            sentiment_df,
            names="Sentiment",
            values="Count",
            hole=0.55,
            title="Sentiment Distribution",
            color="Sentiment",
            color_discrete_map={
                "Positive": "#22C55E",
                "Neutral": "#EAB308",
                "Negative": "#EF4444",
            },
        )

        fig.update_layout(
            template="plotly_dark",
            legend_title="Sentiment",
            margin=dict(t=50, b=20, l=20, r=20),
        )

        st.plotly_chart(
            fig,
            use_container_width=True,
        )

    with chart_col2:

        fig = px.bar(
            sentiment_df,
            x="Sentiment",
            y="Count",
            color="Sentiment",
            text="Count",
            title="Feedback Count by Sentiment",
            color_discrete_map={
                "Positive": "#22C55E",
                "Neutral": "#EAB308",
                "Negative": "#EF4444",
            },
        )

        fig.update_layout(
            template="plotly_dark",
            showlegend=False,
            margin=dict(t=50, b=20, l=20, r=20),
        )

        st.plotly_chart(
            fig,
            use_container_width=True,
        )

    # --------------------------------------------------------
    # TOPIC ANALYSIS
    # --------------------------------------------------------

    st.divider()
    st.subheader("Topic Analysis")

    topic_df = pd.DataFrame([
        {
            "Topic": name,
            "Count": get_count(topics, name),
            "Percentage": get_percentage(topics, name),
        }
        for name in ["Price", "Service", "Quality", "Delivery"]
    ])

    fig = px.bar(
        topic_df,
        x="Topic",
        y="Count",
        text="Count",
        color="Topic",
        title="Customer Feedback by Topic",
    )

    fig.update_layout(
        template="plotly_dark",
        showlegend=False,
        margin=dict(t=50, b=20, l=20, r=20),
    )

    st.plotly_chart(
        fig,
        use_container_width=True,
    )

    st.dataframe(
        topic_df,
        use_container_width=True,
        hide_index=True,
    )

    # --------------------------------------------------------
    # FEEDBACK EXPLORER
    # --------------------------------------------------------

    st.divider()
    st.subheader("Feedback Explorer")

    feedback_df = build_dataframe(feedback_analyses)

    if not feedback_df.empty:

        filter_col1, filter_col2 = st.columns(2)

        with filter_col1:

            selected_sentiment = st.selectbox(
                "Filter by sentiment",
                ["All", "Positive", "Neutral", "Negative"],
            )

        with filter_col2:

            selected_review = st.selectbox(
                "Human review status",
                ["All", "Requires Review", "No Review Required"],
            )

        filtered_df = feedback_df.copy()

        if selected_sentiment != "All":

            filtered_df = filtered_df[
                filtered_df["Sentiment"] == selected_sentiment
            ]

        if selected_review == "Requires Review":

            filtered_df = filtered_df[
                filtered_df["Human Review"] == True
            ]

        elif selected_review == "No Review Required":

            filtered_df = filtered_df[
                filtered_df["Human Review"] == False
            ]

        st.caption(
            f"Showing {len(filtered_df)} feedback entries"
        )

        st.dataframe(
            filtered_df,
            use_container_width=True,
            hide_index=True,
        )

        csv_data = filtered_df.to_csv(
            index=False
        ).encode("utf-8-sig")

        st.download_button(
            "⬇️ Download Filtered Feedback (CSV)",
            data=csv_data,
            file_name="feedbackiq_analysis.csv",
            mime="text/csv",
            use_container_width=True,
        )

    # --------------------------------------------------------
    # DATA QUALITY & PROCESSING
    # --------------------------------------------------------

    st.divider()
    st.subheader("Data Quality & Processing")

    quality_col1, quality_col2 = st.columns(2)

    with quality_col1:

        st.markdown("**Data Cleaning Statistics**")

        quality_df = pd.DataFrame([
            {
                "Metric": key.replace("_", " ").title(),
                "Value": value,
            }
            for key, value in data_quality.items()
        ])

        st.dataframe(
            quality_df,
            use_container_width=True,
            hide_index=True,
        )

    with quality_col2:

        st.markdown("**Processing Information**")

        processing_df = pd.DataFrame([
            {
                "Metric": key.replace("_", " ").title(),
                "Value": value,
            }
            for key, value in processing.items()
        ])

        st.dataframe(
            processing_df,
            use_container_width=True,
            hide_index=True,
        )

    # --------------------------------------------------------
    # FULL REPORT EXPORT
    # --------------------------------------------------------

    st.divider()

    json_data = pd.Series(report).to_json(
        force_ascii=False,
        indent=2,
    )

    st.download_button(
        "⬇️ Download Complete Analysis Report (JSON)",
        data=json_data.encode("utf-8"),
        file_name="feedbackiq_full_report.json",
        mime="application/json",
        use_container_width=True,
    )

else:

    st.divider()

    st.info(
        "Upload a CSV or XLSX dataset from the sidebar "
        "and click Analyze Feedback to view your dashboard."
    )

    st.markdown(
        """
        ### How FeedbackIQ works

        1. Upload customer feedback data.
        2. Select the feedback text and ID columns.
        3. FastAPI processes and validates the dataset.
        4. AI analyzes sentiment, topics, and sarcasm.
        5. Dashboard displays analytics and individual feedback.
        6. Export your analysis for further business decisions.
        """
    )

st.divider()

st.caption(
    "FeedbackIQ | AI-Powered Customer Feedback Intelligence | "
    "Built with FastAPI, Streamlit and OpenAI"
)
