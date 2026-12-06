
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

st.set_page_config(
    page_title="FeedbackIQ | Customer Intelligence",
    page_icon="ðŸ“Š",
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


# ============================================================
# HEADER
# ============================================================

st.title("ðŸ“Š FeedbackIQ")
st.caption("AI-POWERED CUSTOMER FEEDBACK INTELLIGENCE PLATFORM")

st.markdown(
    "Analyze customer feedback, discover sentiment patterns, "
    "identify business issues, and support data-driven decisions."
)

# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:
    st.title("FeedbackIQ")
    st.caption("CUSTOMER INTELLIGENCE")

    st.divider()

    st.subheader("Upload Dataset")

    uploaded_file = st.file_uploader(
        "Choose CSV or Excel file",
        type=["csv", "xlsx"],
        help="Required columns: feedback_id and text",
    )

    analyze_button = st.button(
        "ðŸš€ Analyze Feedback",
        type="primary",
        use_container_width=True,
        disabled=uploaded_file is None,
    )

    st.divider()

    st.caption("Backend API")
    st.code("http://127.0.0.1:8000")

    st.caption("Supported formats: CSV, XLSX")
    st.caption("Maximum file size: 10 MB")


# ============================================================
# API ANALYSIS
# ============================================================

if analyze_button and uploaded_file is not None:

    file_bytes = uploaded_file.getvalue()

    if not file_bytes:
        st.error("The uploaded file is empty.")

    else:
        mime_type = (
            "text/csv"
            if uploaded_file.name.lower().endswith(".csv")
            else "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
        )

        try:
            with st.spinner(
                "Analyzing customer feedback... Please wait."
            ):
                response = httpx.post(
                    API_URL,
                    files={
                        "file": (
                            uploaded_file.name,
                            file_bytes,
                            mime_type,
                        )
                    },
                    timeout=REQUEST_TIMEOUT,
                )

            if response.status_code == 200:
                result = response.json()

                if result.get("status") != "success":
                    st.error("The API returned an unsuccessful result.")
                else:
                    st.session_state["feedback_report"] = result["report"]
                    st.session_state["uploaded_filename"] = uploaded_file.name
                    st.success("Feedback analysis completed successfully!")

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
                "Make sure the backend is running."
            )

        except httpx.TimeoutException:
            st.error(
                "The analysis took too long. "
                "Please try again with a smaller dataset."
            )

        except Exception as error:
            st.error(f"Unexpected error: {error}")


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

        st.plotly_chart(fig, use_container_width=True)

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

        st.plotly_chart(fig, use_container_width=True)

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

    st.plotly_chart(fig, use_container_width=True)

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

        st.caption(f"Showing {len(filtered_df)} feedback entries")

        st.dataframe(
            filtered_df,
            use_container_width=True,
            hide_index=True,
        )

        csv_data = filtered_df.to_csv(
            index=False
        ).encode("utf-8-sig")

        st.download_button(
            "â¬‡ï¸ Download Filtered Feedback (CSV)",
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
            {"Metric": key.replace("_", " ").title(), "Value": value}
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
            {"Metric": key.replace("_", " ").title(), "Value": value}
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
        "â¬‡ï¸ Download Complete Analysis Report (JSON)",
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
        2. FastAPI processes and validates the dataset.
        3. AI analyzes sentiment, topics, and sarcasm.
        4. Dashboard displays analytics and individual feedback.
        5. Export your analysis for further business decisions.
        """
    )

st.divider()

st.caption(
    "FeedbackIQ | AI-Powered Customer Feedback Intelligence | "
    "Built with FastAPI, Streamlit and OpenAI"
)

