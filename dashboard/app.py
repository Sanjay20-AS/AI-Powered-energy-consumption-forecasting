"""Main Streamlit application for AI-Powered Energy Consumption Forecasting."""

from __future__ import annotations

import streamlit as st

from dashboard.components import (
    render_about_page,
    render_future_forecasting_page,
    render_historical_analysis_page,
    render_model_performance_page,
    render_overview_page,
)
from dashboard.data_loader import (
    get_cached_historical_data,
    get_cached_model_resources,
    get_cached_training_summary,
)


def main() -> None:
    """Run the Streamlit dashboard application."""
    st.set_page_config(
        page_title="AI-Powered Energy Consumption Forecasting",
        page_icon="⚡",
        layout="wide",
    )

    st.title("⚡ AI-Powered Energy Consumption Forecasting System")
    st.caption("Building: `Hog_office_Betsy` | Next-Hour Electricity Forecasting & Recursive Simulation")

    pages = [
        "Overview",
        "Historical Analysis",
        "Model Performance",
        "Future Forecasting",
        "About the Project",
    ]
    selection = st.sidebar.radio("Navigation", pages)

    try:
        history_df = get_cached_historical_data()
        summary = get_cached_training_summary()
        model, metadata = get_cached_model_resources()
    except (FileNotFoundError, ValueError) as exc:
        st.error(f"Failed to load required project artifacts: {exc}")
        st.stop()

    if selection == "Overview":
        render_overview_page(history_df)
    elif selection == "Historical Analysis":
        render_historical_analysis_page(history_df)
    elif selection == "Model Performance":
        render_model_performance_page(summary)
    elif selection == "Future Forecasting":
        render_future_forecasting_page(history_df, model, metadata)
    elif selection == "About the Project":
        render_about_page()


if __name__ == "__main__":
    main()
