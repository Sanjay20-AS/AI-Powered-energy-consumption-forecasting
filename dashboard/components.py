"""Modular UI page components for the Streamlit energy forecasting dashboard."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from dashboard.data_loader import (
    DEFAULT_FIGURES_DIR,
    aggregate_hourly_profile,
    aggregate_monthly_profile,
    aggregate_weekday_profile,
    compute_overview_kpis,
    filter_by_date_range,
)
from src.simulation.forecast_simulator import (
    compute_horizon_summary,
    run_recursive_simulation,
)


def render_overview_page(df: pd.DataFrame) -> None:
    """Render the Overview page with KPIs, trend chart, and workflow summary."""
    st.header("Overview")
    kpis = compute_overview_kpis(df)

    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Building ID", kpis["building_id"])
    c2.metric("Observations", f"{kpis['observation_count']:,}")
    c3.metric("Date Range", f"{kpis['start_date']} to {kpis['end_date']}")
    c4.metric("Avg Hourly Load", f"{kpis['mean_kwh']:,.2f} kWh")
    c5.metric("Total Consumption", f"{kpis['total_kwh']:,.0f} kWh")

    st.subheader("Historical Hourly Electricity Consumption")
    st.line_chart(df.set_index("timestamp")["electricity_kwh"], height=320)

    col_left, col_right = st.columns(2)
    with col_left:
        st.subheader("Forecasting Objective")
        st.write(
            "Predict next-hour (`t + 1h`) electricity consumption for "
            "**Hog_office_Betsy** using historical consumption lags, rolling "
            "statistics, and cyclical calendar features without temporal leakage."
        )
    with col_right:
        st.subheader("Project Workflow Summary")
        st.markdown(
            "- **Phases 1–3:** Project setup, BDG2 inspection, building selection & preprocessing\n"
            "- **Phase 4:** Exploratory Data Analysis (temporal & seasonal patterns)\n"
            "- **Phase 5:** Leakage-free 19-feature engineering pipeline\n"
            "- **Phases 6–7:** Chronological training, selection (`Linear Regression`), & validation error analysis\n"
            "- **Phase 8:** Recursive 24h / 48h / 168h future simulation"
        )


def render_historical_analysis_page(df: pd.DataFrame) -> None:
    """Render interactive historical consumption analysis with date-range filtering."""
    st.header("Historical Analysis")
    min_date = df["timestamp"].min().date()
    max_date = df["timestamp"].max().date()

    date_range = st.date_input(
        "Filter by Date Range",
        value=(min_date, max_date),
        min_value=min_date,
        max_value=max_date,
    )
    if isinstance(date_range, tuple) and len(date_range) == 2:
        filtered = filter_by_date_range(df, date_range[0], date_range[1])
    else:
        filtered = df.copy()

    if filtered.empty:
        st.warning("No observations found in the selected date range.")
        return

    st.subheader("Hourly Consumption Time Series (kWh)")
    st.line_chart(filtered.set_index("timestamp")["electricity_kwh"], height=280)

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Average Consumption by Hour of Day (kWh)")
        hourly = aggregate_hourly_profile(filtered).set_index("hour")
        st.line_chart(hourly["mean_kwh"], height=260)

    with c2:
        st.subheader("Average Consumption by Day of Week (kWh)")
        dow = aggregate_weekday_profile(filtered).set_index("day_name")
        st.bar_chart(dow["mean_kwh"], height=260)

    c3, c4 = st.columns(2)
    with c3:
        st.subheader("Monthly Average Consumption Trend (kWh)")
        monthly = aggregate_monthly_profile(filtered).set_index("year_month")
        st.line_chart(monthly["mean_kwh"], height=260)

    with c4:
        st.subheader("Weekday vs. Weekend Average (kWh)")
        day_type_df = (
            filtered.assign(
                day_type=filtered["timestamp"].dt.day_of_week.map(
                    lambda d: "Weekend" if d >= 5 else "Weekday"
                )
            )
            .groupby("day_type", as_index=False)["electricity_kwh"]
            .mean()
            .set_index("day_type")
        )
        st.bar_chart(day_type_df["electricity_kwh"], height=260)

    st.subheader("Consumption Distribution (kWh)")
    fig, ax = plt.subplots(figsize=(8, 3.2))
    ax.hist(filtered["electricity_kwh"], bins=40, color="steelblue", edgecolor="white")
    ax.set_xlabel("Electricity Consumption (kWh)")
    ax.set_ylabel("Frequency (Hours)")
    ax.set_title("Distribution of Hourly Electricity Consumption")
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


def render_model_performance_page(summary: dict[str, Any], figures_dir: Path = DEFAULT_FIGURES_DIR) -> None:
    """Render Phase 6 & Phase 7 model performance and evaluation figures."""
    st.header("Model Performance")
    selected = summary.get("selected_model", "linear_regression")
    val_metrics = summary.get("validation_metrics", {})
    test_metrics = summary.get("selected_model_test_metrics", {})
    baselines = summary.get("baselines", {})

    st.subheader(f"Selected Model: `{selected}`")
    st.caption(
        "MAE = Mean Absolute Error (kWh), RMSE = Root Mean Squared Error (kWh), "
        "R² = Coefficient of Determination (proportion of variance explained)."
    )

    col_v, col_t = st.columns(2)
    with col_v:
        st.markdown("**Validation Set Metrics (Used for Model Selection)**")
        vm = val_metrics.get(selected, {})
        st.metric("Validation MAE", f"{vm.get('mae', 0):.4f} kWh")
        st.metric("Validation RMSE", f"{vm.get('rmse', 0):.4f} kWh")
        st.metric("Validation R²", f"{vm.get('r2', 0):.4f}")

    with col_t:
        st.markdown("**Test Set Metrics (Evaluated Once, Untouched)**")
        st.metric("Test MAE", f"{test_metrics.get('mae', 0):.4f} kWh")
        st.metric("Test RMSE", f"{test_metrics.get('rmse', 0):.4f} kWh")
        st.metric("Test R²", f"{test_metrics.get('r2', 0):.4f}")

    st.subheader("Baseline Comparison")
    rows = []
    for name, m in val_metrics.items():
        rows.append({"Model": name, "Split": "Validation", **m})
    for b_name, b_splits in baselines.items():
        for split_name, m in b_splits.items():
            rows.append({"Model": f"Baseline: {b_name}", "Split": split_name.title(), **m})
    rows.append({"Model": selected, "Split": "Test", **test_metrics})
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)

    st.subheader("Validation Error Analysis Figures (Phase 7)")
    eval_figs = [
        ("eval_actual_vs_predicted.png", "Actual vs. Predicted Consumption"),
        ("eval_residual_distribution.png", "Residual Distribution"),
        ("eval_residuals_over_time.png", "Residuals Over Time"),
        ("eval_abs_error_by_hour.png", "MAE by Hour of Day"),
        ("eval_mae_by_day_of_week.png", "MAE by Day of Week"),
        ("eval_mae_by_month.png", "MAE by Month"),
    ]
    for i in range(0, len(eval_figs), 2):
        c1, c2 = st.columns(2)
        for col, (fname, caption) in zip((c1, c2), eval_figs[i : i + 2]):
            fpath = figures_dir / fname
            if fpath.exists():
                col.image(str(fpath), caption=caption, use_container_width=True)
            else:
                col.info(f"Figure not found: {fname}")


def render_future_forecasting_page(
    history_df: pd.DataFrame,
    model: Any,
    metadata: dict[str, Any],
    figures_dir: Path = DEFAULT_FIGURES_DIR,
) -> None:
    """Render interactive Phase 8 recursive future forecasting."""
    st.header("Future Forecasting (Recursive Simulation)")
    st.warning(
        "**Simulation Notice:** These forecasts are model-generated projections, **not** actual future measurements. "
        "Because predictions are generated recursively 1 hour at a time, errors can accumulate over longer horizons, "
        "and the 168-hour simulation reaches the non-negative clipping floor (`0.00 kWh`)."
    )

    horizon_map = {"24 Hours": 24, "48 Hours": 48, "168 Hours (7 Days)": 168}
    choice = st.selectbox("Select Forecast Horizon", list(horizon_map.keys()), index=0)
    horizon_hours = horizon_map[choice]

    if st.button("Run Simulation", type="primary"):
        with st.spinner(f"Running {horizon_hours}-hour recursive simulation..."):
            sim_df = run_recursive_simulation(
                history_df,
                model,
                metadata["feature_columns"],
                horizon_hours=horizon_hours,
            )
        st.session_state["sim_df"] = sim_df
        st.session_state["sim_horizon"] = horizon_hours

    if "sim_df" in st.session_state:
        sim_df = st.session_state["sim_df"]
        active_h = st.session_state["sim_horizon"]
        summary = compute_horizon_summary(sim_df, horizons=(active_h,))[0]

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Total Predicted", f"{summary['total_kwh']:,.2f} kWh")
        c2.metric("Mean Hourly", f"{summary['mean_kwh']:,.2f} kWh")
        c3.metric("Min Hourly", f"{summary['min_kwh']:,.2f} kWh")
        c4.metric("Max Hourly", f"{summary['max_kwh']:,.2f} kWh")

        st.caption(
            f"Forecast window: **{summary['start_timestamp']}** to **{summary['end_timestamp']}** "
            f"({summary['horizon_hours']} hours). Clipped to 0.0 kWh: "
            f"{int(sim_df['was_clipped_non_negative'].sum())} hours."
        )

        # Historical vs. Simulated chart
        hist_tail = history_df.tail(72)[["timestamp", "electricity_kwh"]].rename(
            columns={"electricity_kwh": "Actual Historical (kWh)"}
        )
        sim_plot = sim_df[["forecast_timestamp", "predicted_electricity_kwh"]].rename(
            columns={"forecast_timestamp": "timestamp", "predicted_electricity_kwh": "Simulated Forecast (kWh)"}
        )
        combined = pd.merge(hist_tail, sim_plot, on="timestamp", how="outer").set_index("timestamp")
        st.subheader("Actual Historical (Last 72h) vs. Simulated Forecast")
        st.line_chart(combined, height=320)

        with st.expander("View Simulated Hourly Forecast Table"):
            st.dataframe(sim_df, use_container_width=True, hide_index=True)

    comp_fig = figures_dir / "simulation_forecast_comparison.png"
    if comp_fig.exists():
        st.subheader("Saved Phase 8 Horizon Comparison (24h vs. 48h vs. 168h)")
        st.image(str(comp_fig), use_container_width=True)


def render_about_page() -> None:
    """Render project overview, dataset provenance, limitations, and repository link."""
    st.header("About the Project")
    st.markdown(
        """
- **Project Objective:** Build an end-to-end, leakage-free machine learning pipeline to forecast next-hour electricity consumption for a single commercial office building.
- **Dataset Source:** Building Data Genome Project 2 (BDG2)
- **Selected Building:** `Hog_office_Betsy` (Site: `Hog`, Primary Usage: `Office`, Area: `23,175.3 sqm`)
- **Technology Stack:** Python 3.11, pandas, numpy, scikit-learn, xgboost, matplotlib, seaborn, streamlit
- **Methodology:** Chronological 70/15/15 split, 19 leakage-free lag/rolling/calendar features, `LinearRegression` with `StandardScaler`, and recursive 1-hour-ahead simulation.
- **Limitations:** Single-building scope, no weather features (excluded due to site weather timestamp duplicates/gaps), and recursive error accumulation over multi-day horizons.
- **Repository:** https://github.com/Sanjay20-AS/AI-Powered-energy-consumption-forecasting
"""
    )
