
import streamlit as st
import pandas as pd

# Page configuration
st.set_page_config(
    page_title="Retail Demand Intelligence",
    page_icon="📊",
    layout="wide"
)

# Dashboard title
st.title("Retail Demand Forecasting & Inventory Optimization")
st.caption(
    "Data-driven demand forecasting and inventory replenishment insights"
)

# Load project results
forecast_df = pd.read_csv(
    "reports/16_day_forecast_results.csv"
)

inventory_df = pd.read_csv(
    "reports/inventory_recommendations.csv"
)

# Display basic information
st.subheader("Project Overview")

col1, col2, col3 = st.columns(3)

col1.metric("Stores", inventory_df["store_nbr"].nunique())
col2.metric("Product Families", inventory_df["family"].nunique())
col3.metric("Forecast Records", len(forecast_df))

st.success("Forecast and inventory data loaded successfully!")


# Forecasting Performance
st.subheader("Forecasting Performance")

actual = forecast_df["actual_sales"]
predicted = forecast_df["predicted_sales"]

mae = (actual - predicted).abs().mean()
rmse = ((actual - predicted) ** 2).mean() ** 0.5
wape = (
    (actual - predicted).abs().sum() /
    actual.abs().sum()
) * 100

col1, col2, col3 = st.columns(3)

col1.metric("MAE", f"{mae:.2f}")
col2.metric("RMSE", f"{rmse:.2f}")
col3.metric("WAPE", f"{wape:.2f}%")


# Daily Demand Forecast Visualization
st.subheader("Actual vs Predicted Sales")

daily_sales = (
    forecast_df.groupby("date")[
        ["actual_sales", "predicted_sales"]
    ]
    .sum()
    .reset_index()
)

daily_sales["date"] = pd.to_datetime(daily_sales["date"])

daily_sales = daily_sales.set_index("date")

st.line_chart(
    daily_sales[["actual_sales", "predicted_sales"]]
)


# Inventory Optimization Overview
st.subheader("Inventory Optimization Overview")

total_products = len(inventory_df)

reorder_count = (
    inventory_df["stock_status"] == "Reorder Required"
).sum()

sufficient_count = (
    inventory_df["stock_status"] == "Stock Sufficient"
).sum()

total_replenishment = inventory_df["suggested_order"].sum()

col1, col2, col3, col4 = st.columns(4)

col1.metric("Product Combinations", total_products)
col2.metric("Reorder Required", reorder_count)
col3.metric("Stock Sufficient", sufficient_count)
col4.metric(
    "Suggested Replenishment",
    f"{total_replenishment:,.0f} units"
)


# Interactive Inventory Explorer
st.subheader("Inventory Recommendation Explorer")

col1, col2 = st.columns(2)

with col1:
    selected_store = st.selectbox(
        "Select Store",
        sorted(inventory_df["store_nbr"].unique())
    )

with col2:
    selected_family = st.selectbox(
        "Select Product Family",
        ["All"] + sorted(inventory_df["family"].unique())
    )

filtered_df = inventory_df[
    inventory_df["store_nbr"] == selected_store
]

if selected_family != "All":
    filtered_df = filtered_df[
        filtered_df["family"] == selected_family
    ]

st.dataframe(
    filtered_df[
        ["family", "lead_time_demand", "safety_stock",
         "reorder_point", "current_stock",
         "stock_status", "suggested_order"]
    ],
    use_container_width=True,
    hide_index=True
)


# Replenishment Analysis
st.subheader("Top 10 Products Requiring Replenishment")

reorder_df = inventory_df[
    inventory_df["stock_status"] == "Reorder Required"
].nlargest(10, "suggested_order")

chart_df = reorder_df.copy()

chart_df["product"] = (
    chart_df["family"] +
    " - Store " +
    chart_df["store_nbr"].astype(str)
)

chart_df = chart_df.set_index("product")

st.bar_chart(
    chart_df["suggested_order"]
)


# Download Inventory Recommendations
st.subheader("Export Inventory Recommendations")

csv_data = inventory_df.to_csv(index=False).encode("utf-8")

st.download_button(
    label="Download Inventory Recommendations (CSV)",
    data=csv_data,
    file_name="inventory_recommendations.csv",
    mime="text/csv"
)


# Inventory Status Distribution
st.subheader("Inventory Stock Status Distribution")

status_counts = (
    inventory_df["stock_status"]
    .value_counts()
    .rename_axis("Stock Status")
    .reset_index(name="Products")
)

st.bar_chart(
    status_counts.set_index("Stock Status")
)

