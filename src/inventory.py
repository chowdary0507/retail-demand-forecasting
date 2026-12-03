import pandas as pd

# Load forecast results
df = pd.read_csv("reports/16_day_forecast_results.csv")

print("\n========== FORECAST DATA ==========")

print("Total records:", len(df))
print("Stores:", df["store_nbr"].nunique())
print("Product families:", df["family"].nunique())

print("\nSample records:")
print(df.head())


# Calculate expected demand over 7 days

df["date"] = pd.to_datetime(df["date"])

demand_df = (
    df.sort_values("date")
    .groupby(["store_nbr", "family"])
    .head(7)
    .groupby(["store_nbr", "family"])["predicted_sales"]
    .sum()
    .reset_index(name="lead_time_demand")
)

print("\n========== 7-DAY LEAD-TIME DEMAND ==========")
print(demand_df.head(10))

print("\nTotal store-product combinations:", len(demand_df))
print("Average 7-day demand:", round(demand_df["lead_time_demand"].mean(), 2))


import numpy as np

# Calculate daily demand variability
daily_stats = (
    df.groupby(["store_nbr", "family"])["predicted_sales"]
    .agg(["mean", "std"])
    .reset_index()
)

# Merge demand variability with lead-time demand
inventory_df = demand_df.merge(
    daily_stats,
    on=["store_nbr", "family"]
)

# Inventory assumptions
lead_time = 7
service_factor = 1.65

# Calculate safety stock
inventory_df["safety_stock"] = (
    service_factor *
    inventory_df["std"].fillna(0) *
    np.sqrt(lead_time)
)

# Calculate reorder point
inventory_df["reorder_point"] = (
    inventory_df["lead_time_demand"] +
    inventory_df["safety_stock"]
)

inventory_df["reorder_point"] = np.ceil(
    inventory_df["reorder_point"]
)

print("\n========== INVENTORY RECOMMENDATIONS ==========")
print(
    inventory_df[
        ["store_nbr", "family", "lead_time_demand",
         "safety_stock", "reorder_point"]
    ].head(10)
)

# Simulate different stock levels for demonstration
np.random.seed(42)

inventory_df["current_stock"] = (
    inventory_df["lead_time_demand"] *
    np.random.uniform(0.5, 1.8, len(inventory_df))
).round()

# Identify products that need replenishment
inventory_df["stock_status"] = np.where(
    inventory_df["current_stock"] <= inventory_df["reorder_point"],
    "Reorder Required",
    "Stock Sufficient"
)

# Calculate suggested replenishment quantity
inventory_df["suggested_order"] = np.where(
    inventory_df["stock_status"] == "Reorder Required",
    inventory_df["reorder_point"] - inventory_df["current_stock"],
    0
)

print("\n========== FINAL INVENTORY RECOMMENDATIONS ==========")

print(
    inventory_df[
        ["store_nbr", "family", "current_stock",
         "reorder_point", "stock_status", "suggested_order"]
    ].head(10)
)

print("\n========== SUMMARY ==========")
print("Products requiring reorder:",
      (inventory_df["stock_status"] == "Reorder Required").sum())

print("Total suggested replenishment:",
      round(inventory_df["suggested_order"].sum(), 2))


# Save final inventory recommendations
inventory_df.to_csv(
    "reports/inventory_recommendations.csv",
    index=False
)

print("\nInventory recommendations saved successfully!")
