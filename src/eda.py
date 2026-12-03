import pandas as pd
import matplotlib.pyplot as plt

# Load only the columns needed for this analysis
df = pd.read_csv(
    "data/raw/train.csv",
    usecols=["date", "sales"],
    parse_dates=["date"]
)

# Calculate total sales for each date
daily_sales = df.groupby("date")["sales"].sum()

# Display basic statistics
print("\n========== DAILY SALES SUMMARY ==========")
print(daily_sales.describe())

# Plot daily sales trend
plt.figure(figsize=(14, 6))

plt.plot(daily_sales.index, daily_sales.values)

plt.title("Daily Retail Sales Trend")
plt.xlabel("Date")
plt.ylabel("Total Sales")
plt.grid(True)

plt.tight_layout()

# Save the chart
plt.savefig("reports/daily_sales_trend.png")

plt.show()

print("\nDaily sales analysis completed!")

# Find the 10 highest sales days
highest_sales = daily_sales.sort_values(
    ascending=False
).head(10)

# Find the 10 lowest sales days
lowest_sales = daily_sales.sort_values(
    ascending=True
).head(10)

print("\n========== TOP 10 HIGHEST SALES DAYS ==========")
print(highest_sales)

print("\n========== TOP 10 LOWEST SALES DAYS ==========")
print(lowest_sales)


# Load holiday dataset
holidays = pd.read_csv(
    "data/raw/holidays_events.csv",
    parse_dates=["date"]
)

# Filter January 1 records
new_year_holidays = holidays[
    (holidays["date"].dt.month == 1) &
    (holidays["date"].dt.day == 1)
]

print("\n========== NEW YEAR HOLIDAY RECORDS ==========")

print(
    new_year_holidays[
        ["date", "type", "locale", "locale_name", "description", "transferred"]
    ].to_string(index=False)
)

# Create a separate dataframe for weekday analysis
weekday_df = daily_sales.reset_index()

# Extract weekday name
weekday_df["day_name"] = weekday_df["date"].dt.day_name()

# Calculate average sales for each weekday
weekday_sales = weekday_df.groupby(
    "day_name"
)["sales"].mean()

# Arrange weekdays in calendar order
weekday_order = [
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
    "Sunday"
]

weekday_sales = weekday_sales.reindex(weekday_order)

print("\n========== AVERAGE SALES BY WEEKDAY ==========")
print(weekday_sales)

# Visualize weekday sales
plt.figure(figsize=(10, 5))

weekday_sales.plot(kind="bar")

plt.title("Average Retail Sales by Day of Week")
plt.xlabel("Day of Week")
plt.ylabel("Average Daily Sales")
plt.xticks(rotation=45)

plt.tight_layout()

plt.savefig("reports/weekday_sales.png")

plt.show()

# Create monthly sales analysis
monthly_df = daily_sales.reset_index()

# Extract month number
monthly_df["month"] = monthly_df["date"].dt.month

# Calculate average sales for each month
monthly_sales = monthly_df.groupby("month")["sales"].mean()

# Month names
month_names = [
    "January", "February", "March", "April",
    "May", "June", "July", "August",
    "September", "October", "November", "December"
]

monthly_sales.index = month_names

print("\n========== AVERAGE SALES BY MONTH ==========")
print(monthly_sales)

# Plot monthly sales
plt.figure(figsize=(12, 5))

monthly_sales.plot(kind="bar")

plt.title("Average Retail Sales by Month")
plt.xlabel("Month")
plt.ylabel("Average Daily Sales")
plt.xticks(rotation=45)

plt.tight_layout()

plt.savefig("reports/monthly_sales.png")

plt.show()

# Filter all holiday records
print("\n========== ALL HOLIDAY RECORDS ==========")

print(
    holidays[
        ["date", "type", "locale", "locale_name",
         "description", "transferred"]
    ].to_string(index=False)
)

# Count holidays by month
holidays["month"] = holidays["date"].dt.month

monthly_holidays = holidays.groupby("month").size()

print("\n========== HOLIDAY COUNT BY MONTH ==========")
print(monthly_holidays)

# Load promotion and sales data
df = pd.read_csv(
    "data/raw/train.csv",
    usecols=["sales", "onpromotion"]
)

# Create promotion groups
df["promotion_status"] = df["onpromotion"].apply(
    lambda x: "Promoted" if x > 0 else "Not Promoted"
)

# Calculate mean, median and observation count
promotion_summary = df.groupby(
    "promotion_status"
)["sales"].agg(["mean", "median", "count"])

print("\n========== PROMOTION SUMMARY ==========")
print(promotion_summary)