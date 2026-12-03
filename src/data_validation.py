
import pandas as pd
from pathlib import Path

# Load sales dataset
data_path = Path("data/raw")
df = pd.read_csv(data_path / "train.csv")

df["date"] = pd.to_datetime(df["date"])

# Count unique values
total_dates = df["date"].nunique()
total_stores = df["store_nbr"].nunique()
total_families = df["family"].nunique()

# Expected records per date
expected_records = total_stores * total_families

# Actual records per date
daily_records = df.groupby("date").size()

# Find incomplete dates
incomplete_dates = daily_records[
    daily_records != expected_records
]

# Find missing calendar dates
all_dates = pd.date_range(
    start=df["date"].min(),
    end=df["date"].max(),
    freq="D"
)

missing_dates = all_dates.difference(
    df["date"].unique()
)

print("\n========== DAILY COVERAGE ==========")
print("Unique dates:", total_dates)
print("Unique stores:", total_stores)
print("Product families:", total_families)

print("\nExpected records per date:", expected_records)

print("Minimum records per date:", daily_records.min())
print("Maximum records per date:", daily_records.max())

print("\nIncomplete dates:", len(incomplete_dates))
print(incomplete_dates)

print("\nMissing calendar dates:", len(missing_dates))
print(missing_dates)

print("\n========== VALIDATION COMPLETED ==========")
