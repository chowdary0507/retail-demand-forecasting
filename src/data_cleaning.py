
import pandas as pd

# Load the required columns from the raw dataset
df = pd.read_csv(
    "data/raw/train.csv",
    usecols=[
        "date",
        "store_nbr",
        "family",
        "sales",
        "onpromotion"
    ]
)

# Convert date column to datetime
df["date"] = pd.to_datetime(df["date"])

# Sort data by store, product family and date
df = df.sort_values(
    ["store_nbr", "family", "date"]
).reset_index(drop=True)

# Check missing values
print("\n========== MISSING VALUES ==========")
print(df.isnull().sum())

# Check duplicate records
duplicates = df.duplicated(
    subset=["date", "store_nbr", "family"]
).sum()

print("\nDuplicate records:", duplicates)

# Display cleaned dataset information
print("\n========== CLEANED DATASET ==========")
print("Total records:", len(df))
print("Unique stores:", df["store_nbr"].nunique())
print("Product families:", df["family"].nunique())
print("Date range:", df["date"].min(), "to", df["date"].max())

# Save prepared dataset
df.to_csv(
    "data/processed/cleaned_sales.csv",
    index=False
)

print("\nCleaned dataset saved successfully!")
