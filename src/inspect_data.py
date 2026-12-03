
import pandas as pd
from pathlib import Path

# Dataset location
data_path = Path("data/raw")

# Load the main sales dataset
train = pd.read_csv(data_path / "train.csv")

# Convert date column into datetime format
train["date"] = pd.to_datetime(train["date"])

print("\n========== DATASET SIZE ==========")
print("Rows and columns:", train.shape)

print("\n========== MISSING VALUES ==========")
print(train.isnull().sum())

print("\n========== DUPLICATE RECORDS ==========")
print("Exact duplicate rows:", train.duplicated().sum())

print(
    "Duplicate store-date-product records:",
    train.duplicated(
        subset=["date", "store_nbr", "family"]
    ).sum()
)

print("\n========== DATE INFORMATION ==========")
print("Starting date:", train["date"].min())
print("Ending date:", train["date"].max())

print("\n========== UNIQUE VALUES ==========")
print("Number of stores:", train["store_nbr"].nunique())
print("Number of product families:", train["family"].nunique())

print("\n========== SALES ANALYSIS ==========")
print(train["sales"].describe())

print("\nZero sales records:", (train["sales"] == 0).sum())
print("Negative sales records:", (train["sales"] < 0).sum())

print("\n========== PROMOTION ANALYSIS ==========")
print("Total promotion records:", train["onpromotion"].sum())

# Inspect oil dataset
oil = pd.read_csv(data_path / "oil.csv")

print("\n========== OIL DATASET ==========")
print("Oil dataset shape:", oil.shape)
print("Missing oil prices:", oil["dcoilwtico"].isnull().sum())

# Inspect test dataset
test = pd.read_csv(data_path / "test.csv")

print("\n========== TEST DATASET ==========")
print("Test dataset shape:", test.shape)
print("Forecast starting date:", test["date"].min())
print("Forecast ending date:", test["date"].max())

print("\nDataset inspection completed successfully!")
