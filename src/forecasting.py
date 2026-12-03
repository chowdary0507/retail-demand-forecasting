
import pandas as pd

# Load the original training dataset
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

# Convert date column into datetime format
df["date"] = pd.to_datetime(df["date"])

# Sort records chronologically
df = df.sort_values(
    ["store_nbr", "family", "date"]
)

# Display the first 10 records
print("\n========== FORECASTING DATASET ==========")
print(df.head(10))

# Display dataset information
print("\n========== DATASET INFORMATION ==========")
print(df.info())

# Check forecasting grain
print("\n========== UNIQUE VALUES ==========")
print("Stores:", df["store_nbr"].nunique())
print("Product families:", df["family"].nunique())
print("Dates:", df["date"].nunique())

# Check duplicate forecasting records
duplicates = df.duplicated(
    subset=["date", "store_nbr", "family"]
).sum()

print("\nDuplicate forecasting records:", duplicates)

print("\nForecasting dataset preparation completed!")


# Create time-based features

# Extract weekday (Monday = 0, Sunday = 6)
df["day_of_week"] = df["date"].dt.day_of_week

# Extract month
df["month"] = df["date"].dt.month

# Extract day of the month
df["day"] = df["date"].dt.day

# Identify weekends
df["is_weekend"] = (
    df["day_of_week"] >= 5
).astype(int)

# Display the new features
print("\n========== TIME-BASED FEATURES ==========")

print(
    df[
        ["date", "day_of_week", "month", "day", "is_weekend"]
    ].head(10)
)

print("\nFeature creation completed!")

# Create historical sales features

# Previous available observation's sales
df["lag_1"] = (
    df.groupby(["store_nbr", "family"])["sales"]
    .shift(1)
)

# Sales from seven previous observations
df["lag_7"] = (
    df.groupby(["store_nbr", "family"])["sales"]
    .shift(7)
)

# Display lag features
print("\n========== LAG FEATURES ==========")

print(
    df[
        ["date", "store_nbr", "family", "sales", "lag_1", "lag_7"]
    ].head(12)
)

print("\nLag feature creation completed!")

# Create 7-observation rolling average

df["rolling_mean_7"] = (
    df.groupby(["store_nbr", "family"])["sales"]
    .transform(
        lambda x: x.shift(1).rolling(window=7).mean()
    )
)

# Display rolling average
print("\n========== ROLLING AVERAGE FEATURE ==========")

print(
    df[
        [
            "date",
            "sales",
            "lag_1",
            "lag_7",
            "rolling_mean_7"
        ]
    ].head(15)
)

print("\nRolling average feature creation completed!")

# Check missing values in engineered features

print("\n========== FEATURE MISSING VALUES ==========")

print(
    df[
        ["lag_1", "lag_7", "rolling_mean_7"]
    ].isnull().sum()
)

print("\nTotal rows:", len(df))

print(
    "Rows with complete features:",
    df.dropna(
        subset=["lag_1", "lag_7", "rolling_mean_7"]
    ).shape[0]
)

# Remove rows with missing historical features

model_df = df.dropna(
    subset=["lag_1", "lag_7", "rolling_mean_7"]
).copy()

print("\n========== FINAL MODELING DATASET ==========")

print("Original rows:", len(df))
print("Modeling rows:", len(model_df))
print("Removed rows:", len(df) - len(model_df))

print("\nRemaining missing values:")
print(model_df.isnull().sum())

print("\nModeling dataset preparation completed!")

# Chronological train-validation split

split_date = "2017-07-31"

train_df = model_df[
    model_df["date"] < split_date
].copy()

val_df = model_df[
    model_df["date"] >= split_date
].copy()

print("\n========== TRAINING DATA ==========")

print("Rows:", len(train_df))
print("Start date:", train_df["date"].min())
print("End date:", train_df["date"].max())

print("\n========== VALIDATION DATA ==========")

print("Rows:", len(val_df))
print("Start date:", val_df["date"].min())
print("End date:", val_df["date"].max())

print("\nChronological split completed!")

# Baseline forecasting: Previous week sales

val_df["baseline_prediction"] = val_df["lag_7"]

print("\n========== BASELINE PREDICTIONS ==========")

print(
    val_df[
        [
            "date",
            "store_nbr",
            "family",
            "sales",
            "baseline_prediction"
        ]
    ].head(10)
)

print("\nBaseline prediction completed!")

from evaluation import evaluate_forecast

evaluate_forecast(
    val_df["sales"],
    val_df["baseline_prediction"]
)

# Prepare features for machine learning

from sklearn.preprocessing import OrdinalEncoder

# Convert product family names into numeric values
encoder = OrdinalEncoder(
    handle_unknown="use_encoded_value",
    unknown_value=-1
)

train_df["family_encoded"] = encoder.fit_transform(
    train_df[["family"]]
)

val_df["family_encoded"] = encoder.transform(
    val_df[["family"]]
)

# Select input features
features = [
    "store_nbr",
    "family_encoded",
    "onpromotion",
    "day_of_week",
    "month",
    "day",
    "is_weekend",
    "lag_1",
    "lag_7",
    "rolling_mean_7"
]

X_train = train_df[features]
y_train = train_df["sales"]

X_val = val_df[features]
y_val = val_df["sales"]

print("\n========== MACHINE LEARNING DATA ==========")

print("Training features:", X_train.shape)
print("Validation features:", X_val.shape)

print("\nSelected features:")
print(features)

print("\nMachine learning data preparation completed!")


# Train Random Forest model

from sklearn.ensemble import RandomForestRegressor
from evaluation import evaluate_forecast

model = RandomForestRegressor(
    n_estimators=100,
    max_depth=15,
    min_samples_leaf=5,
    n_jobs=-1,
    random_state=42
)

print("\n========== MODEL TRAINING ==========")

model.fit(X_train, y_train)

print("Random Forest training completed!")

# Generate validation predictions
val_predictions = model.predict(X_val)

# Evaluate the model
evaluate_forecast(y_val, val_predictions)

# Analyze feature importance

importance_df = pd.DataFrame({
    "feature": features,
    "importance": model.feature_importances_
})

importance_df = importance_df.sort_values(
    by="importance",
    ascending=False
)

print("\n========== FEATURE IMPORTANCE ==========")

print(importance_df.to_string(index=False))

print("\nFeature importance analysis completed!")


# 16-day chronological validation split

forecast_train_df = model_df[
    model_df["date"] < "2017-07-31"
].copy()

forecast_val_df = model_df[
    (model_df["date"] >= "2017-07-31") &
    (model_df["date"] <= "2017-08-15")
].copy()

print("\n========== 16-DAY VALIDATION SPLIT ==========")

print("Training rows:", len(forecast_train_df))
print("Validation rows:", len(forecast_val_df))

print("Training period:",
      forecast_train_df["date"].min(),
      "to",
      forecast_train_df["date"].max())

print("Validation period:",
      forecast_val_df["date"].min(),
      "to",
      forecast_val_df["date"].max())

import joblib

joblib.dump(model, "models/random_forest_model.pkl")

print("Model saved successfully!")

