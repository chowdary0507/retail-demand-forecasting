
import pandas as pd
import numpy as np
import joblib

from sklearn.preprocessing import OrdinalEncoder
from sklearn.metrics import mean_absolute_error, mean_squared_error


# 1. Load trained model
model = joblib.load("models/random_forest_model.pkl")


# 2. Load historical sales data
df = pd.read_csv(
    "data/raw/train.csv",
    usecols=["date", "store_nbr", "family", "sales", "onpromotion"]
)

df["date"] = pd.to_datetime(df["date"])

# Keep data up to July 30, 2017
df = df[df["date"] <= "2017-07-30"].copy()

df = df.sort_values(["store_nbr", "family", "date"])


# 3. Encode product families
encoder = OrdinalEncoder()
encoder.fit(df[["family"]])

family_mapping = {
    family: index
    for index, family in enumerate(encoder.categories_[0])
}


# 4. Load 16-day validation data
val_df = pd.read_csv(
    "data/raw/train.csv",
    usecols=["date", "store_nbr", "family", "sales", "onpromotion"]
)

val_df["date"] = pd.to_datetime(val_df["date"])

val_df = val_df[
    (val_df["date"] >= "2017-07-31") &
    (val_df["date"] <= "2017-08-15")
].copy()

val_df = val_df.sort_values(["date", "store_nbr", "family"])


# 5. Prepare historical sales for each store-product combination
history = {}

for (store, family), group in df.groupby(["store_nbr", "family"]):
    history[(store, family)] = group["sales"].tolist()


# 6. Recursive 16-day forecasting
predictions = []

for date in sorted(val_df["date"].unique()):

    day_df = val_df[val_df["date"] == date]

    features = []

    for row in day_df.itertuples():

        past_sales = history[(row.store_nbr, row.family)]

        features.append({
            "store_nbr": row.store_nbr,
            "family_encoded": family_mapping[row.family],
            "onpromotion": row.onpromotion,
            "day_of_week": row.date.day_of_week,
            "month": row.date.month,
            "day": row.date.day,
            "is_weekend": int(row.date.day_of_week >= 5),
            "lag_1": past_sales[-1],
            "lag_7": past_sales[-7],
            "rolling_mean_7": np.mean(past_sales[-7:])
        })

    X_day = pd.DataFrame(features)

    # Predict sales for the current day
    day_predictions = model.predict(X_day)

    # Store predictions and update historical sales
    for row, prediction in zip(day_df.itertuples(), day_predictions):

        prediction = max(0, prediction)

        predictions.append({
            "date": date,
            "store_nbr": row.store_nbr,
            "family": row.family,
            "actual_sales": row.sales,
            "predicted_sales": prediction
        })

        history[(row.store_nbr, row.family)].append(prediction)


# 7. Evaluate forecast performance
results_df = pd.DataFrame(predictions)

actual = results_df["actual_sales"]
predicted = results_df["predicted_sales"]

mae = mean_absolute_error(actual, predicted)

rmse = np.sqrt(
    mean_squared_error(actual, predicted)
)

wape = (
    np.sum(np.abs(actual - predicted))
    / np.sum(np.abs(actual))
) * 100


# 8. Display results
print("\n========== RECURSIVE FORECAST ==========")
print("Total predictions:", len(results_df))
print("Forecast days:", results_df["date"].nunique())

print("\n========== 16-DAY FORECAST EVALUATION ==========")
print(f"MAE:  {mae:.2f}")
print(f"RMSE: {rmse:.2f}")
print(f"WAPE: {wape:.2f}%")

results_df.to_csv(
    "reports/16_day_forecast_results.csv",
    index=False
)

print("Forecast results saved successfully!")
