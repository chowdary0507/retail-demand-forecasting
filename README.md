# Retail Demand Forecasting & Inventory Optimization System

An end-to-end Data Science project that combines machine learning-based retail demand forecasting with inventory replenishment recommendations to support data-driven retail decisions.

## Project Overview

Retail businesses need to anticipate product demand to maintain sufficient inventory while avoiding unnecessary stock accumulation.

This project develops a demand forecasting and inventory decision-support system using historical retail sales data from 54 stores and 33 product families.

It uses a Random Forest regression model to forecast demand and applies inventory planning logic to calculate lead-time demand, safety stock, reorder points, and suggested replenishment quantities.

## Business Objectives

- Forecast future product demand across multiple retail stores.
- Estimate inventory requirements using predicted demand.
- Identify products that require replenishment.
- Provide actionable inventory insights through an interactive dashboard.

## Key Features

- **Data Analysis:** Explored historical sales patterns, seasonality, promotions, and store-level demand.
- **Demand Forecasting:** Engineered time-based features, lag variables, and rolling averages to train a Random Forest regression model.
- **Time-Series Validation:** Implemented chronological validation and recursive 16-day forecasting to evaluate multi-day performance.
- **Forecast Evaluation:** Assessed predictions using MAE, RMSE, and WAPE.
- **Inventory Optimization:** Calculated lead-time demand, safety stock, reorder points, and suggested replenishment quantities.
- **Interactive Dashboard:** Developed a Streamlit application with forecasting visualizations, inventory KPIs, filters, and downloadable recommendations.

## Technology Stack

- **Programming:** Python
- **Data Processing:** Pandas, NumPy
- **Machine Learning:** Scikit-learn, Random Forest Regressor
- **Visualization:** Matplotlib, Streamlit
- **Model Persistence:** Joblib
- **Development Tools:** VS Code, Git, GitHub

## Dataset

**Source:** Kaggle – Store Sales: Time Series Forecasting

https://www.kaggle.com/competitions/store-sales-time-series-forecasting/data

Dataset characteristics:

- 3,000,888 historical training records
- 54 retail stores
- 33 product families
- Daily sales observations
- Historical period: January 2013 – August 2017

## Model Performance

The Random Forest model was evaluated using a chronological validation period and recursive 16-day forecasting.

| Evaluation Metric | Result |
|---|---:|
| MAE | 93.76 |
| RMSE | 314.35 |
| WAPE | 20.07% |

These metrics represent the model's performance across 28,512 store-product-day predictions over the 16-day validation period.

## Inventory Optimization

The inventory engine uses a simulated 7-day supplier lead time to estimate replenishment requirements.

**Inventory calculations:**

- Lead-time demand: Predicted demand over the next 7 days.
- Safety stock: Additional buffer calculated using demand variability and a 95% service-level factor.
- Reorder point: Lead-time demand + safety stock.
- Suggested replenishment: Additional quantity required when simulated stock falls below the reorder point.

### Demonstration Results

| Metric | Result |
|---|---:|
| Store-product combinations | 1,782 |
| Products requiring reorder | 906 |
| Products with sufficient stock | 876 |
| Total suggested replenishment | 1,028,417 units |

**Important:** The dataset does not contain actual inventory records. Current stock levels are simulated using a reproducible random assumption. Therefore, these figures demonstrate the inventory recommendation logic and should not be interpreted as actual store inventory, realized savings, or verified replenishment orders.

## Streamlit Dashboard

The interactive dashboard provides:

- Overall project metrics
- Forecasting performance indicators
- Actual vs. predicted sales trends
- Inventory optimization KPIs
- Store and product-family filters
- Top replenishment recommendations
- Inventory status distribution
- Downloadable inventory recommendations

## Project Structure

```text
retail-demand-forecasting/
│
├── app/
│   └── app.py
│
├── data/
│   └── raw/
│
├── models/
│   └── random_forest_model.pkl
│
├── notebooks/
│
├── reports/
│   ├── daily_sales_trend.png
│   ├── weekday_sales.png
│   ├── 16_day_forecast_results.csv
│   └── inventory_recommendations.csv
│
├── src/
│   ├── data_cleaning.py
│   ├── data_validation.py
│   ├── inspect_data.py
│   ├── eda.py
│   ├── forecasting.py
│   ├── evaluation.py
│   ├── inventory.py
│   └── validate_16_days.py
│
├── .gitignore
├── requirements.txt
└── README.md
```

## Installation and Execution

### 1. Clone the repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
cd retail-demand-forecasting
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it on Windows:

```powershell
.venv\Scripts\activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

### 4. Run the Streamlit dashboard

```bash
python -m streamlit run app/app.py
```

The dashboard expects the generated forecast and inventory CSV files to be available in the `reports/` directory.

## Limitations and Assumptions

- Inventory levels are simulated because actual stock data is unavailable.
- Supplier lead time is assumed to be 7 days.
- Safety stock uses an estimated demand variability measure and a 95% service-level factor.
- The forecasting evaluation uses a historical 16-day validation window.
- Forecast performance may differ across stores, product families, and future periods.

## Future Improvements

- Integrate actual inventory and supplier lead-time data.
- Improve safety-stock estimation using historical forecast errors.
- Add dynamic inventory planning for different lead times.
- Explore additional forecasting models and compare their performance.
- Deploy the dashboard for wider access.

## Author

**Mastanaiah Rayani**

B.Tech Computer Science Engineering | Data Science & Machine Learning

Interested in Data Science, Machine Learning, Predictive Analytics, and Business Intelligence.
