"""
generate_data.py
================
Generates a realistic synthetic Car Sales dataset and writes it to Car_sales.csv.
Run this once to populate the CSV before training the model.

Usage:
    python generate_data.py
"""

import numpy as np
import pandas as pd

SEED = 42
np.random.seed(SEED)

NUM_ROWS = 800

# ---------------------------------------------------------------------------
# 1.  Categorical features
# ---------------------------------------------------------------------------
manufacturers = [
    "Toyota", "Honda", "Ford", "Chevrolet", "BMW", "Mercedes-Benz",
    "Audi", "Hyundai", "Kia", "Nissan", "Volkswagen", "Subaru",
    "Mazda", "Tesla", "Jeep",
]
vehicle_types = ["Sedan", "SUV", "Truck", "Hatchback", "Coupe"]

manufacturer = np.random.choice(manufacturers, NUM_ROWS)
vehicle_type = np.random.choice(vehicle_types, NUM_ROWS, p=[0.30, 0.30, 0.15, 0.15, 0.10])

# ---------------------------------------------------------------------------
# 2.  Numeric features (with realistic correlations)
# ---------------------------------------------------------------------------
engine_size = np.round(np.random.uniform(1.0, 6.0, NUM_ROWS), 1)
horsepower = np.round(engine_size * 40 + np.random.normal(0, 20, NUM_ROWS), 0)
horsepower = np.clip(horsepower, 60, 400)

fuel_efficiency = np.round(50 - engine_size * 5 + np.random.normal(0, 3, NUM_ROWS), 1)
fuel_efficiency = np.clip(fuel_efficiency, 10, 50)

price_in_thousands = np.round(
    5 + engine_size * 6 + horsepower * 0.05 + np.random.normal(0, 4, NUM_ROWS), 2
)
price_in_thousands = np.clip(price_in_thousands, 8, 80)

year_resale_value = np.round(price_in_thousands * np.random.uniform(0.40, 0.75, NUM_ROWS), 2)

curb_weight = np.round(1800 + engine_size * 300 + np.random.normal(0, 150, NUM_ROWS), 0)
wheelbase = np.round(95 + engine_size * 5 + np.random.normal(0, 4, NUM_ROWS), 1)
width = np.round(65 + engine_size * 2 + np.random.normal(0, 2, NUM_ROWS), 1)
length = np.round(160 + engine_size * 10 + np.random.normal(0, 8, NUM_ROWS), 1)
fuel_capacity = np.round(10 + engine_size * 3 + np.random.normal(0, 2, NUM_ROWS), 1)

# Advertising spend in thousands (important predictor)
ad_spend = np.round(np.random.uniform(50, 500, NUM_ROWS), 1)

# Month (seasonality)
month = np.random.randint(1, 13, NUM_ROWS)

# ---------------------------------------------------------------------------
# 3.  Target: Sales_in_thousands (synthesised with known relationships)
# ---------------------------------------------------------------------------
sales = (
    20
    + ad_spend * 0.08
    - price_in_thousands * 0.3
    + fuel_efficiency * 0.5
    + horsepower * 0.02
    + np.where(vehicle_type == "SUV", 8, 0)
    + np.where(vehicle_type == "Truck", 5, 0)
    + 4 * np.sin(month * np.pi / 6)          # seasonal bump
    + np.random.normal(0, 5, NUM_ROWS)        # noise
)
sales_in_thousands = np.round(np.clip(sales, 1, 120), 2)

# ---------------------------------------------------------------------------
# 4.  Assemble & save
# ---------------------------------------------------------------------------
df = pd.DataFrame({
    "Manufacturer": manufacturer,
    "Vehicle_Type": vehicle_type,
    "Engine_Size": engine_size,
    "Horsepower": horsepower,
    "Fuel_Efficiency": fuel_efficiency,
    "Price_in_Thousands": price_in_thousands,
    "Year_Resale_Value": year_resale_value,
    "Curb_Weight": curb_weight,
    "Wheelbase": wheelbase,
    "Width": width,
    "Length": length,
    "Fuel_Capacity": fuel_capacity,
    "Ad_Spend_Thousands": ad_spend,
    "Month": month,
    "Sales_in_Thousands": sales_in_thousands,
})

# Inject ~2 % missing values randomly to make training more realistic
mask = np.random.random(df.shape) < 0.02
mask[:, -1] = False          # never null-out the target
df = df.mask(mask)

df.to_csv("Car_sales.csv", index=False)
print(f"[OK] Generated {len(df)} rows -> Car_sales.csv")
print(df.head(10).to_string())
