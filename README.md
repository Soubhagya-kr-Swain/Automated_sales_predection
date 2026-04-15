# Automated Car Sales Prediction

An end-to-end machine learning pipeline that predicts car sales volume based on vehicle specifications, pricing, and advertising spend.

## Features

- **Automated EDA** — generates correlation heatmaps, distribution plots, and feature analysis charts
- **Multi-model comparison** — trains and evaluates 6 regression models:
  - Linear Regression, Ridge, Lasso
  - Random Forest, Gradient Boosting, XGBoost
- **Best model selection** — automatically picks the model with the lowest MAE
- **Prediction scripts** — interactive single-prediction and batch CSV modes
- **Reproducible pipeline** — handles missing data, encoding, and scaling automatically

## Project Structure

```
Automated_sales_predection/
├── generate_data.py        # Generate synthetic training data
├── sales_prediction.py     # Full ML pipeline (EDA → train → evaluate → save)
├── predict.py              # Standalone predictor (interactive + batch)
├── Car_sales.csv           # Dataset (generated or user-provided)
├── requirements.txt        # Python dependencies
├── output/                 # Generated artifacts
│   ├── 01–08_*.png         # EDA & evaluation charts
│   ├── best_model.pkl      # Serialized best model
│   └── model_results.csv   # Model comparison table
└── README.md
```

## Quick Start

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

### 2. Generate sample data (or use your own)

```bash
python generate_data.py
```

> To use your own data, replace `Car_sales.csv` keeping the same column format.

### 3. Train and evaluate models

```bash
python sales_prediction.py
```

This will:
- Run exploratory data analysis and save charts to `output/`
- Train 6 regression models with 5-fold cross-validation
- Compare models and save the best one to `output/best_model.pkl`

### 4. Make predictions

```bash
# Interactive mode — enter values one by one
python predict.py

# Batch mode — predict from a CSV file
python predict.py --csv new_data.csv
```

## Results

| Model              | Test MAE | Test RMSE | Test R² |
|--------------------|----------|-----------|---------|
| **Lasso Regression** | **5.102** | **6.623** | **0.7434** |
| Random Forest      | 5.205    | 6.772     | 0.7317  |
| XGBoost            | 5.243    | 6.591     | 0.7459  |
| Ridge Regression   | 5.270    | 6.813     | 0.7285  |
| Gradient Boosting  | 5.272    | 6.713     | 0.7364  |
| Linear Regression  | 5.276    | 6.821     | 0.7279  |

### Sample Visualizations

#### Correlation Heatmap
![Correlation Heatmap](output/02_correlation_heatmap.png)

#### Model Comparison
![Model Comparison](output/05_model_comparison.png)

#### Actual vs Predicted
![Actual vs Predicted](output/06_actual_vs_predicted.png)

## Dataset Features

| Feature | Description |
|---------|-------------|
| `Manufacturer` | Car brand (Toyota, BMW, etc.) |
| `Vehicle_Type` | Sedan, SUV, Truck, Hatchback, Coupe |
| `Engine_Size` | Engine displacement (liters) |
| `Horsepower` | Engine power output |
| `Fuel_Efficiency` | Miles per gallon |
| `Price_in_Thousands` | Vehicle price ($K) |
| `Year_Resale_Value` | Estimated resale value ($K) |
| `Curb_Weight` | Vehicle weight (lbs) |
| `Wheelbase` | Distance between axles (in) |
| `Width` / `Length` | Vehicle dimensions (in) |
| `Fuel_Capacity` | Fuel tank size (gallons) |
| `Ad_Spend_Thousands` | Advertising budget ($K) |
| `Month` | Month of sale (1–12) |
| **`Sales_in_Thousands`** | **Target — units sold ($K)** |

## Tech Stack

- Python 3.11
- pandas, NumPy
- scikit-learn, XGBoost
- Matplotlib, Seaborn

## License

MIT
