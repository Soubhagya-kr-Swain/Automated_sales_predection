"""
sales_prediction.py
====================
End-to-end Automated Sales Prediction Pipeline.

Steps
-----
1. Load & inspect data
2. Exploratory Data Analysis  (EDA) -- saves charts to  ./output/
3. Preprocessing  (imputation, encoding, scaling)
4. Train multiple models  (Linear Regression, Random Forest, XGBoost)
5. Evaluate & compare  (MAE, RMSE, R2)
6. Save the best model to  ./output/best_model.pkl
7. Demonstrate prediction on new data

Usage:
    python sales_prediction.py
"""

# -- Imports ------------------------------------------------------------------
import os
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")                         # non-interactive backend
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from xgboost import XGBRegressor

warnings.filterwarnings("ignore")

# -- Configuration ------------------------------------------------------------
DATA_PATH   = "Car_sales.csv"
OUTPUT_DIR  = "output"
TARGET      = "Sales_in_Thousands"
TEST_SIZE   = 0.20
RANDOM_STATE = 42

os.makedirs(OUTPUT_DIR, exist_ok=True)
sns.set_theme(style="whitegrid", palette="deep", font_scale=1.1)

# =============================================================================
# 1.  LOAD & INSPECT
# =============================================================================
print("=" * 70)
print("  STEP 1 -- Loading Data")
print("=" * 70)

df = pd.read_csv(DATA_PATH)
print(f"\nShape : {df.shape}")
print(f"Columns: {list(df.columns)}\n")
print(df.head())
print("\n-- Data types --")
print(df.dtypes)
print("\n-- Missing values --")
print(df.isnull().sum())
print("\n-- Statistics --")
print(df.describe().round(2))

# =============================================================================
# 2.  EXPLORATORY DATA ANALYSIS (EDA)
# =============================================================================
print("\n" + "=" * 70)
print("  STEP 2 -- Exploratory Data Analysis")
print("=" * 70)

numeric_cols = df.select_dtypes(include=np.number).columns.tolist()
if TARGET in numeric_cols:
    numeric_cols.remove(TARGET)

# 2-a  Target distribution
fig, ax = plt.subplots(figsize=(8, 4))
sns.histplot(df[TARGET].dropna(), kde=True, bins=30, color="#4C72B0", ax=ax)
ax.set_title("Distribution of Sales", fontsize=14, fontweight="bold")
ax.set_xlabel("Sales (in Thousands)")
fig.tight_layout()
fig.savefig(os.path.join(OUTPUT_DIR, "01_target_distribution.png"), dpi=150)
plt.close(fig)
print("  [v] Saved target distribution plot")

# 2-b  Correlation heatmap
fig, ax = plt.subplots(figsize=(12, 8))
corr = df[numeric_cols + [TARGET]].corr()
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="RdBu_r",
            center=0, linewidths=0.5, ax=ax)
ax.set_title("Feature Correlation Matrix", fontsize=14, fontweight="bold")
fig.tight_layout()
fig.savefig(os.path.join(OUTPUT_DIR, "02_correlation_heatmap.png"), dpi=150)
plt.close(fig)
print("  [v] Saved correlation heatmap")

# 2-c  Feature vs Target scatter (top 4 correlated features)
top_features = corr[TARGET].drop(TARGET).abs().sort_values(ascending=False).head(4).index.tolist()
fig, axes = plt.subplots(2, 2, figsize=(12, 9))
for ax, feat in zip(axes.ravel(), top_features):
    sns.scatterplot(data=df, x=feat, y=TARGET, alpha=0.45, ax=ax, color="#DD8452")
    ax.set_title(f"{feat} vs Sales", fontweight="bold")
fig.suptitle("Top Correlated Features vs Sales", fontsize=15, fontweight="bold", y=1.01)
fig.tight_layout()
fig.savefig(os.path.join(OUTPUT_DIR, "03_feature_vs_target.png"), dpi=150)
plt.close(fig)
print("  [v] Saved feature-vs-target scatter plots")

# 2-d  Categorical distributions
cat_cols = df.select_dtypes(include="object").columns.tolist()
if cat_cols:
    fig, axes = plt.subplots(1, len(cat_cols), figsize=(7 * len(cat_cols), 5))
    if len(cat_cols) == 1:
        axes = [axes]
    for ax, col in zip(axes, cat_cols):
        sns.boxplot(data=df, x=col, y=TARGET, ax=ax, palette="Set2")
        ax.set_title(f"Sales by {col}", fontweight="bold")
        ax.tick_params(axis="x", rotation=45)
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, "04_categorical_boxplots.png"), dpi=150)
    plt.close(fig)
    print("  [v] Saved categorical box-plots")

# =============================================================================
# 3.  PREPROCESSING
# =============================================================================
print("\n" + "=" * 70)
print("  STEP 3 -- Preprocessing")
print("=" * 70)

# Drop rows where target is missing
df = df.dropna(subset=[TARGET])

X = df.drop(columns=[TARGET])
y = df[TARGET]

# Identify column types
num_features = X.select_dtypes(include=np.number).columns.tolist()
cat_features = X.select_dtypes(include="object").columns.tolist()

print(f"  Numeric features  ({len(num_features)}): {num_features}")
print(f"  Categorical features ({len(cat_features)}): {cat_features}")

# Label-encode categoricals  (one-hot is fine too, but LabelEncoder keeps
# feature names simpler for tree-based models)
label_encoders = {}
for col in cat_features:
    le = LabelEncoder()
    X[col] = X[col].astype(str)                          # handle NaN -> "nan"
    le.fit(X[col])
    X[col] = le.transform(X[col])
    label_encoders[col] = le

# Impute missing numerics with median
num_imputer = SimpleImputer(strategy="median")
X[num_features] = num_imputer.fit_transform(X[num_features])

# Scale
scaler = StandardScaler()
X_scaled = pd.DataFrame(scaler.fit_transform(X), columns=X.columns, index=X.index)

# Train / test split
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=TEST_SIZE, random_state=RANDOM_STATE
)
print(f"\n  Train set: {X_train.shape[0]} samples")
print(f"  Test set : {X_test.shape[0]} samples")

# =============================================================================
# 4.  MODEL TRAINING
# =============================================================================
print("\n" + "=" * 70)
print("  STEP 4 -- Training Models")
print("=" * 70)

models = {
    "Linear Regression":      LinearRegression(),
    "Ridge Regression":       Ridge(alpha=1.0),
    "Lasso Regression":       Lasso(alpha=0.1),
    "Random Forest":          RandomForestRegressor(
                                  n_estimators=200, max_depth=12,
                                  random_state=RANDOM_STATE, n_jobs=-1),
    "Gradient Boosting":      GradientBoostingRegressor(
                                  n_estimators=200, max_depth=5, learning_rate=0.1,
                                  random_state=RANDOM_STATE),
    "XGBoost":                XGBRegressor(
                                  n_estimators=200, max_depth=5, learning_rate=0.1,
                                  random_state=RANDOM_STATE, verbosity=0),
}

results = []

for name, model in models.items():
    # Cross-validation on training set
    cv_scores = cross_val_score(model, X_train, y_train,
                                cv=5, scoring="neg_mean_absolute_error")
    cv_mae = -cv_scores.mean()

    # Fit on full training set & evaluate on hold-out test
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    mae  = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2   = r2_score(y_test, y_pred)

    results.append({
        "Model": name,
        "CV_MAE": round(cv_mae, 3),
        "Test_MAE": round(mae, 3),
        "Test_RMSE": round(rmse, 3),
        "Test_R2": round(r2, 4),
    })
    print(f"  [v] {name:25s}  MAE={mae:.3f}  RMSE={rmse:.3f}  R2={r2:.4f}")

# =============================================================================
# 5.  EVALUATION & COMPARISON
# =============================================================================
print("\n" + "=" * 70)
print("  STEP 5 -- Model Comparison")
print("=" * 70)

results_df = pd.DataFrame(results).sort_values("Test_MAE")
print("\n" + results_df.to_string(index=False))

# Bar chart -- R2 comparison
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

colors = sns.color_palette("viridis", len(results_df))
axes[0].barh(results_df["Model"], results_df["Test_R2"], color=colors)
axes[0].set_xlabel("R2 Score")
axes[0].set_title("Model R2 Comparison", fontweight="bold")

axes[1].barh(results_df["Model"], results_df["Test_MAE"], color=colors)
axes[1].set_xlabel("Mean Absolute Error")
axes[1].set_title("Model MAE Comparison", fontweight="bold")

fig.tight_layout()
fig.savefig(os.path.join(OUTPUT_DIR, "05_model_comparison.png"), dpi=150)
plt.close(fig)
print("\n  [v] Saved model comparison chart")

# =============================================================================
# 6.  SAVE BEST MODEL
# =============================================================================
print("\n" + "=" * 70)
print("  STEP 6 -- Saving Best Model")
print("=" * 70)

best_name = results_df.iloc[0]["Model"]
best_model = models[best_name]

# Actual vs Predicted plot for the best model
y_pred_best = best_model.predict(X_test)

fig, ax = plt.subplots(figsize=(7, 7))
ax.scatter(y_test, y_pred_best, alpha=0.5, edgecolor="k", linewidths=0.3, s=40)
limits = [min(y_test.min(), y_pred_best.min()) - 2,
          max(y_test.max(), y_pred_best.max()) + 2]
ax.plot(limits, limits, "--", color="crimson", linewidth=1.5, label="Perfect prediction")
ax.set_xlim(limits)
ax.set_ylim(limits)
ax.set_xlabel("Actual Sales (Thousands)", fontsize=12)
ax.set_ylabel("Predicted Sales (Thousands)", fontsize=12)
ax.set_title(f"Actual vs Predicted -- {best_name}", fontsize=14, fontweight="bold")
ax.legend()
fig.tight_layout()
fig.savefig(os.path.join(OUTPUT_DIR, "06_actual_vs_predicted.png"), dpi=150)
plt.close(fig)
print(f"  [v] Saved actual-vs-predicted plot for {best_name}")

# Feature importance (tree-based models only)
if hasattr(best_model, "feature_importances_"):
    importances = pd.Series(best_model.feature_importances_, index=X.columns)
    importances = importances.sort_values(ascending=True)
    fig, ax = plt.subplots(figsize=(8, 6))
    importances.plot.barh(ax=ax, color=sns.color_palette("mako", len(importances)))
    ax.set_title(f"Feature Importance -- {best_name}", fontsize=14, fontweight="bold")
    ax.set_xlabel("Importance")
    fig.tight_layout()
    fig.savefig(os.path.join(OUTPUT_DIR, "07_feature_importance.png"), dpi=150)
    plt.close(fig)
    print("  [v] Saved feature importance chart")

# Residual plot
residuals = y_test - y_pred_best
fig, ax = plt.subplots(figsize=(8, 5))
sns.histplot(residuals, kde=True, bins=30, color="#55A868", ax=ax)
ax.axvline(0, color="crimson", linestyle="--")
ax.set_title(f"Residual Distribution -- {best_name}", fontsize=14, fontweight="bold")
ax.set_xlabel("Residual (Actual - Predicted)")
fig.tight_layout()
fig.savefig(os.path.join(OUTPUT_DIR, "08_residuals.png"), dpi=150)
plt.close(fig)
print("  [v] Saved residual distribution plot")

# Persist model artefacts
artefacts = {
    "model": best_model,
    "scaler": scaler,
    "label_encoders": label_encoders,
    "num_imputer": num_imputer,
    "feature_order": list(X.columns),
    "num_features": num_features,
    "cat_features": cat_features,
}
model_path = os.path.join(OUTPUT_DIR, "best_model.pkl")
joblib.dump(artefacts, model_path)
print(f"\n  * Best model: {best_name}")
print(f"  * Saved to   : {model_path}")

# =============================================================================
# 7.  PREDICT ON NEW DATA (Demo)
# =============================================================================
print("\n" + "=" * 70)
print("  STEP 7 -- Sample Prediction")
print("=" * 70)

sample = pd.DataFrame([{
    "Manufacturer": "Toyota",
    "Vehicle_Type": "SUV",
    "Engine_Size": 2.5,
    "Horsepower": 203,
    "Fuel_Efficiency": 30.0,
    "Price_in_Thousands": 35.0,
    "Year_Resale_Value": 20.0,
    "Curb_Weight": 3500,
    "Wheelbase": 105.0,
    "Width": 73.0,
    "Length": 185.0,
    "Fuel_Capacity": 17.0,
    "Ad_Spend_Thousands": 250.0,
    "Month": 6,
}])

# Apply the same preprocessing
for col in cat_features:
    sample[col] = sample[col].astype(str)
    sample[col] = label_encoders[col].transform(sample[col])

sample[num_features] = num_imputer.transform(sample[num_features])
sample_scaled = pd.DataFrame(scaler.transform(sample), columns=sample.columns)

prediction = best_model.predict(sample_scaled)[0]
print(f"\n  Input  : Toyota SUV, 2.5L, 203HP, $35k, Ad-spend $250k, June")
print(f"  >>  Predicted Sales: {prediction:.2f} thousand units")

# =============================================================================
print("\n" + "=" * 70)
print("  [OK]  Pipeline Complete!  Check ./output/ for all artefacts.")
print("=" * 70)

# Save the results summary
results_df.to_csv(os.path.join(OUTPUT_DIR, "model_results.csv"), index=False)
print(f"  Results table saved to {OUTPUT_DIR}/model_results.csv")
