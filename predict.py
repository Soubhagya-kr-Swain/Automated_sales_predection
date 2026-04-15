"""
predict.py
==========
Standalone prediction script that loads the saved model and predicts
sales for new input data.

Usage:
    python predict.py                          # interactive mode
    python predict.py --csv new_data.csv       # batch mode from CSV
"""

import argparse
import os
import sys
import numpy as np
import pandas as pd
import joblib

MODEL_PATH = os.path.join("output", "best_model.pkl")


def load_artefacts():
    """Load the saved model and preprocessing artefacts."""
    if not os.path.exists(MODEL_PATH):
        print(f"[ERROR] Model not found at {MODEL_PATH}.")
        print("   Run  'python sales_prediction.py'  first to train and save a model.")
        sys.exit(1)
    return joblib.load(MODEL_PATH)


def preprocess(df: pd.DataFrame, artefacts: dict) -> pd.DataFrame:
    """Apply the same preprocessing that was used during training."""
    model         = artefacts["model"]
    scaler        = artefacts["scaler"]
    label_encs    = artefacts["label_encoders"]
    imputer       = artefacts["num_imputer"]
    feature_order = artefacts["feature_order"]
    num_features  = artefacts["num_features"]
    cat_features  = artefacts["cat_features"]

    df = df.copy()

    # Encode categorical columns
    for col in cat_features:
        df[col] = df[col].astype(str)
        df[col] = label_encs[col].transform(df[col])

    # Impute numeric columns
    df[num_features] = imputer.transform(df[num_features])

    # Ensure correct column order
    df = df[feature_order]

    # Scale
    df_scaled = pd.DataFrame(scaler.transform(df), columns=feature_order)
    return df_scaled


def predict_interactive(artefacts: dict):
    """Prompt the user for feature values and return a prediction."""
    print("\n" + "=" * 60)
    print("    Car Sales Prediction — Interactive Mode")
    print("=" * 60)

    feature_order = artefacts["feature_order"]
    cat_features  = artefacts["cat_features"]

    row = {}
    for feat in feature_order:
        if feat in cat_features:
            known_labels = list(artefacts["label_encoders"][feat].classes_)
            val = input(f"  {feat} {known_labels}: ").strip()
        else:
            val = input(f"  {feat}: ").strip()
            val = float(val) if val else np.nan
        row[feat] = val

    sample = pd.DataFrame([row])
    sample_scaled = preprocess(sample, artefacts)
    pred = artefacts["model"].predict(sample_scaled)[0]
    print(f"\n  >>  Predicted Sales: {pred:.2f} thousand units\n")


def predict_batch(csv_path: str, artefacts: dict):
    """Predict on an entire CSV file and save results."""
    print(f"\n   Reading {csv_path} …")
    df = pd.read_csv(csv_path)
    df_scaled = preprocess(df, artefacts)
    preds = artefacts["model"].predict(df_scaled)
    df["Predicted_Sales_Thousands"] = np.round(preds, 2)

    out_path = csv_path.replace(".csv", "_predictions.csv")
    df.to_csv(out_path, index=False)
    print(f"  [OK] Predictions saved to {out_path}")
    print(df[["Predicted_Sales_Thousands"]].describe().round(2))


def main():
    parser = argparse.ArgumentParser(description="Car Sales Predictor")
    parser.add_argument("--csv", type=str, default=None,
                        help="Path to a CSV file for batch prediction")
    args = parser.parse_args()

    artefacts = load_artefacts()

    if args.csv:
        predict_batch(args.csv, artefacts)
    else:
        predict_interactive(artefacts)


if __name__ == "__main__":
    main()
