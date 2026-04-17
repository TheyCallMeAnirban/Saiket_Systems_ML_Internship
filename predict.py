"""
predict.py — run inference on new customer data using the saved model.

Usage:
    python predict.py <path_to_csv>

The CSV should have the same columns as the training data.
Churn and customerID columns are optional — they're dropped automatically.
Results are printed and saved to outputs/predictions.csv.
"""

import sys
import numpy as np
import pandas as pd
import joblib


def preprocess_for_inference(df, all_cols):
    df = df.copy()
    df.columns = df.columns.str.strip()
    df = df.drop(columns=["customerID", "Churn"], errors="ignore")

    if "TotalCharges" in df.columns:
        df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

    df = df.dropna()
    x = pd.get_dummies(df, drop_first=True)

    # Align to training schema — unseen columns dropped, missing ones filled with 0
    return x.reindex(columns=all_cols, fill_value=0)


def predict(csv_path):
    model = joblib.load("outputs/model.pkl")
    scaler = joblib.load("outputs/scaler.pkl")

    # Load the optimal threshold saved during training
    try:
        with open("outputs/threshold.txt") as f:
            threshold = float(f.read().strip())
    except FileNotFoundError:
        threshold = 0.5

    df = pd.read_csv(csv_path)
    original_ids = df["customerID"].values if "customerID" in df.columns else None

    # Apply same preprocessing steps as training
    x_raw = preprocess_for_inference(df, list(scaler.feature_names_in_))
    x_scaled = pd.DataFrame(scaler.transform(x_raw), columns=scaler.feature_names_in_)

    # Narrow to only the features the final model was trained on
    x_final = x_scaled[list(model.feature_names_in_)]

    probs = model.predict_proba(x_final)[:, 1]
    preds = (probs >= threshold).astype(int)
    risk = np.where(probs >= 0.7, "High", np.where(probs >= 0.4, "Medium", "Low"))

    results = pd.DataFrame({
        "churn_probability": np.round(probs, 4),
        "predicted_churn": preds,
        "risk_label": risk,
    })

    if original_ids is not None:
        results.insert(0, "customerID", original_ids[:len(results)])

    print(f"\nThreshold used: {threshold:.2f}\n")
    print(results.to_string(index=False))
    results.to_csv("outputs/predictions.csv", index=False)
    print("\nSaved → outputs/predictions.csv")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python predict.py <path_to_csv>")
        sys.exit(1)
    predict(sys.argv[1])
