import joblib
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def preprocess_data(df):
    df.columns = df.columns.str.strip()
    df = df.drop(columns=["customerID"], errors="ignore")

    if "TotalCharges" in df.columns:
        df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")

    df = df.dropna()

    y = df["Churn"].map({"Yes": 1, "No": 0})
    x = pd.get_dummies(df.drop("Churn", axis=1), drop_first=True)

    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.2, random_state=42, stratify=y
    )

    # Fit on train only — prevents leakage into test set
    scaler = StandardScaler()
    x_train = pd.DataFrame(scaler.fit_transform(x_train), columns=x_train.columns)
    x_test = pd.DataFrame(scaler.transform(x_test), columns=x_test.columns)

    # Persist scaler so predict.py can apply the same transform at inference
    joblib.dump(scaler, "outputs/scaler.pkl")

    return x_train, x_test, y_train, y_test