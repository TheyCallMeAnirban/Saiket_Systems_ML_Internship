import pandas as pd
from src.preprocess import preprocess_data
from src.feature_select import select_features
from src.train import train_model
from src.evaluate import evaluate_model


def main():
    df = pd.read_csv("data/dataset.csv")
    print(f"Loaded dataset: {df.shape[0]} rows, {df.shape[1]} columns")

    x_train, x_test, y_train, y_test = preprocess_data(df)

    # Quick first pass — just to learn which features carry weight
    initial_model = train_model(x_train, y_train, tune=False)
    x_train, x_test = select_features(initial_model, x_train, x_test)

    # Full GridSearchCV on the cleaner, reduced feature set
    model = train_model(x_train, y_train, tune=True)
    evaluate_model(model, x_test, y_test)


if __name__ == "__main__":
    main()