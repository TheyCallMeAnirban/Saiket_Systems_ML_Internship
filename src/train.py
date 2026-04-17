import joblib
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV


def train_model(x_train, y_train, tune=True):
    base = LogisticRegression(max_iter=2000, class_weight="balanced", random_state=42)

    if not tune:
        base.fit(x_train, y_train)
        return base

    # Tune regularization strength over a log-scale grid
    search = GridSearchCV(
        base,
        param_grid={"C": [0.01, 0.1, 1, 10, 100]},
        cv=5,
        scoring="roc_auc",
        n_jobs=-1,
    )
    search.fit(x_train, y_train)

    best = search.best_estimator_
    print(f"Best C: {search.best_params_['C']}  |  CV ROC-AUC: {search.best_score_:.4f}")

    joblib.dump(best, "outputs/model.pkl")
    return best