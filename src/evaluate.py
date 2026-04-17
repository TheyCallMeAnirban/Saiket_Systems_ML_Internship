import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    roc_auc_score,
    confusion_matrix,
    roc_curve,
    f1_score,
)


def evaluate_model(model, x_test, y_test):
    y_prob = model.predict_proba(x_test)[:, 1]

    # Sweep thresholds and pick the one that maximises churn-class F1
    thresholds = np.linspace(0.1, 0.9, 81)
    f1_scores = [f1_score(y_test, (y_prob >= t).astype(int)) for t in thresholds]
    opt_threshold = float(thresholds[np.argmax(f1_scores)])
    y_pred = (y_prob >= opt_threshold).astype(int)

    acc = accuracy_score(y_test, y_pred)
    roc = roc_auc_score(y_test, y_prob)
    report = classification_report(y_test, y_pred)

    print("\n=== Evaluation ===")
    print(f"Optimal threshold : {opt_threshold:.2f}")
    print(f"Accuracy          : {acc:.4f}")
    print(f"ROC-AUC           : {roc:.4f}")
    print("\nClassification Report:\n", report)

    with open("outputs/results.txt", "w") as f:
        f.write(f"Optimal Threshold: {opt_threshold:.2f}\n")
        f.write(f"Accuracy: {acc}\nROC-AUC: {roc}\n\n{report}")

    # Save threshold for predict.py to consume
    with open("outputs/threshold.txt", "w") as f:
        f.write(str(opt_threshold))

    # Sort by absolute coefficient so negative drivers aren't missed
    feature_importance = pd.Series(model.coef_[0], index=x_test.columns)
    top_features = feature_importance.abs().sort_values(ascending=False).head(10)
    print("\nTop Features:\n", top_features)
    top_features.to_csv("outputs/feature_importance.txt")

    _plot_confusion_matrix(y_test, y_pred)
    _plot_roc_curve(y_test, y_prob, opt_threshold)


def _plot_confusion_matrix(y_test, y_pred):
    cm = confusion_matrix(y_test, y_pred)

    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(cm, cmap="Blues")
    plt.colorbar(im, ax=ax)

    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(["No Churn", "Churn"])
    ax.set_yticklabels(["No Churn", "Churn"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("Confusion Matrix")

    for i in range(2):
        for j in range(2):
            ax.text(
                j, i, cm[i, j], ha="center", va="center", fontweight="bold",
                color="white" if cm[i, j] > cm.max() / 2 else "black",
            )

    plt.tight_layout()
    plt.savefig("outputs/confusion_matrix.png", dpi=150)
    plt.close()


def _plot_roc_curve(y_test, y_prob, opt_threshold=0.5):
    fpr, tpr, curve_thresholds = roc_curve(y_test, y_prob)
    auc = roc_auc_score(y_test, y_prob)

    # Mark the operating point on the curve
    closest_idx = np.argmin(np.abs(curve_thresholds - opt_threshold))

    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(fpr, tpr, label=f"AUC = {auc:.3f}", color="steelblue", lw=2)
    ax.plot([0, 1], [0, 1], "k--", alpha=0.4)
    ax.scatter(
        fpr[closest_idx], tpr[closest_idx], color="red", zorder=5,
        label=f"Threshold = {opt_threshold:.2f}",
    )
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve")
    ax.legend()

    plt.tight_layout()
    plt.savefig("outputs/roc_curve.png", dpi=150)
    plt.close()