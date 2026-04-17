# Customer Churn Prediction

This was my internship project where I built a machine learning model to predict which telecom customers are likely to churn. The idea is pretty straightforward — if we can identify at-risk customers early, the business can take action before losing them.

---

## What I Did

### Data Cleaning
The dataset had a few issues I had to fix first — `TotalCharges` was loaded as a string (which was annoying), there were some null values, and `customerID` was completely useless for prediction so I dropped it. I also one-hot encoded all the categorical columns.

One thing I was careful about: I made sure the scaler was only fit on the training data. I learned that fitting it on the full dataset before splitting is actually a form of data leakage, so I fixed that.

### Feature Selection
After an initial model fit, I used sklearn's `SelectFromModel` to drop features whose coefficients were below the median. This cut the feature count from 30 down to 21 — removes the noise and keeps what actually matters.

### Model
I went with **Logistic Regression** because it's interpretable and works well for binary classification. I used `class_weight="balanced"` since the dataset is imbalanced (more non-churners than churners). I also ran a `GridSearchCV` over different values of `C` to find the best regularization — ended up being `C=100`.

### Threshold Tuning
By default, most models predict churn if the probability is above 0.5. But that's not always the best cutoff. I swept through different thresholds and found that **0.62** gives the best F1 score for the churn class. This made a noticeable difference in the results.

---

## Results

| Metric | Score |
|---|---|
| Accuracy | 0.775 |
| ROC-AUC | 0.835 |
| Precision (Churn) | 0.56 |
| Recall (Churn) | 0.70 |
| F1 (Churn) | 0.62 |

The ROC-AUC of 0.835 means the model is pretty good at ranking churners above non-churners. The recall of 0.70 means we're catching 70% of customers who would actually churn, which I think is solid for a first model.

---

## Key Findings

From the model coefficients, the biggest factors driving churn were:

- **Tenure** — newer customers churn way more than long-term ones
- **Monthly Charges** — higher bills = more likely to leave
- **Fiber Optic Internet** — this service type had noticeably higher churn
- **Contract Type** — month-to-month customers churn much more than those on 1 or 2 year contracts
- **Electronic Check Payment** — not sure why exactly, but this group churned more

---

## Output Files

After running `main.py`, these get saved to the `outputs/` folder:

- `model.pkl` — the trained model
- `scaler.pkl` — the fitted scaler (needed for inference)
- `threshold.txt` — the optimal threshold (0.62)
- `results.txt` — accuracy, ROC-AUC, and full classification report
- `feature_importance.txt` — top features by coefficient magnitude
- `confusion_matrix.png` — visual of predictions vs actual
- `roc_curve.png` — ROC curve with the operating point marked

---

## How to Run

```bash
# Train the model
python main.py

# Predict on new customer data
python predict.py data/new_customers.csv
```

The `predict.py` script outputs a churn probability, a binary prediction, and a risk label (Low / Medium / High) for each customer. Results are saved to `outputs/predictions.csv`.