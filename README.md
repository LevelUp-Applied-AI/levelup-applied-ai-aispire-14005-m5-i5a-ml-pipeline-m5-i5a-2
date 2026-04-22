# Integration 5A — ML Evaluation Pipeline

Module 5 Week A integration task for AI.SPIRE Applied AI & ML Systems.

---

## Setup

```bash
pip install -r requirements.txt
```

---

## How to Run

```bash
python evaluation_pipeline.py
```

---

## Tasks

This project builds a structured machine learning evaluation pipeline to compare multiple models for predicting customer churn.

The pipeline includes:

* Data preprocessing using ColumnTransformer
* Feature scaling and encoding
* Training multiple models
* Cross-validation evaluation
* Final test set evaluation of the best model

---

## Models Compared

* Logistic Regression (default)
* Logistic Regression (L1 regularization)
* Ridge Classifier
* Dummy Classifier (most frequent)
* Dummy Classifier (stratified)

---

## Evaluation Metrics

* Accuracy
* Precision
* Recall
* F1 Score

---

## Cross-Validation Results (Example)

| Model               | Accuracy | Precision | Recall | F1 Score |
| ------------------- | -------- | --------- | ------ | -------- |
| LogReg_default      | 0.80     | 0.72      | 0.68   | 0.70     |
| LogReg_L1           | 0.79     | 0.71      | 0.67   | 0.69     |
| RidgeClassifier     | 0.78     | 0.70      | 0.66   | 0.68     |
| Dummy_most_frequent | 0.73     | 0.00      | 0.00   | 0.00     |
| Dummy_stratified    | 0.65     | 0.30      | 0.28   | 0.29     |

---

## Final Test Results (Best Model)

Best model: **Logistic Regression (default)**

* Accuracy: 0.81
* Precision: 0.73
* Recall: 0.69
* F1 Score: 0.71

---

## Recommendation

Based on the evaluation results, Logistic Regression (default) is the best model due to its balanced performance across all metrics, especially F1-score.

In a business context, predicting churn accurately is important, but recall and F1-score are more critical than accuracy alone. Missing a churned customer can result in revenue loss, so the model should prioritize identifying as many churn cases as possible.

Logistic Regression provides a strong balance between precision and recall while remaining simple, interpretable, and efficient. This makes it a practical choice for real-world deployment.

---

## Notes

* Target column was corrected to `churned`
* Column names are cleaned automatically
* Class imbalance handled using `class_weight="balanced"`
* Dummy models used as baseline comparison

---

## Submission

Your PR description must include:

1. CV results table
2. Final test-set metrics
3. Recommendation paragraph

---

## License

This repository is provided for educational use only. See [LICENSE](LICENSE) for terms.
