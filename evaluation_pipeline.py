"""
Module 5 Week A — Integration: ML Evaluation Pipeline
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import cross_validate, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.dummy import DummyClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score


NUMERIC_FEATURES = ["tenure", "monthly_charges", "total_charges",
                   "num_support_calls", "senior_citizen",
                   "has_partner", "has_dependents"]

CATEGORICAL_FEATURES = ["gender", "contract_type", "internet_service",
                        "payment_method"]


# =========================
# Task 1
# =========================
def load_and_prepare(filepath="data/telecom_churn.csv"):
    df = pd.read_csv(filepath)

    # 🔥 تنظيف أسماء الأعمدة (مهم جداً)
    df.columns = df.columns.str.strip().str.lower()

    # drop id
    if "customer_id" in df.columns:
        df = df.drop(columns=["customer_id"])

    # ✅ FIX المشكلة
    y = df["churned"]
    X = df.drop(columns=["churned"])

    return X, y


# =========================
# Task 2
# =========================
def build_preprocessor():
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            ("cat", OneHotEncoder(drop="first", handle_unknown="ignore"), CATEGORICAL_FEATURES)
        ]
    )
    return preprocessor


# =========================
# Task 3
# =========================
def define_models():
    preprocessor = build_preprocessor()

    models = {
        "LogReg_default": Pipeline([
            ("preprocessor", preprocessor),
            ("model", LogisticRegression(
                C=1.0,
                random_state=42,
                max_iter=1000,
                class_weight="balanced"
            ))
        ]),

        "LogReg_L1": Pipeline([
            ("preprocessor", preprocessor),
            ("model", LogisticRegression(
                C=0.1,
                penalty="l1",
                solver="saga",
                random_state=42,
                max_iter=1000,
                class_weight="balanced"
            ))
        ]),

        "RidgeClassifier": Pipeline([
            ("preprocessor", preprocessor),
            ("model", RidgeClassifier(
                alpha=1.0,
                class_weight="balanced"
            ))
        ]),

        "Dummy_most_frequent": Pipeline([
            ("preprocessor", preprocessor),
            ("model", DummyClassifier(strategy="most_frequent"))
        ]),

        "Dummy_stratified": Pipeline([
            ("preprocessor", preprocessor),
            ("model", DummyClassifier(strategy="stratified", random_state=42))
        ])
    }

    return models


# =========================
# Task 4
# =========================
def evaluate_models(models, X, y, cv=5, random_state=42):
    results = []

    skf = StratifiedKFold(n_splits=cv, shuffle=True, random_state=random_state)

    for name, model in models.items():
        scores = cross_validate(
            model,
            X,
            y,
            cv=skf,
            scoring=["accuracy", "precision", "recall", "f1"]
        )

        results.append({
            "model": name,
            "accuracy_mean": np.mean(scores["test_accuracy"]),
            "accuracy_std": np.std(scores["test_accuracy"]),
            "precision_mean": np.mean(scores["test_precision"]),
            "recall_mean": np.mean(scores["test_recall"]),
            "f1_mean": np.mean(scores["test_f1"])
        })

    return pd.DataFrame(results)


# =========================
# Task 5
# =========================
def final_evaluation(pipeline, X_train, X_test, y_train, y_test):
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)

    return {
        "accuracy": accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, zero_division=0),
        "recall": recall_score(y_test, y_pred),
        "f1": f1_score(y_test, y_pred)
    }


# =========================
# Recommendation (printing)
# =========================
def recommend_model(results_df):
    print("\n=== Model Comparison Table (CV results) ===")
    print(results_df.to_string(index=False))
    print("\n=== Recommendation ===")
    print("Check PR description for final explanation.")


# =========================
# MAIN
# =========================
if __name__ == "__main__":
    X, y = load_and_prepare()

    print(f"Data: {X.shape[0]} rows, {X.shape[1]} features")
    print(f"Churn rate: {y.mean():.2%}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    print(f"Train: {X_train.shape[0]} | Test: {X_test.shape[0]}")

    models = define_models()

    results = evaluate_models(models, X_train, y_train)

    recommend_model(results)

    # 🔥 اختيار أفضل موديل (بدون Dummy)
    real_models = results[~results["model"].str.contains("Dummy")]
    best_row = real_models.sort_values(by="f1_mean", ascending=False).iloc[0]
    best_model_name = best_row["model"]

    print(f"\nBest Model: {best_model_name}")

    best_model = models[best_model_name]

    final_metrics = final_evaluation(
        best_model,
        X_train, X_test,
        y_train, y_test
    )

    print("\n=== Final Test Results ===")
    for k, v in final_metrics.items():
        print(f"{k}: {v:.3f}")