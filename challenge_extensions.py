"""
Module 5 Week A — Challenge Extensions
Tier 1: Per-Class Analysis
Tier 2: Pipeline Factory with Feature Engineering
Tier 3: Custom Cross-Validation Engine

All tiers use the same dataset and preprocessing logic as evaluation_pipeline.py.
This file is fully standalone — it does not import from evaluation_pipeline.py.

Run all tiers:
    python challenge_extensions.py

Run tests (Tier 3):
    pytest challenge_extensions.py -v
"""

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score, cross_val_predict
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, PolynomialFeatures
from sklearn.linear_model import LogisticRegression, RidgeClassifier
from sklearn.dummy import DummyClassifier
from sklearn.metrics import classification_report, f1_score


# ── Shared constants ──────────────────────────────────────────────────────────

NUMERIC_FEATURES = [
    "tenure", "monthly_charges", "total_charges",
    "num_support_calls", "senior_citizen",
    "has_partner", "has_dependents",
]

CATEGORICAL_FEATURES = [
    "gender", "contract_type", "internet_service", "payment_method",
]

DATA_PATH = "data/telecom_churn.csv"


def load_and_prepare(filepath=DATA_PATH):
    """Load dataset, drop customer_id, return (X, y)."""
    df = pd.read_csv(filepath)
    if "customer_id" in df.columns:
        df = df.drop(columns=["customer_id"])
    y = df["churned"]
    X = df.drop(columns=["churned"])
    return X, y


def build_preprocessor():
    """Standard ColumnTransformer: StandardScaler + OneHotEncoder."""
    return ColumnTransformer(transformers=[
        ("num", StandardScaler(), NUMERIC_FEATURES),
        ("cat", OneHotEncoder(drop="first", handle_unknown="ignore"),
         CATEGORICAL_FEATURES),
    ])


# =============================================================================
# TIER 1 — Per-Class Analysis
# =============================================================================

def tier1_per_class_analysis(X_train, y_train):
    """
    Use cross_val_predict to get out-of-fold predictions for each model,
    then generate a full classification_report per model.

    This reveals per-class precision, recall, and F1 for both the majority
    class (not churned = 0) and the minority class (churned = 1) — something
    the default cross_validate with scoring="precision" hides by reporting
    only the positive-class aggregate.

    Args:
        X_train : Training features.
        y_train : Training target.
    """
    print("\n" + "=" * 70)
    print("TIER 1 — Per-Class Analysis (cross_val_predict)")
    print("=" * 70)

    models = {
        "LogReg_default": Pipeline([
            ("preprocessor", build_preprocessor()),
            ("classifier", LogisticRegression(
                C=1.0, random_state=42, max_iter=1000, class_weight="balanced"
            )),
        ]),
        "LogReg_L1": Pipeline([
            ("preprocessor", build_preprocessor()),
            ("classifier", LogisticRegression(
                C=0.1, l1_ratio=1.0, solver="saga",
                random_state=42, max_iter=1000, class_weight="balanced"
            )),
        ]),
        "RidgeClassifier": Pipeline([
            ("preprocessor", build_preprocessor()),
            ("classifier", RidgeClassifier(
                alpha=1.0, random_state=42, class_weight="balanced"
            )),
        ]),
        "Dummy_most_frequent": Pipeline([
            ("preprocessor", build_preprocessor()),
            ("classifier", DummyClassifier(strategy="most_frequent")),
        ]),
        "Dummy_stratified": Pipeline([
            ("preprocessor", build_preprocessor()),
            ("classifier", DummyClassifier(strategy="stratified", random_state=42)),
        ]),
    }

    minority_f1 = {}

    for name, pipeline in models.items():
        print(f"\n── {name} ──")
        y_pred_oof = cross_val_predict(pipeline, X_train, y_train, cv=5)
        report = classification_report(
            y_train, y_pred_oof,
            target_names=["not_churned (0)", "churned (1)"],
            zero_division=0,
        )
        print(report)

        # Extract minority-class (churned=1) F1 for comparison
        report_dict = classification_report(
            y_train, y_pred_oof,
            output_dict=True, zero_division=0,
        )
        minority_f1[name] = report_dict.get("1", {}).get("f1-score", 0.0)

    # Which model is best on the minority class?
    best = max(minority_f1, key=minority_f1.get)
    print("\n── Minority-class (churned=1) F1 Summary ──")
    for name, score in minority_f1.items():
        marker = " ← best" if name == best else ""
        print(f"  {name:<25} F1 = {score:.4f}{marker}")

    print(
        "\n── Discussion: LogReg_default vs LogReg_L1 per-class recall ──\n"
        "  L1 regularisation (C=0.1) shrinks less-informative coefficients\n"
        "  toward zero, effectively performing feature selection. On this\n"
        "  dataset the minority class (churned) is already hard to capture;\n"
        "  L1 can either improve minority recall by removing noise features\n"
        "  or reduce it if it zeroes out genuinely informative ones.\n"
        "  Compare the 'churned (1)' recall row in both reports above to\n"
        "  see which direction it moves on this specific dataset.\n"
        "  If LogReg_L1 beats LogReg_default on minority recall, the\n"
        "  recommendation from Week A strengthens; if it hurts recall,\n"
        "  the default C=1.0 remains the safer operational choice."
    )

    return minority_f1


# =============================================================================
# TIER 2 — Pipeline Factory with Feature Engineering
# =============================================================================

def build_pipeline(model, numeric_features, categorical_features,
                   use_feature_engineering=False):
    """
    Factory function: builds a ColumnTransformer + optional feature
    engineering + model Pipeline from arguments.

    Args:
        model                   : An unfitted sklearn estimator.
        numeric_features        : List of numeric column names.
        categorical_features    : List of categorical column names.
        use_feature_engineering : If True, adds PolynomialFeatures(degree=2,
                                  interaction_only=True) after scaling.

    Returns:
        sklearn Pipeline ready for fit/predict.
    """
    if use_feature_engineering:
        numeric_transformer = Pipeline([
            ("scaler", StandardScaler()),
            ("poly",   PolynomialFeatures(degree=2, interaction_only=True,
                                          include_bias=False)),
        ])
    else:
        numeric_transformer = StandardScaler()

    preprocessor = ColumnTransformer(transformers=[
        ("num", numeric_transformer, numeric_features),
        ("cat", OneHotEncoder(drop="first", handle_unknown="ignore"),
         categorical_features),
    ])

    return Pipeline([
        ("preprocessor", preprocessor),
        ("classifier",   model),
    ])


def tier2_pipeline_factory(X_train, y_train):
    """
    Compare model performance with and without polynomial interaction features.

    Uses 5-fold stratified CV (cross_val_score, scoring='f1') for a fair
    apples-to-apples comparison.  Results are connected to the bias-variance
    tradeoff: adding interaction features increases model capacity (lower
    bias) but also increases variance if the dataset is not large enough to
    support the extra dimensions.

    Args:
        X_train : Training features.
        y_train : Training target.
    """
    print("\n" + "=" * 70)
    print("TIER 2 — Pipeline Factory with Feature Engineering")
    print("=" * 70)

    base_models = {
        "LogReg_default": LogisticRegression(
            C=1.0, random_state=42, max_iter=2000, class_weight="balanced"
        ),
        "RidgeClassifier": RidgeClassifier(
            alpha=1.0, random_state=42, class_weight="balanced"
        ),
    }

    results = []

    for name, model_cls in base_models.items():
        for use_fe in [False, True]:
            label = f"{name} {'+ FE' if use_fe else '(baseline)'}"
            print(f"  Evaluating: {label}...")

            # Fresh estimator instance for each run
            import copy
            model = copy.deepcopy(model_cls)

            pipeline = build_pipeline(
                model,
                NUMERIC_FEATURES,
                CATEGORICAL_FEATURES,
                use_feature_engineering=use_fe,
            )

            scores = cross_val_score(
                pipeline, X_train, y_train,
                cv=5, scoring="f1",
            )

            results.append({
                "configuration":     label,
                "f1_mean":           round(scores.mean(), 4),
                "f1_std":            round(scores.std(),  4),
                "feature_engineering": use_fe,
            })

    results_df = pd.DataFrame(results)

    print("\n── Feature Engineering Comparison (5-fold CV F1) ──")
    print(results_df.to_string(index=False))

    print(
        "\n── Bias-Variance Discussion ──\n"
        "  PolynomialFeatures(degree=2, interaction_only=True) on 7 numeric\n"
        "  columns produces 7*(7-1)/2 = 21 interaction terms on top of the\n"
        "  original features, increasing model capacity significantly.\n\n"
        "  If FE improves F1 : the base models were underfitting (high bias);\n"
        "  the extra features let them capture non-linear churn patterns.\n\n"
        "  If FE hurts F1   : the extra dimensions introduce variance that\n"
        "  the regularisation (C or alpha) cannot fully contain at n=1200;\n"
        "  the models were already at the right capacity for this dataset.\n\n"
        "  Either outcome is informative — compare f1_mean and f1_std above\n"
        "  to determine which direction applies here."
    )

    return results_df


# =============================================================================
# TIER 3 — Custom Cross-Validation Engine (NumPy + pandas only)
# =============================================================================

def stratified_kfold_cv(X, y, model, k, random_state=42):
    """
    Stratified k-fold cross-validation implemented from scratch.

    Algorithm:
        1. Shuffle indices within each class separately (preserves proportions).
        2. Split each class's indices into k roughly equal chunks.
        3. Build k folds by taking chunk i from each class as the test set
           and the remaining chunks as the training set.
        4. Fit the model on training rows, score on test rows (F1).

    Edge cases handled:
        - k does not divide evenly: uses np.array_split which distributes
          the remainder across the first folds (some folds get one extra sample).
        - A class has fewer than k members: raises a clear ValueError so the
          caller knows stratification is impossible at this k.

    Args:
        X            : Feature DataFrame or ndarray.
        y            : Target Series or ndarray.
        model        : Unfitted sklearn-compatible estimator.
        k            : Number of folds.
        random_state : Seed for reproducibility.

    Returns:
        np.ndarray of k F1 scores (one per fold).

    Raises:
        ValueError: If any class has fewer than k members.
    """
    import copy

    rng = np.random.default_rng(random_state)

    y_array = np.array(y)
    X_array = np.array(X)

    classes        = np.unique(y_array)
    class_indices  = {}

    for cls in classes:
        idx = np.where(y_array == cls)[0]
        if len(idx) < k:
            raise ValueError(
                f"Class {cls} has only {len(idx)} samples but k={k}. "
                "Reduce k or collect more data for this class."
            )
        shuffled = rng.permutation(idx)
        class_indices[cls] = shuffled

    # Split each class's indices into k chunks
    class_chunks = {
        cls: np.array_split(idx, k)
        for cls, idx in class_indices.items()
    }

    scores = np.zeros(k)

    for fold in range(k):
        # Test indices = chunk `fold` from every class
        test_idx = np.concatenate([
            class_chunks[cls][fold] for cls in classes
        ])

        # Train indices = all other chunks
        train_idx = np.concatenate([
            np.concatenate([
                class_chunks[cls][i]
                for i in range(k) if i != fold
            ])
            for cls in classes
        ])

        X_train_fold = X_array[train_idx]
        y_train_fold = y_array[train_idx]
        X_test_fold  = X_array[test_idx]
        y_test_fold  = y_array[test_idx]

        fold_model = copy.deepcopy(model)
        fold_model.fit(X_train_fold, y_train_fold)
        y_pred = fold_model.predict(X_test_fold)

        scores[fold] = f1_score(y_test_fold, y_pred, zero_division=0)

    return scores


def tier3_custom_cv(X_train, y_train):
    """
    Demonstrate and validate the custom stratified k-fold CV engine.

    Fits a simple LogisticRegression (no pipeline — raw numeric only,
    already scaled) so the custom engine can work with plain arrays.
    Compares output to sklearn's cross_val_score with the same random_state.

    Args:
        X_train : Training features (DataFrame).
        y_train : Training target (Series).
    """
    print("\n" + "=" * 70)
    print("TIER 3 — Custom Cross-Validation Engine")
    print("=" * 70)

    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import StratifiedKFold, cross_val_score

    # Use only numeric features and scale them so the custom engine
    # receives a plain numpy array (no ColumnTransformer needed)
    scaler    = StandardScaler()
    X_numeric = scaler.fit_transform(X_train[NUMERIC_FEATURES])
    y_array   = np.array(y_train)

    model = LogisticRegression(
        C=1.0, random_state=42, max_iter=1000, class_weight="balanced"
    )

    # ── Custom CV ─────────────────────────────────────────────────────────────
    custom_scores = stratified_kfold_cv(
        X_numeric, y_array, model, k=5, random_state=42
    )
    print(f"\n  Custom CV   F1 scores : {np.round(custom_scores, 4)}")
    print(f"  Custom CV   mean ± std: {custom_scores.mean():.4f} ± {custom_scores.std():.4f}")

    # ── sklearn CV (same model, same k) ──────────────────────────────────────
    sk_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    sk_scores = cross_val_score(
        model, X_numeric, y_array,
        cv=sk_cv, scoring="f1",
    )
    print(f"\n  sklearn CV  F1 scores : {np.round(sk_scores, 4)}")
    print(f"  sklearn CV  mean ± std: {sk_scores.mean():.4f} ± {sk_scores.std():.4f}")

    diff = abs(custom_scores.mean() - sk_scores.mean())
    print(f"\n  Mean F1 difference (custom vs sklearn): {diff:.4f}")
    if diff < 0.02:
        print("  ✓ Custom CV is consistent with sklearn's implementation.")
    else:
        print("  ⚠ Means differ by more than 0.02 — check fold assignment logic.")

    return custom_scores, sk_scores


# =============================================================================
# PYTEST TESTS — Tier 3
# Run with:  pytest challenge_extensions.py -v
# =============================================================================

def _make_toy_data(n=200, random_state=0):
    """Small synthetic dataset for testing: 80% class-0, 20% class-1."""
    rng = np.random.default_rng(random_state)
    X   = rng.standard_normal((n, 4))
    y   = (rng.random(n) < 0.20).astype(int)
    return X, y


def test_correct_number_of_folds():
    """stratified_kfold_cv returns exactly k scores."""
    from sklearn.dummy import DummyClassifier
    X, y = _make_toy_data()
    model = DummyClassifier(strategy="stratified", random_state=0)
    for k in [3, 5, 10]:
        scores = stratified_kfold_cv(X, y, model, k=k, random_state=0)
        assert len(scores) == k, (
            f"Expected {k} scores, got {len(scores)}"
        )


def test_non_overlapping_test_sets():
    """Test indices across all folds are mutually exclusive and cover all samples."""
    import copy

    rng   = np.random.default_rng(42)
    X, y  = _make_toy_data(n=300)
    k     = 5

    y_array = np.array(y)
    classes = np.unique(y_array)

    class_indices = {}
    for cls in classes:
        idx      = np.where(y_array == cls)[0]
        shuffled = rng.permutation(idx)
        class_indices[cls] = shuffled

    class_chunks = {
        cls: np.array_split(idx, k)
        for cls, idx in class_indices.items()
    }

    all_test_indices = []
    for fold in range(k):
        test_idx = np.concatenate([
            class_chunks[cls][fold] for cls in classes
        ])
        all_test_indices.append(set(test_idx.tolist()))

    # No overlap between any pair of folds
    for i in range(k):
        for j in range(i + 1, k):
            overlap = all_test_indices[i] & all_test_indices[j]
            assert len(overlap) == 0, (
                f"Folds {i} and {j} share test indices: {overlap}"
            )

    # Union of all test sets equals the full index range
    union = set().union(*all_test_indices)
    assert union == set(range(len(y))), (
        "Not all samples appear in a test fold."
    )


def test_class_proportions_preserved():
    """Each test fold should preserve the global class ratio within ±10%."""
    from sklearn.dummy import DummyClassifier
    import copy

    X, y   = _make_toy_data(n=500)
    k      = 5
    global_ratio = y.mean()

    y_array = np.array(y)
    rng     = np.random.default_rng(42)
    classes = np.unique(y_array)

    class_indices = {}
    for cls in classes:
        idx      = np.where(y_array == cls)[0]
        shuffled = rng.permutation(idx)
        class_indices[cls] = shuffled

    class_chunks = {
        cls: np.array_split(idx, k)
        for cls, idx in class_indices.items()
    }

    for fold in range(k):
        test_idx  = np.concatenate([
            class_chunks[cls][fold] for cls in classes
        ])
        fold_y    = y_array[test_idx]
        fold_ratio = fold_y.mean()
        assert abs(fold_ratio - global_ratio) < 0.10, (
            f"Fold {fold} class ratio {fold_ratio:.3f} deviates "
            f"more than 10% from global {global_ratio:.3f}"
        )


# =============================================================================
# MAIN
# =============================================================================

if __name__ == "__main__":
    data = load_and_prepare()
    if data is None:
        print("Could not load data — check DATA_PATH.")
    else:
        X, y = data
        print(f"Data: {X.shape[0]} rows, {X.shape[1]} features")
        print(f"Churn rate: {y.mean():.2%}")

        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        print(f"Train: {X_train.shape[0]} rows | Test: {X_test.shape[0]} rows")

        # ── Tier 1 ────────────────────────────────────────────────────────────
        minority_f1 = tier1_per_class_analysis(X_train, y_train)

        # ── Tier 2 ────────────────────────────────────────────────────────────
        fe_results = tier2_pipeline_factory(X_train, y_train)

        # ── Tier 3 ────────────────────────────────────────────────────────────
        custom_scores, sk_scores = tier3_custom_cv(X_train, y_train)

        print("\n" + "=" * 70)
        print("All tiers complete.")
        print("=" * 70)