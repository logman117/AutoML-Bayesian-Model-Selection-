"""AutoML Library Demo and Benchmark.

Demonstrates the AutoML library on multiple benchmark datasets.
"""

import time
import warnings
import numpy as np
import pandas as pd
from sklearn.datasets import (
    load_iris, load_breast_cancer, load_wine,
    fetch_california_housing, make_classification, make_regression
)
from sklearn.model_selection import train_test_split, KFold
from sklearn.metrics import (
    accuracy_score, f1_score, roc_auc_score,
    mean_squared_error, r2_score
)
import sys
import os

# Add src to path
sys.path.insert(0, os.path.dirname(__file__))

from src.automl.core import AutoML
from src.automl.ensemble import AutoEnsemble
from src.features.engineering import AutoFeatureEngineer

warnings.filterwarnings('ignore')


def print_header(title: str):
    """Print formatted header."""
    print("\n" + "=" * 60)
    print(f"  {title}")
    print("=" * 60)


def print_results(results: dict):
    """Print formatted results table."""
    print("\n" + "-" * 50)
    for key, value in results.items():
        if isinstance(value, float):
            print(f"  {key}: {value:.4f}")
        else:
            print(f"  {key}: {value}")
    print("-" * 50)


def benchmark_classification():
    """Benchmark AutoML on classification datasets."""
    print_header("CLASSIFICATION BENCHMARKS")

    datasets = [
        ("Iris", load_iris()),
        ("Breast Cancer", load_breast_cancer()),
        ("Wine", load_wine()),
    ]

    results_list = []

    for name, data in datasets:
        print(f"\n>>> Dataset: {name}")
        print(f"    Samples: {data.data.shape[0]}, Features: {data.data.shape[1]}")

        X, y = data.data, data.target
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

        # Run AutoML
        start_time = time.time()
        automl = AutoML(
            task='classification',
            time_budget=60,  # 1 minute per dataset
            n_trials=30,
            metric='accuracy',
            random_state=42,
            verbose=False
        )
        automl.fit(X_train, y_train)
        elapsed = time.time() - start_time

        # Evaluate
        train_score = automl.score(X_train, y_train)
        test_score = automl.score(X_test, y_test)
        y_pred = automl.predict(X_test)
        f1 = f1_score(y_test, y_pred, average='weighted')

        results = {
            "Dataset": name,
            "Best Model": automl.best_model_name_,
            "CV Score": automl.best_score_,
            "Train Accuracy": train_score,
            "Test Accuracy": test_score,
            "Train-Test Gap": train_score - test_score,
            "F1 Score": f1,
            "Time (s)": elapsed,
            "Trials": len(automl.trials_history_)
        }
        results_list.append(results)
        print_results(results)

        # Check for overfitting
        gap = train_score - test_score
        if gap > 0.10:
            print(f"    WARNING: Potential overfitting (gap={gap:.3f})")
        else:
            print(f"    OK: No significant overfitting")

    return results_list


def benchmark_regression():
    """Benchmark AutoML on regression datasets."""
    print_header("REGRESSION BENCHMARKS")

    # California housing
    print("\n>>> Dataset: California Housing")
    housing = fetch_california_housing()
    X, y = housing.data[:5000], housing.target[:5000]  # Subset for speed
    print(f"    Samples: {X.shape[0]}, Features: {X.shape[1]}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    start_time = time.time()
    automl = AutoML(
        task='regression',
        time_budget=60,
        n_trials=30,
        metric='rmse',
        random_state=42,
        verbose=False
    )
    automl.fit(X_train, y_train)
    elapsed = time.time() - start_time

    y_pred_train = automl.predict(X_train)
    y_pred_test = automl.predict(X_test)

    train_rmse = np.sqrt(mean_squared_error(y_train, y_pred_train))
    test_rmse = np.sqrt(mean_squared_error(y_test, y_pred_test))
    train_r2 = r2_score(y_train, y_pred_train)
    test_r2 = r2_score(y_test, y_pred_test)

    results = {
        "Dataset": "California Housing",
        "Best Model": automl.best_model_name_,
        "CV Score": automl.best_score_,
        "Train RMSE": train_rmse,
        "Test RMSE": test_rmse,
        "Train R2": train_r2,
        "Test R2": test_r2,
        "Time (s)": elapsed,
        "Trials": len(automl.trials_history_)
    }
    print_results(results)

    return [results]


def demo_feature_engineering():
    """Demonstrate feature engineering."""
    print_header("FEATURE ENGINEERING DEMO")

    # Create sample data
    np.random.seed(42)
    X = np.random.randn(200, 5)
    y = (X[:, 0] * X[:, 1] + X[:, 2]**2 > 0).astype(int)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    print(f"\nOriginal features: {X_train.shape[1]}")

    # Feature engineering
    engineer = AutoFeatureEngineer(
        include_interactions=True,
        max_interaction_features=20,
        n_jobs=-1
    )
    X_train_fe = engineer.fit_transform(X_train)
    X_test_fe = engineer.transform(X_test)

    print(f"Engineered features: {X_train_fe.shape[1]}")

    # Compare with and without feature engineering
    automl_plain = AutoML(
        task='classification',
        time_budget=30,
        n_trials=20,
        random_state=42,
        verbose=False
    )
    automl_plain.fit(X_train, y_train)
    plain_score = automl_plain.score(X_test, y_test)

    automl_fe = AutoML(
        task='classification',
        time_budget=30,
        n_trials=20,
        random_state=42,
        feature_engineering=True,
        verbose=False
    )
    automl_fe.fit(X_train, y_train)
    fe_score = automl_fe.score(X_test, y_test)

    print(f"\nWithout feature engineering: {plain_score:.4f}")
    print(f"With feature engineering:    {fe_score:.4f}")


def demo_ensemble():
    """Demonstrate ensemble methods."""
    print_header("ENSEMBLE METHODS DEMO")

    # Load data
    data = load_breast_cancer()
    X, y = data.data, data.target
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Train AutoML to get top models
    print("\nTraining AutoML to find base models...")
    automl = AutoML(
        task='classification',
        time_budget=60,
        n_trials=30,
        random_state=42,
        verbose=False
    )
    automl.fit(X_train, y_train)

    print(f"\nTop models found:")
    for name, model, score in automl.top_models_[:3]:
        print(f"  - {name}: {score:.4f}")

    # Create ensemble
    base_models = [(name, model) for name, model, score in automl.top_models_[:3]]

    print("\n>>> Voting Ensemble")
    ensemble_voting = AutoEnsemble(
        base_models=base_models,
        method='voting',
        voting='soft'
    )
    ensemble_voting.fit(X_train, y_train)
    voting_score = ensemble_voting.score(X_test, y_test)
    print(f"    Test Accuracy: {voting_score:.4f}")

    print("\n>>> Stacking Ensemble")
    ensemble_stacking = AutoEnsemble(
        base_models=base_models,
        method='stacking'
    )
    ensemble_stacking.fit(X_train, y_train)
    stacking_score = ensemble_stacking.score(X_test, y_test)
    print(f"    Test Accuracy: {stacking_score:.4f}")

    print(f"\n>>> Comparison")
    print(f"    Best Single Model: {automl.score(X_test, y_test):.4f}")
    print(f"    Voting Ensemble:   {voting_score:.4f}")
    print(f"    Stacking Ensemble: {stacking_score:.4f}")


def nested_cv_evaluation():
    """Demonstrate nested cross-validation for unbiased evaluation."""
    print_header("NESTED CROSS-VALIDATION")

    data = load_breast_cancer()
    X, y = data.data, data.target

    print("\nRunning nested CV (5 outer folds)...")
    print("This provides an unbiased estimate of AutoML performance.\n")

    outer_cv = KFold(n_splits=5, shuffle=True, random_state=42)
    outer_scores = []

    for fold, (train_idx, test_idx) in enumerate(outer_cv.split(X), 1):
        X_train, X_test = X[train_idx], X[test_idx]
        y_train, y_test = y[train_idx], y[test_idx]

        # AutoML searches on train only
        automl = AutoML(
            task='classification',
            time_budget=30,
            n_trials=20,
            random_state=42,
            verbose=False
        )
        automl.fit(X_train, y_train)

        # Evaluate on held-out test fold
        score = automl.score(X_test, y_test)
        outer_scores.append(score)
        print(f"  Fold {fold}: {score:.4f} (Best: {automl.best_model_name_})")

    print(f"\n  Mean:     {np.mean(outer_scores):.4f}")
    print(f"  Std:      {np.std(outer_scores):.4f}")
    print(f"  Min:      {np.min(outer_scores):.4f}")
    print(f"  Max:      {np.max(outer_scores):.4f}")

    if np.std(outer_scores) < 0.05:
        print("\n  OK: Low variance indicates stable model selection")
    else:
        print(f"\n  NOTE: Moderate variance ({np.std(outer_scores):.3f})")


def main():
    """Run all demos and benchmarks."""
    print("\n" + "=" * 60)
    print("         AUTOML LIBRARY - DEMO AND BENCHMARK")
    print("=" * 60)
    print("\nThis demo showcases:")
    print("  1. Automated model search with Bayesian optimization")
    print("  2. Classification and regression benchmarks")
    print("  3. Feature engineering capabilities")
    print("  4. Ensemble methods (voting, stacking)")
    print("  5. Nested cross-validation for unbiased evaluation")

    # Run benchmarks
    classification_results = benchmark_classification()
    regression_results = benchmark_regression()

    # Run demos
    demo_feature_engineering()
    demo_ensemble()
    nested_cv_evaluation()

    # Summary
    print_header("BENCHMARK SUMMARY")

    print("\nClassification Results:")
    print("-" * 70)
    print(f"{'Dataset':<20} {'Model':<20} {'Test Acc':<10} {'Gap':<10}")
    print("-" * 70)
    for r in classification_results:
        print(f"{r['Dataset']:<20} {r['Best Model']:<20} {r['Test Accuracy']:.4f}    {r['Train-Test Gap']:.4f}")

    print("\nRegression Results:")
    print("-" * 70)
    print(f"{'Dataset':<20} {'Model':<20} {'Test R2':<10} {'Test RMSE':<10}")
    print("-" * 70)
    for r in regression_results:
        print(f"{r['Dataset']:<20} {r['Best Model']:<20} {r['Test R2']:.4f}    {r['Test RMSE']:.4f}")

    print("\n" + "=" * 60)
    print("         DEMO COMPLETE")
    print("=" * 60)


if __name__ == "__main__":
    main()
