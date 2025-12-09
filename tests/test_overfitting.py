"""Tests for overfitting prevention - CRITICAL for AutoML.

AutoML has UNIQUE overfitting risks:
- Selection bias from trying many models
- Simple CV leaks test information during search
- Auto-generated features may not generalize

These tests ensure AutoML doesn't overfit.
"""

import pytest
import numpy as np
from sklearn.datasets import load_iris, load_breast_cancer, make_classification
from sklearn.model_selection import train_test_split, KFold, cross_val_score
from collections import Counter
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.automl.core import AutoML


class TestNestedCrossValidation:
    """Test nested CV for unbiased evaluation."""

    @pytest.fixture
    def classification_data(self):
        """Load classification data."""
        data = load_breast_cancer()
        return data.data, data.target

    def test_nested_cv_unbiased(self, classification_data):
        """AutoML must give unbiased estimates with nested CV."""
        X, y = classification_data
        outer_cv = KFold(n_splits=5, shuffle=True, random_state=42)
        outer_scores = []

        for train_idx, test_idx in outer_cv.split(X):
            X_train, X_test = X[train_idx], X[test_idx]
            y_train, y_test = y[train_idx], y[test_idx]

            # AutoML searches on train only (uses internal CV)
            automl = AutoML(
                task='classification',
                time_budget=30,
                random_state=42
            )
            automl.fit(X_train, y_train)

            # Evaluate on held-out test fold
            score = automl.score(X_test, y_test)
            outer_scores.append(score)

        # Variance should be reasonable (not too high)
        assert np.std(outer_scores) < 0.10, \
            f"High variance in nested CV: std={np.std(outer_scores):.3f}"

        # Mean should be reasonable
        assert np.mean(outer_scores) > 0.85, \
            f"Low nested CV score: mean={np.mean(outer_scores):.3f}"


class TestHoldoutValidation:
    """Test holdout set validation for overfitting detection."""

    @pytest.fixture
    def classification_data(self):
        """Load and split data with holdout."""
        data = load_breast_cancer()
        X, y = data.data, data.target
        # Split into train and holdout
        X_train, X_holdout, y_train, y_holdout = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        return X_train, X_holdout, y_train, y_holdout

    def test_not_overfitting(self, classification_data):
        """AutoML should not overfit: train/test gap < 10%."""
        X_train, X_holdout, y_train, y_holdout = classification_data

        automl = AutoML(
            task='classification',
            time_budget=60,
            random_state=42
        )
        automl.fit(X_train, y_train)

        train_score = automl.score(X_train, y_train)
        test_score = automl.score(X_holdout, y_holdout)
        gap = train_score - test_score

        assert gap < 0.10, \
            f"AutoML overfitting: train={train_score:.3f}, test={test_score:.3f}, gap={gap:.3f}"

    def test_holdout_performance_reasonable(self, classification_data):
        """Holdout performance should be reasonable."""
        X_train, X_holdout, y_train, y_holdout = classification_data

        automl = AutoML(
            task='classification',
            time_budget=60,
            random_state=42
        )
        automl.fit(X_train, y_train)
        test_score = automl.score(X_holdout, y_holdout)

        assert test_score > 0.85, \
            f"Poor holdout performance: {test_score:.3f}"


class TestModelSelectionStability:
    """Test stability of model selection across seeds."""

    @pytest.fixture
    def classification_data(self):
        """Load classification data."""
        data = load_iris()
        return data.data, data.target

    def test_model_selection_stability(self, classification_data):
        """Best model should be stable across different seeds."""
        X, y = classification_data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

        best_models = []
        for seed in [42, 123, 456]:
            automl = AutoML(
                task='classification',
                time_budget=30,
                random_state=seed
            )
            automl.fit(X_train, y_train)
            best_models.append(automl.best_model_name_)

        # Most frequent model should appear at least twice
        counter = Counter(best_models)
        most_common_count = counter.most_common(1)[0][1]

        assert most_common_count >= 2, \
            f"Model selection unstable: {best_models}"

    def test_score_stability(self, classification_data):
        """Scores should be stable across seeds."""
        X, y = classification_data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

        scores = []
        for seed in [42, 123, 456, 789, 2024]:
            automl = AutoML(
                task='classification',
                time_budget=30,
                random_state=seed
            )
            automl.fit(X_train, y_train)
            scores.append(automl.score(X_test, y_test))

        # Scores should have low variance
        assert np.std(scores) < 0.08, \
            f"High variance across seeds: std={np.std(scores):.3f}, scores={scores}"


class TestFeatureEngineeringStability:
    """Test that generated features are consistent and don't cause overfitting."""

    @pytest.fixture
    def simple_data(self):
        """Create simple classification data."""
        X, y = make_classification(
            n_samples=200,
            n_features=10,
            n_informative=5,
            n_redundant=2,
            random_state=42
        )
        return X, y

    def test_feature_stability(self, simple_data):
        """Generated features should be consistent across runs."""
        X, y = simple_data

        automl1 = AutoML(
            task='classification',
            time_budget=30,
            random_state=42,
            feature_engineering=True
        )
        automl1.fit(X, y)

        automl2 = AutoML(
            task='classification',
            time_budget=30,
            random_state=42,
            feature_engineering=True
        )
        automl2.fit(X, y)

        # Features should be the same
        if hasattr(automl1, 'feature_engineer_'):
            names1 = automl1.feature_engineer_.get_feature_names()
            names2 = automl2.feature_engineer_.get_feature_names()
            assert names1 == names2

    def test_engineered_features_generalize(self, simple_data):
        """Engineered features should not cause overfitting."""
        X, y = simple_data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

        # With feature engineering
        automl_fe = AutoML(
            task='classification',
            time_budget=60,
            random_state=42,
            feature_engineering=True
        )
        automl_fe.fit(X_train, y_train)
        train_score_fe = automl_fe.score(X_train, y_train)
        test_score_fe = automl_fe.score(X_test, y_test)
        gap_fe = train_score_fe - test_score_fe

        # Gap should not be too large
        assert gap_fe < 0.15, \
            f"Feature engineering causes overfitting: gap={gap_fe:.3f}"


class TestCrossValidationIntegrity:
    """Test that internal CV is done correctly."""

    @pytest.fixture
    def classification_data(self):
        """Load classification data."""
        data = load_breast_cancer()
        return data.data, data.target

    def test_cv_scores_reasonable(self, classification_data):
        """Internal CV scores should be reasonable."""
        X, y = classification_data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

        automl = AutoML(
            task='classification',
            time_budget=60,
            random_state=42
        )
        automl.fit(X_train, y_train)

        # Internal CV score vs actual test score should be close
        internal_score = automl.best_score_
        actual_score = automl.score(X_test, y_test)

        diff = abs(internal_score - actual_score)
        assert diff < 0.10, \
            f"Large gap between CV and test: CV={internal_score:.3f}, test={actual_score:.3f}"

    def test_cv_not_leaking(self, classification_data):
        """CV should not leak test information."""
        X, y = classification_data

        # Fit on subset
        X_train, X_holdout, y_train, y_holdout = train_test_split(
            X, y, test_size=0.3, random_state=42
        )

        automl = AutoML(
            task='classification',
            time_budget=60,
            random_state=42
        )
        automl.fit(X_train, y_train)

        # Performance on holdout should not be inflated
        holdout_score = automl.score(X_holdout, y_holdout)
        cv_score = automl.best_score_

        # Holdout should be similar or slightly lower than CV
        assert holdout_score > cv_score - 0.15, \
            f"Holdout much worse than CV (possible leak): holdout={holdout_score:.3f}, CV={cv_score:.3f}"


class TestRegularization:
    """Test that regularization prevents overfitting."""

    @pytest.fixture
    def noisy_data(self):
        """Create noisy classification data."""
        X, y = make_classification(
            n_samples=100,
            n_features=50,  # Many features
            n_informative=5,
            n_redundant=10,
            n_clusters_per_class=1,
            flip_y=0.1,  # 10% label noise
            random_state=42
        )
        return X, y

    def test_handles_noisy_data(self, noisy_data):
        """AutoML should handle noisy data without severe overfitting."""
        X, y = noisy_data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

        automl = AutoML(
            task='classification',
            time_budget=60,
            random_state=42
        )
        automl.fit(X_train, y_train)

        train_score = automl.score(X_train, y_train)
        test_score = automl.score(X_test, y_test)
        gap = train_score - test_score

        # Even with noisy data, gap should be manageable
        assert gap < 0.20, \
            f"Severe overfitting on noisy data: gap={gap:.3f}"

    def test_handles_high_dimensional_data(self):
        """AutoML should handle high-dimensional data."""
        X, y = make_classification(
            n_samples=100,
            n_features=100,  # More features than samples
            n_informative=10,
            n_redundant=20,
            random_state=42
        )
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

        automl = AutoML(
            task='classification',
            time_budget=60,
            random_state=42
        )
        automl.fit(X_train, y_train)

        train_score = automl.score(X_train, y_train)
        test_score = automl.score(X_test, y_test)
        gap = train_score - test_score

        # Should not massively overfit
        assert gap < 0.30, \
            f"Massive overfitting on high-dim data: gap={gap:.3f}"
