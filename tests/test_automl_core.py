"""Tests for core AutoML class - TDD: Write tests FIRST."""

import pytest
import numpy as np
from sklearn.datasets import load_iris, load_breast_cancer, make_regression
from sklearn.model_selection import train_test_split
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.automl.core import AutoML


class TestAutoMLInitialization:
    """Test AutoML initialization and configuration."""

    def test_init_classification(self):
        """AutoML should initialize for classification task."""
        automl = AutoML(task='classification')
        assert automl.task == 'classification'
        assert automl.metric in ['accuracy', 'f1', 'roc_auc']

    def test_init_regression(self):
        """AutoML should initialize for regression task."""
        automl = AutoML(task='regression')
        assert automl.task == 'regression'
        assert automl.metric in ['rmse', 'mse', 'mae', 'r2']

    def test_init_with_custom_metric(self):
        """AutoML should accept custom metric."""
        automl = AutoML(task='classification', metric='roc_auc')
        assert automl.metric == 'roc_auc'

    def test_init_with_time_budget(self):
        """AutoML should accept time budget."""
        automl = AutoML(task='classification', time_budget=600)
        assert automl.time_budget == 600

    def test_init_with_n_jobs(self):
        """AutoML should accept n_jobs for parallelization."""
        automl = AutoML(task='classification', n_jobs=8)
        assert automl.n_jobs == 8

    def test_init_default_random_state(self):
        """AutoML should have reproducible random state."""
        automl = AutoML(task='classification', random_state=42)
        assert automl.random_state == 42

    def test_init_invalid_task_raises(self):
        """AutoML should raise error for invalid task."""
        with pytest.raises(ValueError):
            AutoML(task='invalid_task')


class TestAutoMLFit:
    """Test AutoML fit functionality."""

    @pytest.fixture
    def iris_data(self):
        """Load iris dataset for testing."""
        data = load_iris()
        X_train, X_test, y_train, y_test = train_test_split(
            data.data, data.target, test_size=0.2, random_state=42
        )
        return X_train, X_test, y_train, y_test

    @pytest.fixture
    def breast_cancer_data(self):
        """Load breast cancer dataset for testing."""
        data = load_breast_cancer()
        X_train, X_test, y_train, y_test = train_test_split(
            data.data, data.target, test_size=0.2, random_state=42
        )
        return X_train, X_test, y_train, y_test

    @pytest.fixture
    def regression_data(self):
        """Create regression dataset for testing."""
        X, y = make_regression(n_samples=200, n_features=10, noise=0.1, random_state=42)
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        return X_train, X_test, y_train, y_test

    def test_fit_returns_self(self, iris_data):
        """Fit should return self for method chaining."""
        X_train, X_test, y_train, y_test = iris_data
        automl = AutoML(task='classification', time_budget=30, random_state=42)
        result = automl.fit(X_train, y_train)
        assert result is automl

    def test_fit_sets_best_model(self, iris_data):
        """Fit should set best_model_ attribute."""
        X_train, X_test, y_train, y_test = iris_data
        automl = AutoML(task='classification', time_budget=30, random_state=42)
        automl.fit(X_train, y_train)
        assert hasattr(automl, 'best_model_')
        assert automl.best_model_ is not None

    def test_fit_sets_best_score(self, iris_data):
        """Fit should set best_score_ attribute."""
        X_train, X_test, y_train, y_test = iris_data
        automl = AutoML(task='classification', time_budget=30, random_state=42)
        automl.fit(X_train, y_train)
        assert hasattr(automl, 'best_score_')
        assert 0 <= automl.best_score_ <= 1

    def test_fit_sets_best_params(self, iris_data):
        """Fit should set best_params_ attribute."""
        X_train, X_test, y_train, y_test = iris_data
        automl = AutoML(task='classification', time_budget=30, random_state=42)
        automl.fit(X_train, y_train)
        assert hasattr(automl, 'best_params_')
        assert isinstance(automl.best_params_, dict)

    def test_fit_sets_best_model_name(self, iris_data):
        """Fit should set best_model_name_ attribute."""
        X_train, X_test, y_train, y_test = iris_data
        automl = AutoML(task='classification', time_budget=30, random_state=42)
        automl.fit(X_train, y_train)
        assert hasattr(automl, 'best_model_name_')
        assert isinstance(automl.best_model_name_, str)

    def test_fit_classification_binary(self, breast_cancer_data):
        """Fit should work for binary classification."""
        X_train, X_test, y_train, y_test = breast_cancer_data
        automl = AutoML(task='classification', time_budget=30, random_state=42)
        automl.fit(X_train, y_train)
        assert automl.best_score_ > 0.8  # Should be reasonable on breast cancer

    def test_fit_classification_multiclass(self, iris_data):
        """Fit should work for multiclass classification."""
        X_train, X_test, y_train, y_test = iris_data
        automl = AutoML(task='classification', time_budget=30, random_state=42)
        automl.fit(X_train, y_train)
        assert automl.best_score_ > 0.8  # Should be good on iris

    def test_fit_regression(self, regression_data):
        """Fit should work for regression."""
        X_train, X_test, y_train, y_test = regression_data
        automl = AutoML(task='regression', time_budget=30, random_state=42)
        automl.fit(X_train, y_train)
        assert hasattr(automl, 'best_model_')

    def test_fit_with_validation_data(self, iris_data):
        """Fit should accept validation data."""
        X_train, X_test, y_train, y_test = iris_data
        automl = AutoML(task='classification', time_budget=30, random_state=42)
        automl.fit(X_train, y_train, X_val=X_test, y_val=y_test)
        assert automl.best_model_ is not None

    def test_fit_stores_top_models(self, iris_data):
        """Fit should store top performing models."""
        X_train, X_test, y_train, y_test = iris_data
        automl = AutoML(task='classification', time_budget=60, random_state=42)
        automl.fit(X_train, y_train)
        assert hasattr(automl, 'top_models_')
        assert len(automl.top_models_) >= 1


class TestAutoMLPredict:
    """Test AutoML prediction functionality."""

    @pytest.fixture
    def fitted_classifier(self):
        """Return a fitted classifier."""
        data = load_iris()
        X_train, X_test, y_train, y_test = train_test_split(
            data.data, data.target, test_size=0.2, random_state=42
        )
        automl = AutoML(task='classification', time_budget=30, random_state=42)
        automl.fit(X_train, y_train)
        return automl, X_test, y_test

    @pytest.fixture
    def fitted_regressor(self):
        """Return a fitted regressor."""
        X, y = make_regression(n_samples=200, n_features=10, noise=0.1, random_state=42)
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        automl = AutoML(task='regression', time_budget=30, random_state=42)
        automl.fit(X_train, y_train)
        return automl, X_test, y_test

    def test_predict_returns_array(self, fitted_classifier):
        """Predict should return numpy array."""
        automl, X_test, y_test = fitted_classifier
        predictions = automl.predict(X_test)
        assert isinstance(predictions, np.ndarray)

    def test_predict_correct_shape(self, fitted_classifier):
        """Predict should return correct shape."""
        automl, X_test, y_test = fitted_classifier
        predictions = automl.predict(X_test)
        assert predictions.shape == (len(X_test),)

    def test_predict_valid_classes(self, fitted_classifier):
        """Predictions should be valid class labels."""
        automl, X_test, y_test = fitted_classifier
        predictions = automl.predict(X_test)
        assert set(predictions).issubset({0, 1, 2})

    def test_predict_without_fit_raises(self):
        """Predict without fit should raise error."""
        automl = AutoML(task='classification')
        X = np.random.randn(10, 5)
        with pytest.raises(Exception):  # NotFittedError or similar
            automl.predict(X)

    def test_predict_proba_returns_2d(self, fitted_classifier):
        """predict_proba should return 2D array."""
        automl, X_test, y_test = fitted_classifier
        proba = automl.predict_proba(X_test)
        assert proba.ndim == 2

    def test_predict_proba_sums_to_one(self, fitted_classifier):
        """Probabilities should sum to 1."""
        automl, X_test, y_test = fitted_classifier
        proba = automl.predict_proba(X_test)
        assert np.allclose(proba.sum(axis=1), 1.0)

    def test_predict_regression(self, fitted_regressor):
        """Regression prediction should work."""
        automl, X_test, y_test = fitted_regressor
        predictions = automl.predict(X_test)
        assert isinstance(predictions, np.ndarray)
        assert predictions.shape == (len(X_test),)


class TestAutoMLScore:
    """Test AutoML scoring functionality."""

    @pytest.fixture
    def classifier_data(self):
        """Load data and fit classifier."""
        data = load_iris()
        X_train, X_test, y_train, y_test = train_test_split(
            data.data, data.target, test_size=0.2, random_state=42
        )
        automl = AutoML(task='classification', time_budget=30, random_state=42)
        automl.fit(X_train, y_train)
        return automl, X_train, X_test, y_train, y_test

    def test_score_returns_float(self, classifier_data):
        """Score should return float."""
        automl, X_train, X_test, y_train, y_test = classifier_data
        score = automl.score(X_test, y_test)
        assert isinstance(score, float)

    def test_score_in_valid_range(self, classifier_data):
        """Score should be in valid range."""
        automl, X_train, X_test, y_train, y_test = classifier_data
        score = automl.score(X_test, y_test)
        assert 0 <= score <= 1

    def test_score_is_reasonable(self, classifier_data):
        """Score should be reasonable for easy dataset."""
        automl, X_train, X_test, y_train, y_test = classifier_data
        score = automl.score(X_test, y_test)
        assert score > 0.7  # Should be good on iris


class TestAutoMLTrialsHistory:
    """Test AutoML trials history tracking."""

    @pytest.fixture
    def fitted_automl(self):
        """Return fitted AutoML with history."""
        data = load_iris()
        X_train, X_test, y_train, y_test = train_test_split(
            data.data, data.target, test_size=0.2, random_state=42
        )
        automl = AutoML(task='classification', time_budget=60, random_state=42)
        automl.fit(X_train, y_train)
        return automl

    def test_has_trials_history(self, fitted_automl):
        """AutoML should track trials history."""
        assert hasattr(fitted_automl, 'trials_history_')

    def test_trials_history_not_empty(self, fitted_automl):
        """Trials history should not be empty."""
        assert len(fitted_automl.trials_history_) > 0

    def test_trials_history_contains_scores(self, fitted_automl):
        """Trials history should contain scores."""
        for trial in fitted_automl.trials_history_:
            assert 'score' in trial or 'value' in trial


class TestAutoMLReproducibility:
    """Test AutoML reproducibility with random state."""

    def test_same_seed_same_results(self):
        """Same random state should give same results."""
        data = load_iris()
        X, y = data.data, data.target

        automl1 = AutoML(task='classification', time_budget=30, random_state=42)
        automl1.fit(X, y)

        automl2 = AutoML(task='classification', time_budget=30, random_state=42)
        automl2.fit(X, y)

        assert automl1.best_model_name_ == automl2.best_model_name_
        assert abs(automl1.best_score_ - automl2.best_score_) < 0.01

    def test_different_seed_different_search(self):
        """Different random state may give different search path."""
        data = load_iris()
        X, y = data.data, data.target

        automl1 = AutoML(task='classification', time_budget=30, random_state=42)
        automl1.fit(X, y)

        automl2 = AutoML(task='classification', time_budget=30, random_state=123)
        automl2.fit(X, y)

        # Both should find good solutions
        assert automl1.best_score_ > 0.8
        assert automl2.best_score_ > 0.8
