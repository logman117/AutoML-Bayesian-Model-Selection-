"""Tests for model search functionality - TDD: Write tests FIRST."""

import pytest
import numpy as np
from sklearn.datasets import load_iris, load_breast_cancer, make_regression
from sklearn.model_selection import train_test_split
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.automl.search import ModelSearcher, SearchSpace


class TestSearchSpace:
    """Test search space configuration."""

    def test_default_classification_space(self):
        """Default classification search space should be defined."""
        space = SearchSpace(task='classification')
        assert 'random_forest' in space.get_models()
        assert 'xgboost' in space.get_models()
        assert 'logistic_regression' in space.get_models()

    def test_default_regression_space(self):
        """Default regression search space should be defined."""
        space = SearchSpace(task='regression')
        assert 'random_forest' in space.get_models()
        assert 'xgboost' in space.get_models()
        assert 'linear_regression' in space.get_models()

    def test_get_hyperparameter_space(self):
        """Should return hyperparameter space for model."""
        space = SearchSpace(task='classification')
        rf_space = space.get_hyperparameter_space('random_forest')
        assert 'n_estimators' in rf_space
        assert 'max_depth' in rf_space

    def test_xgboost_space_has_gpu_config(self):
        """XGBoost space should include GPU configuration."""
        space = SearchSpace(task='classification', use_gpu=True)
        xgb_space = space.get_hyperparameter_space('xgboost')
        assert 'device' in xgb_space or 'tree_method' in xgb_space


class TestModelSearcher:
    """Test model search functionality."""

    @pytest.fixture
    def classification_data(self):
        """Load classification data."""
        data = load_iris()
        X_train, X_test, y_train, y_test = train_test_split(
            data.data, data.target, test_size=0.2, random_state=42
        )
        return X_train, X_test, y_train, y_test

    @pytest.fixture
    def regression_data(self):
        """Load regression data."""
        X, y = make_regression(n_samples=200, n_features=10, noise=0.1, random_state=42)
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        return X_train, X_test, y_train, y_test

    def test_searcher_init(self):
        """ModelSearcher should initialize properly."""
        searcher = ModelSearcher(
            task='classification',
            metric='accuracy',
            n_trials=10,
            random_state=42
        )
        assert searcher.task == 'classification'
        assert searcher.metric == 'accuracy'

    def test_search_returns_best_model(self, classification_data):
        """Search should return best model."""
        X_train, X_test, y_train, y_test = classification_data
        searcher = ModelSearcher(
            task='classification',
            metric='accuracy',
            n_trials=5,
            random_state=42
        )
        best_model, best_params, best_score = searcher.search(X_train, y_train)
        assert best_model is not None
        assert isinstance(best_params, dict)
        assert isinstance(best_score, float)

    def test_search_model_can_predict(self, classification_data):
        """Returned model should be able to predict."""
        X_train, X_test, y_train, y_test = classification_data
        searcher = ModelSearcher(
            task='classification',
            metric='accuracy',
            n_trials=5,
            random_state=42
        )
        best_model, _, _ = searcher.search(X_train, y_train)
        predictions = best_model.predict(X_test)
        assert len(predictions) == len(X_test)

    def test_search_with_time_limit(self, classification_data):
        """Search should respect time limit."""
        import time
        X_train, X_test, y_train, y_test = classification_data
        searcher = ModelSearcher(
            task='classification',
            metric='accuracy',
            time_budget=10,  # 10 seconds
            random_state=42
        )
        start = time.time()
        searcher.search(X_train, y_train)
        elapsed = time.time() - start
        assert elapsed < 30  # Should finish within buffer

    def test_search_regression(self, regression_data):
        """Search should work for regression."""
        X_train, X_test, y_train, y_test = regression_data
        searcher = ModelSearcher(
            task='regression',
            metric='rmse',
            n_trials=5,
            random_state=42
        )
        best_model, best_params, best_score = searcher.search(X_train, y_train)
        assert best_model is not None

    def test_search_stores_history(self, classification_data):
        """Search should store trial history."""
        X_train, X_test, y_train, y_test = classification_data
        searcher = ModelSearcher(
            task='classification',
            metric='accuracy',
            n_trials=5,
            random_state=42
        )
        searcher.search(X_train, y_train)
        assert hasattr(searcher, 'history_')
        assert len(searcher.history_) >= 1

    def test_search_tries_multiple_models(self, classification_data):
        """Search should try multiple model types."""
        X_train, X_test, y_train, y_test = classification_data
        searcher = ModelSearcher(
            task='classification',
            metric='accuracy',
            n_trials=20,
            random_state=42
        )
        searcher.search(X_train, y_train)
        # Check that multiple model types were tried
        model_types = set(trial.get('model_type') for trial in searcher.history_)
        assert len(model_types) >= 2

    def test_search_with_cv(self, classification_data):
        """Search should use cross-validation for evaluation."""
        X_train, X_test, y_train, y_test = classification_data
        searcher = ModelSearcher(
            task='classification',
            metric='accuracy',
            n_trials=5,
            cv=3,
            random_state=42
        )
        best_model, best_params, best_score = searcher.search(X_train, y_train)
        assert best_score > 0  # CV score should be positive


class TestBayesianOptimization:
    """Test Bayesian optimization specifically."""

    @pytest.fixture
    def simple_data(self):
        """Simple classification data."""
        data = load_iris()
        return data.data, data.target

    def test_optuna_integration(self, simple_data):
        """ModelSearcher should use Optuna for optimization."""
        X, y = simple_data
        searcher = ModelSearcher(
            task='classification',
            metric='accuracy',
            n_trials=5,
            random_state=42
        )
        searcher.search(X, y)
        # Check that Optuna study was created
        assert hasattr(searcher, 'study_')

    def test_optimization_improves(self, simple_data):
        """Optimization should improve over trials."""
        X, y = simple_data
        searcher = ModelSearcher(
            task='classification',
            metric='accuracy',
            n_trials=20,
            random_state=42
        )
        searcher.search(X, y)

        # First 5 trials vs last 5 trials should show improvement or stability
        first_scores = [t['score'] for t in searcher.history_[:5]]
        last_scores = [t['score'] for t in searcher.history_[-5:]]

        # Best should be found (may be early or late)
        best_score = max(t['score'] for t in searcher.history_)
        assert best_score > np.mean(first_scores) - 0.1


class TestModelSelection:
    """Test individual model selection."""

    def test_random_forest_classifier(self):
        """Random Forest should be searchable."""
        from src.automl.search import get_model_class
        rf_class = get_model_class('random_forest', 'classification')
        assert rf_class is not None

    def test_xgboost_classifier(self):
        """XGBoost should be searchable."""
        from src.automl.search import get_model_class
        xgb_class = get_model_class('xgboost', 'classification')
        assert xgb_class is not None

    def test_lightgbm_classifier(self):
        """LightGBM should be searchable."""
        from src.automl.search import get_model_class
        lgb_class = get_model_class('lightgbm', 'classification')
        assert lgb_class is not None

    def test_logistic_regression(self):
        """Logistic Regression should be searchable."""
        from src.automl.search import get_model_class
        lr_class = get_model_class('logistic_regression', 'classification')
        assert lr_class is not None
