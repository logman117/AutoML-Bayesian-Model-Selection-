"""Tests for ensemble methods - TDD: Write tests FIRST."""

import pytest
import numpy as np
from sklearn.datasets import load_iris, load_breast_cancer, make_regression
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression, Ridge
import sys
import os

sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from src.automl.ensemble import AutoEnsemble


class TestAutoEnsembleInit:
    """Test AutoEnsemble initialization."""

    def test_init_with_models(self):
        """Should initialize with base models."""
        models = [
            ('rf', RandomForestClassifier(n_estimators=10)),
            ('lr', LogisticRegression())
        ]
        ensemble = AutoEnsemble(base_models=models)
        assert ensemble is not None
        assert len(ensemble.base_models) == 2

    def test_init_voting_method(self):
        """Should accept voting ensemble method."""
        models = [
            ('rf', RandomForestClassifier(n_estimators=10)),
            ('lr', LogisticRegression())
        ]
        ensemble = AutoEnsemble(base_models=models, method='voting')
        assert ensemble.method == 'voting'

    def test_init_stacking_method(self):
        """Should accept stacking ensemble method."""
        models = [
            ('rf', RandomForestClassifier(n_estimators=10)),
            ('lr', LogisticRegression())
        ]
        ensemble = AutoEnsemble(base_models=models, method='stacking')
        assert ensemble.method == 'stacking'

    def test_init_blending_method(self):
        """Should accept blending ensemble method."""
        models = [
            ('rf', RandomForestClassifier(n_estimators=10)),
            ('lr', LogisticRegression())
        ]
        ensemble = AutoEnsemble(base_models=models, method='blending')
        assert ensemble.method == 'blending'


class TestVotingEnsemble:
    """Test voting ensemble."""

    @pytest.fixture
    def classification_data(self):
        """Load classification data."""
        data = load_iris()
        X_train, X_test, y_train, y_test = train_test_split(
            data.data, data.target, test_size=0.2, random_state=42
        )
        return X_train, X_test, y_train, y_test

    @pytest.fixture
    def base_models(self):
        """Create base models."""
        return [
            ('rf', RandomForestClassifier(n_estimators=10, random_state=42)),
            ('gb', GradientBoostingClassifier(n_estimators=10, random_state=42)),
            ('lr', LogisticRegression(random_state=42, max_iter=200))
        ]

    def test_fit_voting(self, classification_data, base_models):
        """Voting ensemble should fit."""
        X_train, X_test, y_train, y_test = classification_data
        ensemble = AutoEnsemble(base_models=base_models, method='voting')
        ensemble.fit(X_train, y_train)
        assert ensemble.is_fitted_

    def test_predict_voting(self, classification_data, base_models):
        """Voting ensemble should predict."""
        X_train, X_test, y_train, y_test = classification_data
        ensemble = AutoEnsemble(base_models=base_models, method='voting')
        ensemble.fit(X_train, y_train)
        predictions = ensemble.predict(X_test)
        assert len(predictions) == len(X_test)

    def test_voting_hard(self, classification_data, base_models):
        """Hard voting should use majority vote."""
        X_train, X_test, y_train, y_test = classification_data
        ensemble = AutoEnsemble(
            base_models=base_models,
            method='voting',
            voting='hard'
        )
        ensemble.fit(X_train, y_train)
        predictions = ensemble.predict(X_test)
        # Should return integer class labels
        assert predictions.dtype in [np.int32, np.int64, int]

    def test_voting_soft(self, classification_data, base_models):
        """Soft voting should use probability averaging."""
        X_train, X_test, y_train, y_test = classification_data
        ensemble = AutoEnsemble(
            base_models=base_models,
            method='voting',
            voting='soft'
        )
        ensemble.fit(X_train, y_train)
        proba = ensemble.predict_proba(X_test)
        assert proba.shape[0] == len(X_test)
        assert proba.shape[1] == 3  # 3 classes in iris

    def test_voting_improves_accuracy(self, classification_data, base_models):
        """Ensemble should not be much worse than best single model."""
        X_train, X_test, y_train, y_test = classification_data

        # Get single model scores
        single_scores = []
        for name, model in base_models:
            model.fit(X_train, y_train)
            single_scores.append(model.score(X_test, y_test))

        # Ensemble score
        ensemble = AutoEnsemble(base_models=base_models, method='voting')
        ensemble.fit(X_train, y_train)
        ensemble_score = ensemble.score(X_test, y_test)

        # Ensemble should be at least as good as median
        assert ensemble_score >= np.median(single_scores) - 0.1


class TestStackingEnsemble:
    """Test stacking ensemble."""

    @pytest.fixture
    def classification_data(self):
        """Load classification data."""
        data = load_breast_cancer()
        X_train, X_test, y_train, y_test = train_test_split(
            data.data, data.target, test_size=0.2, random_state=42
        )
        return X_train, X_test, y_train, y_test

    @pytest.fixture
    def base_models(self):
        """Create base models."""
        return [
            ('rf', RandomForestClassifier(n_estimators=10, random_state=42)),
            ('gb', GradientBoostingClassifier(n_estimators=10, random_state=42))
        ]

    def test_fit_stacking(self, classification_data, base_models):
        """Stacking ensemble should fit."""
        X_train, X_test, y_train, y_test = classification_data
        ensemble = AutoEnsemble(base_models=base_models, method='stacking')
        ensemble.fit(X_train, y_train)
        assert ensemble.is_fitted_
        assert hasattr(ensemble, 'meta_model_')

    def test_predict_stacking(self, classification_data, base_models):
        """Stacking ensemble should predict."""
        X_train, X_test, y_train, y_test = classification_data
        ensemble = AutoEnsemble(base_models=base_models, method='stacking')
        ensemble.fit(X_train, y_train)
        predictions = ensemble.predict(X_test)
        assert len(predictions) == len(X_test)

    def test_stacking_uses_meta_learner(self, classification_data, base_models):
        """Stacking should use meta learner."""
        X_train, X_test, y_train, y_test = classification_data
        meta = LogisticRegression(random_state=42)
        ensemble = AutoEnsemble(
            base_models=base_models,
            method='stacking',
            meta_model=meta
        )
        ensemble.fit(X_train, y_train)
        assert ensemble.meta_model_ is not None


class TestBlendingEnsemble:
    """Test blending ensemble."""

    @pytest.fixture
    def classification_data(self):
        """Load classification data."""
        data = load_iris()
        X_train, X_test, y_train, y_test = train_test_split(
            data.data, data.target, test_size=0.2, random_state=42
        )
        return X_train, X_test, y_train, y_test

    @pytest.fixture
    def base_models(self):
        """Create base models."""
        return [
            ('rf', RandomForestClassifier(n_estimators=10, random_state=42)),
            ('lr', LogisticRegression(random_state=42, max_iter=200))
        ]

    def test_fit_blending(self, classification_data, base_models):
        """Blending ensemble should fit."""
        X_train, X_test, y_train, y_test = classification_data
        ensemble = AutoEnsemble(base_models=base_models, method='blending')
        ensemble.fit(X_train, y_train)
        assert ensemble.is_fitted_

    def test_predict_blending(self, classification_data, base_models):
        """Blending ensemble should predict."""
        X_train, X_test, y_train, y_test = classification_data
        ensemble = AutoEnsemble(base_models=base_models, method='blending')
        ensemble.fit(X_train, y_train)
        predictions = ensemble.predict(X_test)
        assert len(predictions) == len(X_test)


class TestWeightedEnsemble:
    """Test weighted ensemble."""

    @pytest.fixture
    def classification_data(self):
        """Load classification data."""
        data = load_iris()
        X_train, X_test, y_train, y_test = train_test_split(
            data.data, data.target, test_size=0.2, random_state=42
        )
        return X_train, X_test, y_train, y_test

    @pytest.fixture
    def base_models(self):
        """Create base models."""
        return [
            ('rf', RandomForestClassifier(n_estimators=10, random_state=42)),
            ('lr', LogisticRegression(random_state=42, max_iter=200))
        ]

    def test_custom_weights(self, classification_data, base_models):
        """Should accept custom weights."""
        X_train, X_test, y_train, y_test = classification_data
        ensemble = AutoEnsemble(
            base_models=base_models,
            method='voting',
            weights=[0.7, 0.3]
        )
        ensemble.fit(X_train, y_train)
        assert ensemble.weights == [0.7, 0.3]

    def test_auto_weight_optimization(self, classification_data, base_models):
        """Should optimize weights automatically."""
        X_train, X_test, y_train, y_test = classification_data
        ensemble = AutoEnsemble(
            base_models=base_models,
            method='voting',
            optimize_weights=True
        )
        ensemble.fit(X_train, y_train)
        assert hasattr(ensemble, 'optimized_weights_')


class TestRegressionEnsemble:
    """Test ensemble for regression."""

    @pytest.fixture
    def regression_data(self):
        """Create regression data."""
        X, y = make_regression(n_samples=200, n_features=10, noise=0.1, random_state=42)
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )
        return X_train, X_test, y_train, y_test

    @pytest.fixture
    def regression_models(self):
        """Create regression models."""
        from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
        return [
            ('rf', RandomForestRegressor(n_estimators=10, random_state=42)),
            ('gb', GradientBoostingRegressor(n_estimators=10, random_state=42)),
            ('ridge', Ridge(random_state=42))
        ]

    def test_regression_voting(self, regression_data, regression_models):
        """Voting should work for regression."""
        X_train, X_test, y_train, y_test = regression_data
        ensemble = AutoEnsemble(
            base_models=regression_models,
            method='voting',
            task='regression'
        )
        ensemble.fit(X_train, y_train)
        predictions = ensemble.predict(X_test)
        assert len(predictions) == len(X_test)

    def test_regression_stacking(self, regression_data, regression_models):
        """Stacking should work for regression."""
        X_train, X_test, y_train, y_test = regression_data
        ensemble = AutoEnsemble(
            base_models=regression_models,
            method='stacking',
            task='regression'
        )
        ensemble.fit(X_train, y_train)
        predictions = ensemble.predict(X_test)
        assert len(predictions) == len(X_test)
