"""Core AutoML class - main entry point for automated machine learning."""

import time
import warnings
from typing import Dict, List, Tuple, Any, Optional, Union
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin
from sklearn.model_selection import cross_val_score

from .search import ModelSearcher, get_model_class


class AutoML(BaseEstimator):
    """Automated Machine Learning with Bayesian optimization.

    This class automates the machine learning pipeline including:
    - Model selection (Random Forest, XGBoost, LightGBM, etc.)
    - Hyperparameter optimization using Bayesian optimization (Optuna)
    - Cross-validation for robust evaluation
    - Optional feature engineering

    Example:
        >>> from src.automl.core import AutoML
        >>> automl = AutoML(task='classification', time_budget=300)
        >>> automl.fit(X_train, y_train)
        >>> predictions = automl.predict(X_test)
        >>> print(f"Best model: {automl.best_model_name_}")

    Attributes:
        best_model_: The best model found during search
        best_model_name_: Name of the best model
        best_score_: Cross-validation score of the best model
        best_params_: Hyperparameters of the best model
        top_models_: List of top performing models
        trials_history_: History of all trials during search
    """

    def __init__(
        self,
        task: str = 'classification',
        metric: Optional[str] = None,
        time_budget: int = 300,
        n_trials: int = 50,
        cv: int = 5,
        n_jobs: int = -1,
        use_gpu: bool = False,
        feature_engineering: bool = False,
        random_state: Optional[int] = None,
        verbose: bool = False
    ):
        """Initialize AutoML.

        Args:
            task: 'classification' or 'regression'
            metric: Scoring metric (default: 'accuracy' for classification, 'rmse' for regression)
            time_budget: Maximum time in seconds for the search
            n_trials: Maximum number of trials for optimization
            cv: Number of cross-validation folds
            n_jobs: Number of parallel jobs (-1 for all cores)
            use_gpu: Whether to use GPU acceleration
            feature_engineering: Whether to apply automated feature engineering
            random_state: Random seed for reproducibility
            verbose: Whether to print progress

        Raises:
            ValueError: If task is not 'classification' or 'regression'
        """
        if task not in ['classification', 'regression']:
            raise ValueError(f"task must be 'classification' or 'regression', got '{task}'")

        self.task = task
        self.metric = metric or ('accuracy' if task == 'classification' else 'rmse')
        self.time_budget = time_budget
        self.n_trials = n_trials
        self.cv = cv
        self.n_jobs = n_jobs
        self.use_gpu = use_gpu
        self.feature_engineering = feature_engineering
        self.random_state = random_state
        self.verbose = verbose

        # Will be set after fitting
        self.best_model_ = None
        self.best_model_name_ = None
        self.best_score_ = None
        self.best_params_ = None
        self.top_models_ = None
        self.trials_history_ = None
        self.feature_engineer_ = None
        self._is_fitted = False

    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        X_val: Optional[np.ndarray] = None,
        y_val: Optional[np.ndarray] = None
    ) -> 'AutoML':
        """Fit AutoML to find the best model.

        Searches through multiple model types and hyperparameter configurations
        to find the best performing model using Bayesian optimization.

        Args:
            X: Training features, shape (n_samples, n_features)
            y: Training labels, shape (n_samples,)
            X_val: Optional validation features (not used in internal CV)
            y_val: Optional validation labels

        Returns:
            self: Fitted AutoML instance
        """
        # Convert to numpy if needed
        X = np.asarray(X)
        y = np.asarray(y)

        # Apply feature engineering if enabled
        if self.feature_engineering:
            from ..features.engineering import AutoFeatureEngineer
            self.feature_engineer_ = AutoFeatureEngineer(
                n_jobs=self.n_jobs,
                random_state=self.random_state
            )
            X = self.feature_engineer_.fit_transform(X)
            if self.verbose:
                print(f"Feature engineering: {X.shape[1]} features generated")

        # Create model searcher
        searcher = ModelSearcher(
            task=self.task,
            metric=self.metric,
            n_trials=self.n_trials,
            time_budget=self.time_budget,
            cv=self.cv,
            n_jobs=self.n_jobs,
            use_gpu=self.use_gpu,
            random_state=self.random_state,
            verbose=self.verbose
        )

        # Run search
        if self.verbose:
            print(f"Starting AutoML search (time_budget={self.time_budget}s, n_trials={self.n_trials})")

        self.best_model_, self.best_params_, self.best_score_ = searcher.search(X, y)
        self.best_model_name_ = searcher.best_model_name_
        self.trials_history_ = searcher.history_

        # Get top models
        self.top_models_ = searcher.get_top_models(X, y, n=5)

        self._is_fitted = True

        if self.verbose:
            print(f"Best model: {self.best_model_name_}")
            print(f"Best CV score: {self.best_score_:.4f}")

        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Make predictions using the best model.

        Args:
            X: Features, shape (n_samples, n_features)

        Returns:
            Predictions, shape (n_samples,)

        Raises:
            RuntimeError: If AutoML has not been fitted
        """
        self._check_is_fitted()

        X = np.asarray(X)

        # Apply feature engineering if it was used during fit
        if self.feature_engineer_ is not None:
            X = self.feature_engineer_.transform(X)

        return self.best_model_.predict(X)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Predict class probabilities (classification only).

        Args:
            X: Features, shape (n_samples, n_features)

        Returns:
            Class probabilities, shape (n_samples, n_classes)

        Raises:
            RuntimeError: If AutoML has not been fitted
            AttributeError: If best model doesn't support predict_proba
        """
        self._check_is_fitted()

        if self.task != 'classification':
            raise AttributeError("predict_proba is only available for classification")

        X = np.asarray(X)

        # Apply feature engineering if it was used during fit
        if self.feature_engineer_ is not None:
            X = self.feature_engineer_.transform(X)

        if hasattr(self.best_model_, 'predict_proba'):
            return self.best_model_.predict_proba(X)
        else:
            raise AttributeError(f"{self.best_model_name_} doesn't support predict_proba")

    def score(self, X: np.ndarray, y: np.ndarray) -> float:
        """Score the model on test data.

        Args:
            X: Test features
            y: Test labels

        Returns:
            Score (higher is better)
        """
        self._check_is_fitted()

        X = np.asarray(X)
        y = np.asarray(y)

        # Apply feature engineering if it was used during fit
        if self.feature_engineer_ is not None:
            X = self.feature_engineer_.transform(X)

        if self.task == 'classification':
            return self.best_model_.score(X, y)
        else:
            # For regression, return R2 score
            return self.best_model_.score(X, y)

    def _check_is_fitted(self):
        """Check if AutoML has been fitted."""
        if not self._is_fitted:
            raise RuntimeError(
                "AutoML has not been fitted. Call fit() first."
            )

    def get_feature_importances(self) -> Optional[np.ndarray]:
        """Get feature importances from the best model.

        Returns:
            Feature importances if available, None otherwise
        """
        self._check_is_fitted()

        if hasattr(self.best_model_, 'feature_importances_'):
            return self.best_model_.feature_importances_
        elif hasattr(self.best_model_, 'coef_'):
            return np.abs(self.best_model_.coef_).ravel()
        return None

    def summary(self) -> str:
        """Get a summary of the AutoML results.

        Returns:
            String summary of results
        """
        self._check_is_fitted()

        lines = [
            "=" * 50,
            "AutoML Summary",
            "=" * 50,
            f"Task: {self.task}",
            f"Metric: {self.metric}",
            f"Total trials: {len(self.trials_history_)}",
            "",
            "Best Model:",
            f"  Name: {self.best_model_name_}",
            f"  CV Score: {self.best_score_:.4f}",
            f"  Parameters: {self.best_params_}",
            "",
            "Top 5 Models:",
        ]

        for i, (name, _, score) in enumerate(self.top_models_[:5], 1):
            lines.append(f"  {i}. {name}: {score:.4f}")

        lines.append("=" * 50)

        return "\n".join(lines)


class AutoMLClassifier(AutoML, ClassifierMixin):
    """AutoML for classification tasks.

    Convenience class that sets task='classification'.
    """

    def __init__(self, **kwargs):
        super().__init__(task='classification', **kwargs)


class AutoMLRegressor(AutoML, RegressorMixin):
    """AutoML for regression tasks.

    Convenience class that sets task='regression'.
    """

    def __init__(self, **kwargs):
        super().__init__(task='regression', **kwargs)
