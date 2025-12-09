"""Ensemble methods for AutoML - Voting, Stacking, and Blending."""

from typing import List, Tuple, Optional, Union, Any
import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin, clone
from sklearn.model_selection import cross_val_predict, KFold
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import accuracy_score, r2_score
from joblib import Parallel, delayed
import warnings


class AutoEnsemble(BaseEstimator):
    """Automated ensemble creation with voting, stacking, or blending.

    Combines multiple base models into an ensemble for improved predictions.
    Supports three ensemble methods:
    - voting: Simple majority vote (hard) or probability averaging (soft)
    - stacking: Train a meta-model on base model predictions
    - blending: Similar to stacking but uses holdout set instead of CV

    Example:
        >>> from sklearn.ensemble import RandomForestClassifier
        >>> from sklearn.linear_model import LogisticRegression
        >>> base_models = [
        ...     ('rf', RandomForestClassifier(n_estimators=100)),
        ...     ('lr', LogisticRegression())
        ... ]
        >>> ensemble = AutoEnsemble(base_models=base_models, method='voting')
        >>> ensemble.fit(X_train, y_train)
        >>> predictions = ensemble.predict(X_test)

    Attributes:
        is_fitted_: Whether the ensemble has been fitted
        meta_model_: The meta-learner model (for stacking/blending)
        optimized_weights_: Optimized model weights (if optimize_weights=True)
    """

    def __init__(
        self,
        base_models: List[Tuple[str, Any]],
        method: str = 'voting',
        task: str = 'classification',
        voting: str = 'soft',
        weights: Optional[List[float]] = None,
        optimize_weights: bool = False,
        meta_model: Optional[Any] = None,
        cv: int = 5,
        n_jobs: int = -1,
        random_state: Optional[int] = None
    ):
        """Initialize AutoEnsemble.

        Args:
            base_models: List of (name, model) tuples
            method: 'voting', 'stacking', or 'blending'
            task: 'classification' or 'regression'
            voting: 'hard' or 'soft' (for voting method)
            weights: Custom weights for each model (optional)
            optimize_weights: Whether to optimize weights automatically
            meta_model: Custom meta-learner for stacking/blending
            cv: Number of CV folds for stacking
            n_jobs: Number of parallel jobs
            random_state: Random seed
        """
        self.base_models = base_models
        self.method = method
        self.task = task
        self.voting = voting
        self.weights = weights
        self.optimize_weights = optimize_weights
        self.meta_model = meta_model
        self.cv = cv
        self.n_jobs = n_jobs
        self.random_state = random_state

        self.is_fitted_ = False
        self.meta_model_ = None
        self.optimized_weights_ = None
        self._fitted_models = None
        self._classes = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> 'AutoEnsemble':
        """Fit the ensemble.

        Args:
            X: Training features
            y: Training labels

        Returns:
            self: Fitted ensemble
        """
        X = np.asarray(X)
        y = np.asarray(y)

        if self.task == 'classification':
            self._classes = np.unique(y)

        if self.method == 'voting':
            self._fit_voting(X, y)
        elif self.method == 'stacking':
            self._fit_stacking(X, y)
        elif self.method == 'blending':
            self._fit_blending(X, y)
        else:
            raise ValueError(f"Unknown method: {self.method}")

        self.is_fitted_ = True
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        """Make predictions.

        Args:
            X: Features

        Returns:
            Predictions
        """
        if not self.is_fitted_:
            raise RuntimeError("Ensemble has not been fitted. Call fit() first.")

        X = np.asarray(X)

        if self.method == 'voting':
            return self._predict_voting(X)
        elif self.method in ['stacking', 'blending']:
            return self._predict_stacking(X)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Predict class probabilities (classification only).

        Args:
            X: Features

        Returns:
            Class probabilities
        """
        if not self.is_fitted_:
            raise RuntimeError("Ensemble has not been fitted. Call fit() first.")

        if self.task != 'classification':
            raise AttributeError("predict_proba is only available for classification")

        X = np.asarray(X)

        if self.method == 'voting':
            return self._predict_proba_voting(X)
        elif self.method in ['stacking', 'blending']:
            return self._predict_proba_stacking(X)

    def score(self, X: np.ndarray, y: np.ndarray) -> float:
        """Score the ensemble.

        Args:
            X: Features
            y: Labels

        Returns:
            Score (accuracy for classification, R2 for regression)
        """
        predictions = self.predict(X)

        if self.task == 'classification':
            return accuracy_score(y, predictions)
        else:
            return r2_score(y, predictions)

    def _fit_voting(self, X: np.ndarray, y: np.ndarray):
        """Fit voting ensemble.

        Args:
            X: Training features
            y: Training labels
        """
        # Fit all base models
        self._fitted_models = []

        def fit_model(name, model, X, y):
            cloned_model = clone(model)
            cloned_model.fit(X, y)
            return (name, cloned_model)

        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            results = Parallel(n_jobs=self.n_jobs)(
                delayed(fit_model)(name, model, X, y)
                for name, model in self.base_models
            )

        self._fitted_models = results

        # Mark as fitted before weight optimization
        self.is_fitted_ = True

        # Optimize weights if requested
        if self.optimize_weights:
            self._optimize_voting_weights(X, y)

    def _fit_stacking(self, X: np.ndarray, y: np.ndarray):
        """Fit stacking ensemble with cross-validation.

        Args:
            X: Training features
            y: Training labels
        """
        n_samples = X.shape[0]
        n_models = len(self.base_models)

        # Create meta-features using cross-validation predictions
        if self.task == 'classification' and self.voting == 'soft':
            n_classes = len(np.unique(y))
            meta_features = np.zeros((n_samples, n_models * n_classes))
        else:
            meta_features = np.zeros((n_samples, n_models))

        self._fitted_models = []

        for i, (name, model) in enumerate(self.base_models):
            cloned_model = clone(model)

            # Get CV predictions
            with warnings.catch_warnings():
                warnings.simplefilter('ignore')

                if self.task == 'classification' and self.voting == 'soft':
                    try:
                        cv_preds = cross_val_predict(
                            cloned_model, X, y,
                            cv=self.cv,
                            method='predict_proba',
                            n_jobs=1
                        )
                        meta_features[:, i*len(self._classes):(i+1)*len(self._classes)] = cv_preds
                    except:
                        # Fall back to hard predictions
                        cv_preds = cross_val_predict(
                            cloned_model, X, y,
                            cv=self.cv,
                            n_jobs=1
                        )
                        meta_features[:, i] = cv_preds
                else:
                    cv_preds = cross_val_predict(
                        cloned_model, X, y,
                        cv=self.cv,
                        n_jobs=1
                    )
                    meta_features[:, i] = cv_preds

                # Fit model on full training data
                cloned_model.fit(X, y)
                self._fitted_models.append((name, cloned_model))

        # Remove zero columns
        non_zero_cols = meta_features.sum(axis=0) != 0
        meta_features = meta_features[:, non_zero_cols]

        # Fit meta-model
        if self.meta_model is not None:
            self.meta_model_ = clone(self.meta_model)
        elif self.task == 'classification':
            self.meta_model_ = LogisticRegression(
                random_state=self.random_state,
                max_iter=500
            )
        else:
            self.meta_model_ = Ridge(random_state=self.random_state)

        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            self.meta_model_.fit(meta_features, y)

    def _fit_blending(self, X: np.ndarray, y: np.ndarray):
        """Fit blending ensemble with holdout set.

        Args:
            X: Training features
            y: Training labels
        """
        from sklearn.model_selection import train_test_split

        # Split data for blending
        X_train, X_blend, y_train, y_blend = train_test_split(
            X, y, test_size=0.2, random_state=self.random_state
        )

        n_blend = X_blend.shape[0]
        n_models = len(self.base_models)

        # Create meta-features
        if self.task == 'classification' and self.voting == 'soft':
            n_classes = len(np.unique(y))
            meta_features = np.zeros((n_blend, n_models * n_classes))
        else:
            meta_features = np.zeros((n_blend, n_models))

        self._fitted_models = []

        for i, (name, model) in enumerate(self.base_models):
            cloned_model = clone(model)

            with warnings.catch_warnings():
                warnings.simplefilter('ignore')
                cloned_model.fit(X_train, y_train)

                if self.task == 'classification' and self.voting == 'soft':
                    try:
                        preds = cloned_model.predict_proba(X_blend)
                        meta_features[:, i*n_classes:(i+1)*n_classes] = preds
                    except:
                        preds = cloned_model.predict(X_blend)
                        meta_features[:, i] = preds
                else:
                    preds = cloned_model.predict(X_blend)
                    meta_features[:, i] = preds

                # Refit on full data
                cloned_model.fit(X, y)
                self._fitted_models.append((name, cloned_model))

        # Remove zero columns
        non_zero_cols = meta_features.sum(axis=0) != 0
        meta_features = meta_features[:, non_zero_cols]

        # Fit meta-model
        if self.meta_model is not None:
            self.meta_model_ = clone(self.meta_model)
        elif self.task == 'classification':
            self.meta_model_ = LogisticRegression(
                random_state=self.random_state,
                max_iter=500
            )
        else:
            self.meta_model_ = Ridge(random_state=self.random_state)

        with warnings.catch_warnings():
            warnings.simplefilter('ignore')
            self.meta_model_.fit(meta_features, y_blend)

    def _predict_voting(self, X: np.ndarray) -> np.ndarray:
        """Make predictions with voting ensemble.

        Args:
            X: Features

        Returns:
            Predictions
        """
        if self.task == 'regression':
            # Regression: average predictions
            predictions = np.array([
                model.predict(X) for name, model in self._fitted_models
            ])

            if self.weights is not None or self.optimized_weights_ is not None:
                weights = self.optimized_weights_ if self.optimized_weights_ is not None else self.weights
                weights = np.array(weights[:len(self._fitted_models)])
                weights = weights / weights.sum()
                return np.average(predictions, axis=0, weights=weights)
            else:
                return np.mean(predictions, axis=0)

        elif self.task == 'classification' and self.voting == 'hard':
            # Hard voting - majority vote
            predictions = np.array([
                model.predict(X) for name, model in self._fitted_models
            ])

            # Majority vote
            n_samples = X.shape[0]
            final_predictions = np.zeros(n_samples, dtype=int)

            for i in range(n_samples):
                votes = predictions[:, i]
                if self.weights is not None:
                    # Weighted voting
                    unique_classes = np.unique(votes)
                    class_weights = np.zeros(len(unique_classes))
                    for j, cls in enumerate(unique_classes):
                        for k, v in enumerate(votes):
                            if v == cls:
                                class_weights[j] += self.weights[k] if k < len(self.weights) else 1
                    final_predictions[i] = unique_classes[np.argmax(class_weights)]
                else:
                    # Simple majority
                    final_predictions[i] = np.bincount(votes.astype(int)).argmax()

            return final_predictions

        else:
            # Soft voting - probability averaging
            proba = self._predict_proba_voting(X)
            return np.argmax(proba, axis=1)

    def _predict_proba_voting(self, X: np.ndarray) -> np.ndarray:
        """Predict probabilities with voting ensemble.

        Args:
            X: Features

        Returns:
            Class probabilities
        """
        # Get probabilities from all models
        all_proba = []

        for name, model in self._fitted_models:
            try:
                proba = model.predict_proba(X)
                all_proba.append(proba)
            except:
                # If model doesn't support predict_proba, skip
                continue

        if not all_proba:
            raise ValueError("No models support predict_proba")

        # Stack and average
        proba_stack = np.stack(all_proba)

        if self.weights is not None or self.optimized_weights_ is not None:
            weights = self.optimized_weights_ if self.optimized_weights_ is not None else self.weights
            weights = np.array(weights[:len(all_proba)])
            weights = weights / weights.sum()
            avg_proba = np.average(proba_stack, axis=0, weights=weights)
        else:
            avg_proba = np.mean(proba_stack, axis=0)

        return avg_proba

    def _predict_stacking(self, X: np.ndarray) -> np.ndarray:
        """Make predictions with stacking/blending ensemble.

        Args:
            X: Features

        Returns:
            Predictions
        """
        meta_features = self._get_meta_features(X)
        return self.meta_model_.predict(meta_features)

    def _predict_proba_stacking(self, X: np.ndarray) -> np.ndarray:
        """Predict probabilities with stacking/blending ensemble.

        Args:
            X: Features

        Returns:
            Class probabilities
        """
        meta_features = self._get_meta_features(X)

        if hasattr(self.meta_model_, 'predict_proba'):
            return self.meta_model_.predict_proba(meta_features)
        else:
            # Fall back to decision function or predictions
            raise AttributeError("Meta-model doesn't support predict_proba")

    def _get_meta_features(self, X: np.ndarray) -> np.ndarray:
        """Get meta-features from base model predictions.

        Args:
            X: Features

        Returns:
            Meta-features
        """
        n_samples = X.shape[0]
        n_models = len(self._fitted_models)

        if self.task == 'classification' and self.voting == 'soft':
            n_classes = len(self._classes)
            meta_features = np.zeros((n_samples, n_models * n_classes))

            for i, (name, model) in enumerate(self._fitted_models):
                try:
                    proba = model.predict_proba(X)
                    meta_features[:, i*n_classes:(i+1)*n_classes] = proba
                except:
                    preds = model.predict(X)
                    meta_features[:, i] = preds
        else:
            meta_features = np.zeros((n_samples, n_models))

            for i, (name, model) in enumerate(self._fitted_models):
                meta_features[:, i] = model.predict(X)

        # Remove zero columns to match training
        non_zero_cols = meta_features.sum(axis=0) != 0
        if not non_zero_cols.any():
            return meta_features
        return meta_features[:, non_zero_cols]

    def _optimize_voting_weights(self, X: np.ndarray, y: np.ndarray):
        """Optimize weights for voting ensemble using grid search.

        Args:
            X: Features
            y: Labels
        """
        from itertools import product

        n_models = len(self._fitted_models)

        # Generate weight combinations
        weight_options = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
        best_score = -np.inf
        best_weights = None

        # Simple grid search over weight combinations
        for weights in product(weight_options, repeat=n_models):
            weights = list(weights)
            self.weights = weights

            score = self.score(X, y)
            if score > best_score:
                best_score = score
                best_weights = weights

        self.optimized_weights_ = best_weights
        self.weights = best_weights
