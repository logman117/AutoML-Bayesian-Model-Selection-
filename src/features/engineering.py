"""Automated feature engineering module."""

from typing import List, Optional, Union
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import StandardScaler
from joblib import Parallel, delayed


class AutoFeatureEngineer(BaseEstimator, TransformerMixin):
    """Automated feature engineering with numeric transformations and interactions.

    Generates features including:
    - Squared features
    - Log transformations (using log1p for stability)
    - Square root transformations
    - Polynomial interactions between features

    Example:
        >>> engineer = AutoFeatureEngineer(n_jobs=-1)
        >>> X_transformed = engineer.fit_transform(X_train)
        >>> X_test_transformed = engineer.transform(X_test)

    Attributes:
        feature_names_: List of generated feature names
        n_original_features_: Number of original features
        n_generated_features_: Total number of output features
    """

    def __init__(
        self,
        include_interactions: bool = True,
        max_interaction_features: int = 50,
        remove_constant: bool = True,
        max_features: Optional[int] = None,
        n_jobs: int = 1,
        return_df: bool = False,
        random_state: Optional[int] = None
    ):
        """Initialize AutoFeatureEngineer.

        Args:
            include_interactions: Whether to generate interaction features
            max_interaction_features: Maximum number of interaction features
            remove_constant: Whether to remove constant features
            max_features: Maximum number of output features (None for unlimited)
            n_jobs: Number of parallel jobs (-1 for all cores)
            return_df: Whether to return pandas DataFrame
            random_state: Random seed for reproducibility
        """
        self.include_interactions = include_interactions
        self.max_interaction_features = max_interaction_features
        self.remove_constant = remove_constant
        self.max_features = max_features
        self.n_jobs = n_jobs
        self.return_df = return_df
        self.random_state = random_state

        # Will be set after fitting
        self.feature_names_ = None
        self.n_original_features_ = None
        self.n_generated_features_ = None
        self._is_fitted = False
        self._constant_mask = None

    def fit(self, X: Union[np.ndarray, pd.DataFrame], y=None) -> 'AutoFeatureEngineer':
        """Fit the feature engineer to the data.

        Args:
            X: Input features
            y: Ignored, present for sklearn compatibility

        Returns:
            self: Fitted transformer
        """
        X = self._validate_input(X)
        self.n_original_features_ = X.shape[1]

        # Generate feature names
        self.feature_names_ = self._generate_feature_names(X.shape[1])

        # Identify constant features to remove
        if self.remove_constant:
            X_transformed = self._transform_array(X)
            self._constant_mask = np.std(X_transformed, axis=0) > 1e-10
            self.feature_names_ = [
                name for name, keep in zip(self.feature_names_, self._constant_mask)
                if keep
            ]

        self.n_generated_features_ = len(self.feature_names_)
        self._is_fitted = True

        return self

    def transform(self, X: Union[np.ndarray, pd.DataFrame]) -> Union[np.ndarray, pd.DataFrame]:
        """Transform the input features.

        Args:
            X: Input features

        Returns:
            Transformed features
        """
        if not self._is_fitted:
            raise RuntimeError("AutoFeatureEngineer has not been fitted. Call fit() first.")

        X = self._validate_input(X)
        X_transformed = self._transform_array(X)

        # Remove constant features
        if self.remove_constant and self._constant_mask is not None:
            X_transformed = X_transformed[:, self._constant_mask]

        # Limit features if specified
        if self.max_features and X_transformed.shape[1] > self.max_features:
            X_transformed = X_transformed[:, :self.max_features]

        if self.return_df:
            return pd.DataFrame(X_transformed, columns=self.feature_names_[:X_transformed.shape[1]])

        return X_transformed

    def fit_transform(
        self,
        X: Union[np.ndarray, pd.DataFrame],
        y=None
    ) -> Union[np.ndarray, pd.DataFrame]:
        """Fit and transform in one step.

        Args:
            X: Input features
            y: Ignored

        Returns:
            Transformed features
        """
        return self.fit(X, y).transform(X)

    def get_feature_names(self) -> List[str]:
        """Get list of output feature names.

        Returns:
            List of feature names
        """
        if not self._is_fitted:
            raise RuntimeError("AutoFeatureEngineer has not been fitted. Call fit() first.")
        return self.feature_names_.copy()

    def _validate_input(self, X: Union[np.ndarray, pd.DataFrame]) -> np.ndarray:
        """Validate and convert input to numpy array.

        Args:
            X: Input data

        Returns:
            Numpy array
        """
        if isinstance(X, pd.DataFrame):
            return X.values.astype(np.float64)
        return np.asarray(X, dtype=np.float64)

    def _transform_array(self, X: np.ndarray) -> np.ndarray:
        """Apply all transformations to the array.

        Args:
            X: Input array

        Returns:
            Transformed array with all features
        """
        n_samples, n_features = X.shape
        features = [X]  # Start with original features

        # Generate transformation features in parallel
        if self.n_jobs != 1:
            transformed_cols = Parallel(n_jobs=self.n_jobs)(
                delayed(self._transform_column)(X[:, i])
                for i in range(n_features)
            )
            for col_features in transformed_cols:
                features.append(col_features)
        else:
            for i in range(n_features):
                features.append(self._transform_column(X[:, i]))

        # Generate interaction features
        if self.include_interactions:
            interaction_features = self._generate_interactions(X)
            features.append(interaction_features)

        return np.hstack(features)

    def _transform_column(self, col: np.ndarray) -> np.ndarray:
        """Apply transformations to a single column.

        Args:
            col: Column values

        Returns:
            Transformed features for this column
        """
        features = []

        # Squared
        features.append(col ** 2)

        # Log (using log1p for numerical stability with negative/zero values)
        features.append(np.log1p(np.abs(col)))

        # Square root (handle negative values)
        features.append(np.sqrt(np.abs(col)))

        return np.column_stack(features)

    def _generate_interactions(self, X: np.ndarray) -> np.ndarray:
        """Generate interaction features between columns.

        Args:
            X: Input array

        Returns:
            Interaction features
        """
        n_samples, n_features = X.shape
        interactions = []

        # Limit number of feature pairs to consider
        max_features_for_interaction = min(n_features, 10)
        count = 0

        for i in range(max_features_for_interaction):
            for j in range(i + 1, max_features_for_interaction):
                if count >= self.max_interaction_features:
                    break
                interactions.append((X[:, i] * X[:, j]).reshape(-1, 1))
                count += 1
            if count >= self.max_interaction_features:
                break

        if interactions:
            return np.hstack(interactions)
        return np.empty((n_samples, 0))

    def _generate_feature_names(self, n_features: int) -> List[str]:
        """Generate feature names for all transformed features.

        Args:
            n_features: Number of original features

        Returns:
            List of feature names
        """
        names = []

        # Original features
        for i in range(n_features):
            names.append(f'x{i}')

        # Transformed features for each original
        for i in range(n_features):
            names.append(f'x{i}_squared')
            names.append(f'x{i}_log')
            names.append(f'x{i}_sqrt')

        # Interaction features
        if self.include_interactions:
            max_features_for_interaction = min(n_features, 10)
            count = 0
            for i in range(max_features_for_interaction):
                for j in range(i + 1, max_features_for_interaction):
                    if count >= self.max_interaction_features:
                        break
                    names.append(f'x{i}_times_x{j}')
                    count += 1
                if count >= self.max_interaction_features:
                    break

        return names
