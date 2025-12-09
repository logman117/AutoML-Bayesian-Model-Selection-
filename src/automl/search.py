"""Model search with Bayesian optimization using Optuna."""

import time
import warnings
from typing import Dict, List, Tuple, Any, Optional, Union
import numpy as np
from sklearn.model_selection import cross_val_score
from sklearn.base import clone
import optuna
from optuna.samplers import TPESampler

# Suppress optuna logging
optuna.logging.set_verbosity(optuna.logging.WARNING)


def get_model_class(model_name: str, task: str):
    """Get model class by name and task.

    Args:
        model_name: Name of the model
        task: 'classification' or 'regression'

    Returns:
        Model class
    """
    if task == 'classification':
        if model_name == 'random_forest':
            from sklearn.ensemble import RandomForestClassifier
            return RandomForestClassifier
        elif model_name == 'xgboost':
            from xgboost import XGBClassifier
            return XGBClassifier
        elif model_name == 'lightgbm':
            from lightgbm import LGBMClassifier
            return LGBMClassifier
        elif model_name == 'logistic_regression':
            from sklearn.linear_model import LogisticRegression
            return LogisticRegression
        elif model_name == 'gradient_boosting':
            from sklearn.ensemble import GradientBoostingClassifier
            return GradientBoostingClassifier
        elif model_name == 'extra_trees':
            from sklearn.ensemble import ExtraTreesClassifier
            return ExtraTreesClassifier
        elif model_name == 'knn':
            from sklearn.neighbors import KNeighborsClassifier
            return KNeighborsClassifier
        elif model_name == 'svm':
            from sklearn.svm import SVC
            return SVC
    else:  # regression
        if model_name == 'random_forest':
            from sklearn.ensemble import RandomForestRegressor
            return RandomForestRegressor
        elif model_name == 'xgboost':
            from xgboost import XGBRegressor
            return XGBRegressor
        elif model_name == 'lightgbm':
            from lightgbm import LGBMRegressor
            return LGBMRegressor
        elif model_name == 'linear_regression':
            from sklearn.linear_model import Ridge
            return Ridge
        elif model_name == 'gradient_boosting':
            from sklearn.ensemble import GradientBoostingRegressor
            return GradientBoostingRegressor
        elif model_name == 'extra_trees':
            from sklearn.ensemble import ExtraTreesRegressor
            return ExtraTreesRegressor
        elif model_name == 'knn':
            from sklearn.neighbors import KNeighborsRegressor
            return KNeighborsRegressor
        elif model_name == 'svr':
            from sklearn.svm import SVR
            return SVR

    raise ValueError(f"Unknown model: {model_name} for task: {task}")


class SearchSpace:
    """Define search space for different models."""

    def __init__(self, task: str = 'classification', use_gpu: bool = False):
        """Initialize search space.

        Args:
            task: 'classification' or 'regression'
            use_gpu: Whether to use GPU acceleration
        """
        self.task = task
        self.use_gpu = use_gpu
        self._define_spaces()

    def _define_spaces(self):
        """Define hyperparameter search spaces for all models."""
        self.classification_models = [
            'random_forest', 'xgboost', 'lightgbm', 'logistic_regression',
            'gradient_boosting', 'extra_trees', 'knn'
        ]

        self.regression_models = [
            'random_forest', 'xgboost', 'lightgbm', 'linear_regression',
            'gradient_boosting', 'extra_trees', 'knn'
        ]

        # XGBoost parameters
        self.xgboost_space = {
            'n_estimators': ('int', 50, 500),
            'max_depth': ('int', 3, 10),
            'learning_rate': ('float_log', 0.01, 0.3),
            'subsample': ('float', 0.6, 1.0),
            'colsample_bytree': ('float', 0.6, 1.0),
            'min_child_weight': ('int', 1, 10),
            'device': 'cuda' if self.use_gpu else 'cpu',
            'tree_method': 'hist',
        }

        # LightGBM parameters
        self.lightgbm_space = {
            'n_estimators': ('int', 50, 500),
            'max_depth': ('int', 3, 15),
            'learning_rate': ('float_log', 0.01, 0.3),
            'num_leaves': ('int', 20, 100),
            'subsample': ('float', 0.6, 1.0),
            'colsample_bytree': ('float', 0.6, 1.0),
            'min_child_samples': ('int', 5, 50),
            'device': 'gpu' if self.use_gpu else 'cpu',
        }

        # Random Forest parameters
        self.random_forest_space = {
            'n_estimators': ('int', 50, 300),
            'max_depth': ('int', 3, 20),
            'min_samples_split': ('int', 2, 20),
            'min_samples_leaf': ('int', 1, 10),
            'max_features': ('categorical', ['sqrt', 'log2', None]),
        }

        # Gradient Boosting parameters
        self.gradient_boosting_space = {
            'n_estimators': ('int', 50, 300),
            'max_depth': ('int', 3, 10),
            'learning_rate': ('float_log', 0.01, 0.3),
            'subsample': ('float', 0.6, 1.0),
            'min_samples_split': ('int', 2, 20),
        }

        # Extra Trees parameters
        self.extra_trees_space = {
            'n_estimators': ('int', 50, 300),
            'max_depth': ('int', 3, 20),
            'min_samples_split': ('int', 2, 20),
            'min_samples_leaf': ('int', 1, 10),
        }

        # Logistic Regression parameters
        self.logistic_regression_space = {
            'C': ('float_log', 0.001, 100),
            'solver': ('categorical', ['lbfgs', 'saga']),
            'max_iter': 500,
        }

        # Linear Regression (Ridge) parameters
        self.linear_regression_space = {
            'alpha': ('float_log', 0.001, 100),
        }

        # KNN parameters
        self.knn_space = {
            'n_neighbors': ('int', 3, 20),
            'weights': ('categorical', ['uniform', 'distance']),
            'metric': ('categorical', ['euclidean', 'manhattan']),
        }

    def get_models(self) -> List[str]:
        """Get list of available models for the task."""
        if self.task == 'classification':
            return self.classification_models
        return self.regression_models

    def get_hyperparameter_space(self, model_name: str) -> Dict:
        """Get hyperparameter space for a model.

        Args:
            model_name: Name of the model

        Returns:
            Dictionary with hyperparameter space
        """
        spaces = {
            'xgboost': self.xgboost_space,
            'lightgbm': self.lightgbm_space,
            'random_forest': self.random_forest_space,
            'gradient_boosting': self.gradient_boosting_space,
            'extra_trees': self.extra_trees_space,
            'logistic_regression': self.logistic_regression_space,
            'linear_regression': self.linear_regression_space,
            'knn': self.knn_space,
        }
        return spaces.get(model_name, {})


class ModelSearcher:
    """Search for best model using Bayesian optimization with Optuna."""

    def __init__(
        self,
        task: str = 'classification',
        metric: str = 'accuracy',
        n_trials: Optional[int] = None,
        time_budget: Optional[int] = None,
        cv: int = 5,
        n_jobs: int = -1,
        use_gpu: bool = False,
        random_state: Optional[int] = None,
        verbose: bool = False
    ):
        """Initialize model searcher.

        Args:
            task: 'classification' or 'regression'
            metric: Scoring metric
            n_trials: Number of trials for optimization
            time_budget: Time budget in seconds
            cv: Number of CV folds
            n_jobs: Number of parallel jobs
            use_gpu: Whether to use GPU
            random_state: Random seed for reproducibility
            verbose: Whether to print progress
        """
        self.task = task
        self.metric = metric
        self.n_trials = n_trials or 50
        self.time_budget = time_budget
        self.cv = cv
        self.n_jobs = n_jobs
        self.use_gpu = use_gpu
        self.random_state = random_state
        self.verbose = verbose

        self.search_space = SearchSpace(task=task, use_gpu=use_gpu)
        self.history_ = []
        self.study_ = None

    def _get_scoring(self) -> str:
        """Get sklearn scoring string from metric."""
        metric_mapping = {
            'accuracy': 'accuracy',
            'f1': 'f1_weighted',
            'roc_auc': 'roc_auc_ovr_weighted',
            'precision': 'precision_weighted',
            'recall': 'recall_weighted',
            'rmse': 'neg_root_mean_squared_error',
            'mse': 'neg_mean_squared_error',
            'mae': 'neg_mean_absolute_error',
            'r2': 'r2',
        }
        return metric_mapping.get(self.metric, self.metric)

    def _sample_params(self, trial: optuna.Trial, model_name: str) -> Dict[str, Any]:
        """Sample hyperparameters for a model.

        Args:
            trial: Optuna trial object
            model_name: Name of the model

        Returns:
            Dictionary of sampled hyperparameters
        """
        space = self.search_space.get_hyperparameter_space(model_name)
        params = {}

        for param_name, param_config in space.items():
            if isinstance(param_config, tuple):
                param_type = param_config[0]
                if param_type == 'int':
                    params[param_name] = trial.suggest_int(
                        f'{model_name}_{param_name}',
                        param_config[1],
                        param_config[2]
                    )
                elif param_type == 'float':
                    params[param_name] = trial.suggest_float(
                        f'{model_name}_{param_name}',
                        param_config[1],
                        param_config[2]
                    )
                elif param_type == 'float_log':
                    params[param_name] = trial.suggest_float(
                        f'{model_name}_{param_name}',
                        param_config[1],
                        param_config[2],
                        log=True
                    )
                elif param_type == 'categorical':
                    params[param_name] = trial.suggest_categorical(
                        f'{model_name}_{param_name}',
                        param_config[1]
                    )
            else:
                # Fixed value
                params[param_name] = param_config

        return params

    def _create_objective(self, X: np.ndarray, y: np.ndarray):
        """Create objective function for Optuna.

        Args:
            X: Training features
            y: Training labels

        Returns:
            Objective function
        """
        models = self.search_space.get_models()

        def objective(trial: optuna.Trial) -> float:
            # Select model type
            model_name = trial.suggest_categorical('model_type', models)

            # Sample hyperparameters
            params = self._sample_params(trial, model_name)

            # Add random state
            if 'random_state' not in params:
                params['random_state'] = self.random_state

            # Special handling for XGBoost
            if model_name == 'xgboost':
                params['verbosity'] = 0
                params['use_label_encoder'] = False
                if self.task == 'classification':
                    n_classes = len(np.unique(y))
                    if n_classes > 2:
                        params['objective'] = 'multi:softprob'
                        params['eval_metric'] = 'mlogloss'

            # Special handling for LightGBM
            if model_name == 'lightgbm':
                params['verbose'] = -1

            # Create model
            try:
                model_class = get_model_class(model_name, self.task)
                model = model_class(**params)
            except Exception as e:
                if self.verbose:
                    print(f"Error creating {model_name}: {e}")
                return float('-inf')

            # Evaluate with cross-validation
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter('ignore')
                    scores = cross_val_score(
                        model, X, y,
                        cv=self.cv,
                        scoring=self._get_scoring(),
                        n_jobs=self.n_jobs
                    )
                score = scores.mean()
            except Exception as e:
                if self.verbose:
                    print(f"Error evaluating {model_name}: {e}")
                return float('-inf')

            # Record history
            self.history_.append({
                'model_type': model_name,
                'params': params,
                'score': score,
                'trial_number': trial.number
            })

            return score

        return objective

    def search(
        self,
        X: np.ndarray,
        y: np.ndarray
    ) -> Tuple[Any, Dict, float]:
        """Search for the best model.

        Args:
            X: Training features
            y: Training labels

        Returns:
            Tuple of (best_model, best_params, best_score)
        """
        self.history_ = []

        # Create sampler with seed
        sampler = TPESampler(seed=self.random_state)

        # Create study
        self.study_ = optuna.create_study(
            direction='maximize',
            sampler=sampler
        )

        # Create objective
        objective = self._create_objective(X, y)

        # Run optimization
        if self.time_budget:
            self.study_.optimize(
                objective,
                timeout=self.time_budget,
                n_trials=self.n_trials,
                show_progress_bar=self.verbose
            )
        else:
            self.study_.optimize(
                objective,
                n_trials=self.n_trials,
                show_progress_bar=self.verbose
            )

        # Get best trial
        best_trial = self.study_.best_trial
        best_model_name = best_trial.params['model_type']

        # Reconstruct best params
        best_params = self._sample_params_from_trial(best_trial, best_model_name)

        # Add random state
        if 'random_state' not in best_params:
            best_params['random_state'] = self.random_state

        # Special handling for XGBoost
        if best_model_name == 'xgboost':
            best_params['verbosity'] = 0
            best_params['use_label_encoder'] = False
            if self.task == 'classification':
                n_classes = len(np.unique(y))
                if n_classes > 2:
                    best_params['objective'] = 'multi:softprob'
                    best_params['eval_metric'] = 'mlogloss'

        # Special handling for LightGBM
        if best_model_name == 'lightgbm':
            best_params['verbose'] = -1

        # Create and fit best model
        model_class = get_model_class(best_model_name, self.task)
        best_model = model_class(**best_params)
        best_model.fit(X, y)

        # Store best model info
        self.best_model_name_ = best_model_name
        self.best_params_ = best_params
        self.best_score_ = best_trial.value

        return best_model, best_params, best_trial.value

    def _sample_params_from_trial(
        self,
        trial: optuna.Trial,
        model_name: str
    ) -> Dict[str, Any]:
        """Extract parameters from a completed trial.

        Args:
            trial: Completed Optuna trial
            model_name: Name of the model

        Returns:
            Dictionary of hyperparameters
        """
        space = self.search_space.get_hyperparameter_space(model_name)
        params = {}

        for param_name, param_config in space.items():
            full_name = f'{model_name}_{param_name}'
            if full_name in trial.params:
                params[param_name] = trial.params[full_name]
            elif not isinstance(param_config, tuple):
                params[param_name] = param_config

        return params

    def get_top_models(
        self,
        X: np.ndarray,
        y: np.ndarray,
        n: int = 5
    ) -> List[Tuple[str, Any, float]]:
        """Get top n models from search history.

        Args:
            X: Training features
            y: Training labels
            n: Number of top models

        Returns:
            List of (model_name, fitted_model, score) tuples
        """
        if not self.history_:
            raise ValueError("No search history. Run search() first.")

        # Sort by score
        sorted_history = sorted(
            self.history_,
            key=lambda x: x['score'],
            reverse=True
        )

        top_models = []
        seen_configs = set()

        for trial in sorted_history:
            # Create unique config key
            config_key = (trial['model_type'], str(sorted(trial['params'].items())))

            if config_key not in seen_configs:
                seen_configs.add(config_key)

                # Create and fit model
                model_class = get_model_class(trial['model_type'], self.task)
                params = trial['params'].copy()

                # Special handling
                if trial['model_type'] == 'xgboost':
                    params['verbosity'] = 0
                    params['use_label_encoder'] = False
                if trial['model_type'] == 'lightgbm':
                    params['verbose'] = -1

                model = model_class(**params)
                model.fit(X, y)

                top_models.append((
                    trial['model_type'],
                    model,
                    trial['score']
                ))

                if len(top_models) >= n:
                    break

        return top_models
