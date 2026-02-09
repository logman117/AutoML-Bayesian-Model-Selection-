# AutoML Library with Bayesian Model Selection

A comprehensive AutoML library that automates the entire machine learning pipeline — from raw data to optimized models. Uses Bayesian optimization (Optuna) for intelligent hyperparameter tuning across multiple model types, with automated feature engineering and ensemble methods.

## Development Philosophy

### Test-Driven Development (TDD)
This project follows strict TDD principles with 99 comprehensive tests covering:
- AutoML core API (fit/predict/score workflow)
- Bayesian model search correctness
- Feature engineering pipeline validation
- Ensemble method mechanisms (voting, stacking, blending)
- Overfitting prevention (nested CV, holdout validation, seed stability)

### Bayesian Optimization
All hyperparameter tuning uses Optuna's Tree-structured Parzen Estimator (TPE):
- Intelligent search space exploration across 8 model types
- Time-budget-aware optimization
- Trial history tracking and convergence monitoring
- Cross-validation within the search loop

### Hardware Optimization
Optimized for RTX 5090 FE and Intel Core Ultra 9 285K:
- XGBoost/LightGBM GPU acceleration support via `use_gpu` parameter
- Parallel cross-validation and model evaluation across 24 CPU cores (`n_jobs=-1`)
- Parallel feature engineering with joblib

## Features

- **Automated Model Selection** — Searches across Random Forest, XGBoost, LightGBM, Logistic Regression, Gradient Boosting, Extra Trees, KNN, and SVM
- **Bayesian Hyperparameter Optimization** — Optuna TPE sampler with configurable trial budgets and time limits
- **Automated Feature Engineering** — Squared, log, sqrt transformations plus interaction features with automatic constant removal
- **Ensemble Methods** — Voting (hard/soft), stacking (with meta-learner), and blending
- **Overfitting Prevention** — Nested cross-validation, holdout validation, multi-seed stability testing
- **sklearn-Compatible API** — Standard fit/predict/predict_proba/score interface
- **Reproducible Results** — Full random state control across all components

## Project Structure

```
├── .gitignore
├── LICENSE
├── README.md
├── requirements.txt
├── main.py                        # Benchmarks and demos
├── src/
│   ├── __init__.py
│   ├── automl/
│   │   ├── __init__.py
│   │   ├── core.py                # Main AutoML class (fit/predict/score)
│   │   ├── search.py              # ModelSearcher (Optuna Bayesian optimization)
│   │   └── ensemble.py            # AutoEnsemble (voting, stacking, blending)
│   └── features/
│       ├── __init__.py
│       └── engineering.py         # AutoFeatureEngineer (transformations + interactions)
├── tests/
│   ├── __init__.py
│   ├── conftest.py
│   ├── test_automl_core.py        # AutoML API tests
│   ├── test_ensemble.py           # Ensemble method tests
│   ├── test_feature_engineering.py # Feature engineering tests
│   ├── test_model_search.py       # Bayesian search tests
│   └── test_overfitting.py        # Overfitting prevention tests
└── results/                       (gitignored)
```

## Getting Started

### Prerequisites
- Python 3.10+
- CUDA Toolkit 12.x (optional, for GPU acceleration)

### Installation
```bash
pip install -r requirements.txt
```

### Quick Start
```python
from src.automl.core import AutoML

# Initialize AutoML
automl = AutoML(
    task='classification',
    time_budget=60,
    n_trials=30,
    metric='accuracy',
    random_state=42
)

# Fit on data
automl.fit(X_train, y_train)

# Get best model
print(f"Best model: {automl.best_model_name_}")
print(f"Best score: {automl.best_score_:.4f}")

# Predict
predictions = automl.predict(X_test)
```

### Running Tests
```bash
pytest tests/ -v
pytest tests/ -v --cov=src --cov-report=html
```

### Running Benchmarks
```bash
python main.py
```

## Benchmark Results

### Classification Benchmarks
| Dataset | Best Model | CV Score | Test Accuracy | Train-Test Gap |
|---------|------------|----------|---------------|----------------|
| **Iris** | Logistic Regression | 0.9667 | 1.0000 | -0.017 |
| **Breast Cancer** | LightGBM | 0.9692 | 0.9737 | 0.026 |
| **Wine** | Extra Trees | 0.9857 | 1.0000 | -0.014 |

### Regression Benchmarks
| Dataset | Best Model | Test R2 | Test RMSE |
|---------|------------|---------|-----------|
| **California Housing** | LightGBM | 0.8642 | 0.4010 |

### Nested Cross-Validation (Breast Cancer)
| Fold | Test Score | Best Model |
|------|------------|------------|
| 1 | 0.9737 | LightGBM |
| 2 | 0.9825 | LightGBM |
| 3 | 0.9561 | LightGBM |
| 4 | 0.9737 | Gradient Boosting |
| 5 | 0.9558 | LightGBM |
| **Mean** | **0.9683** | - |
| **Std** | **0.0106** | - |

### Feature Engineering Impact
- Original features: 5
- Engineered features: 30
- Accuracy improvement: 87.5% → 92.5%

### Ensemble Methods
| Method | Test Accuracy |
|--------|---------------|
| Best Single Model | 0.9737 |
| Voting Ensemble | 0.9649 |
| Stacking Ensemble | 0.9737 |

## Overfitting Prevention

### AutoML Overfitting Risks
- Many models tried = selection bias
- Simple CV leaks test information during search
- Auto-generated features may not generalize
- Always use nested CV or separate holdout

### Prevention Strategy
- **Nested Cross-Validation** — Outer CV for unbiased performance estimates, inner CV for model selection
- **Holdout Validation** — Train-test gap < 10% enforced
- **Multi-Seed Stability** — Model selection consistent across 5 random seeds
- **Feature Engineering Validation** — Engineered features tested for generalization
- **CV Integrity Checks** — No information leakage between folds

## Test Results

- **99 tests passing** (0 failures)
- Full TDD implementation with comprehensive test coverage
- All overfitting prevention tests passing

### Test Breakdown
| Test File | Tests | Coverage |
|-----------|-------|----------|
| `test_automl_core.py` | 32 | Core API, fit/predict/score, reproducibility |
| `test_ensemble.py` | 18 | Voting, stacking, blending, weighted, regression |
| `test_feature_engineering.py` | 20 | Transformations, interactions, consistency, parallel |
| `test_model_search.py` | 18 | Search space, Bayesian optimization, model selection |
| `test_overfitting.py` | 11 | Nested CV, holdout, stability, regularization |

## Skills Demonstrated

### Machine Learning
- Automated model selection and hyperparameter tuning
- Bayesian optimization with Optuna (TPE sampler)
- Ensemble learning (voting, stacking, blending)
- Automated feature engineering and selection
- Nested cross-validation for unbiased evaluation

### Software Engineering
- Test-driven development (99 tests)
- sklearn-compatible library design (BaseEstimator pattern)
- Parallel processing with joblib
- Reproducible experiments with random state control

### Python Ecosystem
- scikit-learn, XGBoost, LightGBM
- Optuna for Bayesian optimization
- NumPy, Pandas for data manipulation
- pytest for comprehensive testing

## Author

Logan — AI/ML Engineer

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
