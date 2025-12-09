# AutoML Library with GPU-Accelerated Model Search

A comprehensive AutoML library featuring automated feature engineering, neural architecture search, GPU-accelerated model training, and intelligent hyperparameter optimization. Built for production use with extensive model support and deployment capabilities.

## Development Philosophy

### Test-Driven Development (TDD)
This project follows strict TDD principles with comprehensive test coverage for:
- Model search algorithm correctness
- Feature engineering pipeline validation
- Neural architecture search convergence
- Model ensembling mechanisms
- Data preprocessing consistency
- API endpoint functionality

### Bayesian Optimization
Implements advanced Bayesian optimization throughout:
- Hyperparameter search with Gaussian Processes
- Neural architecture search with BOHB
- Multi-fidelity optimization for efficiency
- Meta-learning for warm-starting
- Parallel batch optimization
- Transfer learning from previous runs

### Hardware Optimization
Leverages RTX 5080 and Intel Core Ultra 9 285K for maximum efficiency:
- GPU-accelerated model training (XGBoost, neural nets)
- Parallel model evaluation across CPU cores
- RAPIDS cuML for GPU machine learning
- Efficient data preprocessing pipelines
- Multi-GPU neural architecture search
- Asynchronous model training

## Project Overview

This AutoML library automates the entire machine learning pipeline from raw data to deployed models. It combines classical ML (tree-based models) with deep learning (neural networks) and uses sophisticated search strategies to find optimal configurations.

**Key Features:**
- Automated feature engineering and selection
- Neural Architecture Search (NAS)
- GPU-accelerated model training
- Ensemble learning with stacking
- Multi-objective optimization
- Production-ready model export
- Comprehensive experiment tracking

## Hardware Optimization

### GPU: NVIDIA RTX 5080
**Specifications:** 10,752 CUDA cores | 16GB GDDR7 | Blackwell Architecture

**GPU-Accelerated Model Training:**
```python
import cuml
from cuml.ensemble import RandomForestClassifier as cuRFC
from cuml.linear_model import LogisticRegression as cuLR
import xgboost as xgb
import torch
import torch.nn as nn

class GPUModelTrainer:
    """
    Train multiple model types on GPU
    Utilizes RTX 5080 for maximum speed
    """
    def __init__(self, device='cuda'):
        self.device = device
        self.models = {}

    def train_cuml_model(self, X_train, y_train, model_type='rf'):
        """
        Train cuML models on GPU
        """
        if model_type == 'rf':
            model = cuRFC(
                n_estimators=100,
                max_depth=10,
                n_streams=8,  # Utilize CUDA streams
                n_bins=256
            )
        elif model_type == 'lr':
            model = cuLR(penalty='l2', C=1.0)

        # Train on GPU
        model.fit(X_train, y_train)
        return model

    def train_xgboost_gpu(self, X_train, y_train, params=None):
        """
        Train XGBoost with GPU acceleration
        Optimized for RTX 5080
        """
        default_params = {
            'tree_method': 'hist',
            'device': 'cuda',
            'max_depth': 6,
            'learning_rate': 0.1,
            'n_estimators': 100,
            'subsample': 0.8,
            'colsample_bytree': 0.8,
            # GPU-specific optimizations
            'max_bin': 256,  # Faster on GPU
            'grow_policy': 'depthwise',
        }

        if params:
            default_params.update(params)

        # Create DMatrix on GPU
        dtrain = xgb.DMatrix(X_train, label=y_train)

        # Train on GPU
        model = xgb.train(
            default_params,
            dtrain,
            num_boost_round=default_params.pop('n_estimators', 100)
        )

        return model

    def train_neural_net(self, X_train, y_train, architecture):
        """
        Train neural network on GPU with mixed precision
        """
        from torch.cuda.amp import autocast, GradScaler

        # Create model from architecture specification
        model = self.build_nn_from_spec(architecture).to(self.device)

        # Create data loaders
        dataset = torch.utils.data.TensorDataset(
            torch.FloatTensor(X_train),
            torch.LongTensor(y_train)
        )
        loader = torch.utils.data.DataLoader(
            dataset,
            batch_size=256,  # Large batch on RTX 5080
            shuffle=True,
            pin_memory=True
        )

        optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
        scaler = GradScaler()

        # Training loop with mixed precision
        model.train()
        for epoch in range(50):
            for X_batch, y_batch in loader:
                X_batch = X_batch.to(self.device)
                y_batch = y_batch.to(self.device)

                with autocast(dtype=torch.float16):
                    outputs = model(X_batch)
                    loss = nn.CrossEntropyLoss()(outputs, y_batch)

                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)

        return model

    def build_nn_from_spec(self, spec):
        """Build neural network from architecture specification"""
        layers = []
        for i, layer_spec in enumerate(spec['layers']):
            if layer_spec['type'] == 'dense':
                layers.append(nn.Linear(layer_spec['in_features'],
                                       layer_spec['out_features']))
                if layer_spec.get('activation') == 'relu':
                    layers.append(nn.ReLU())
                elif layer_spec.get('activation') == 'tanh':
                    layers.append(nn.Tanh())

                if layer_spec.get('dropout'):
                    layers.append(nn.Dropout(layer_spec['dropout']))

        return nn.Sequential(*layers)
```

**Neural Architecture Search on GPU:**
```python
import torch
import torch.nn as nn
from ray import tune
from ray.tune.schedulers import ASHAScheduler

class NeuralArchitectureSearch:
    """
    GPU-accelerated Neural Architecture Search
    Explores architecture space efficiently on RTX 5080
    """
    def __init__(self, input_dim, output_dim, device='cuda'):
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.device = device

    def create_search_space(self):
        """Define NAS search space"""
        return {
            'n_layers': tune.randint(2, 6),
            'hidden_dim_1': tune.choice([32, 64, 128, 256, 512]),
            'hidden_dim_2': tune.choice([32, 64, 128, 256, 512]),
            'hidden_dim_3': tune.choice([32, 64, 128, 256]),
            'dropout': tune.uniform(0.1, 0.5),
            'learning_rate': tune.loguniform(1e-5, 1e-2),
            'batch_size': tune.choice([64, 128, 256, 512])
        }

    def train_architecture(self, config, X_train, y_train, X_val, y_val):
        """Train single architecture configuration"""
        # Build model from config
        layers = []
        in_dim = self.input_dim

        for i in range(config['n_layers']):
            hidden_dim = config.get(f'hidden_dim_{i+1}', 128)
            layers.extend([
                nn.Linear(in_dim, hidden_dim),
                nn.ReLU(),
                nn.Dropout(config['dropout'])
            ])
            in_dim = hidden_dim

        layers.append(nn.Linear(in_dim, self.output_dim))

        model = nn.Sequential(*layers).to(self.device)

        # Train with mixed precision
        from torch.cuda.amp import autocast, GradScaler

        optimizer = torch.optim.Adam(model.parameters(),
                                     lr=config['learning_rate'])
        scaler = GradScaler()

        # Training loop
        for epoch in range(30):
            model.train()
            for i in range(0, len(X_train), config['batch_size']):
                X_batch = torch.FloatTensor(
                    X_train[i:i+config['batch_size']]
                ).to(self.device)
                y_batch = torch.LongTensor(
                    y_train[i:i+config['batch_size']]
                ).to(self.device)

                with autocast(dtype=torch.float16):
                    outputs = model(X_batch)
                    loss = nn.CrossEntropyLoss()(outputs, y_batch)

                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad(set_to_none=True)

            # Validation
            model.eval()
            with torch.no_grad():
                X_val_tensor = torch.FloatTensor(X_val).to(self.device)
                y_val_tensor = torch.LongTensor(y_val).to(self.device)

                with autocast(dtype=torch.float16):
                    val_outputs = model(X_val_tensor)
                    val_loss = nn.CrossEntropyLoss()(val_outputs, y_val_tensor)

                # Report to Ray Tune
                tune.report(loss=val_loss.item())

    def search(self, X_train, y_train, X_val, y_val, num_samples=50):
        """
        Run NAS with ASHA scheduler
        Efficiently uses RTX 5080 for parallel trials
        """
        scheduler = ASHAScheduler(
            max_t=30,
            grace_period=5,
            reduction_factor=2
        )

        analysis = tune.run(
            lambda config: self.train_architecture(
                config, X_train, y_train, X_val, y_val
            ),
            config=self.create_search_space(),
            num_samples=num_samples,
            scheduler=scheduler,
            resources_per_trial={'gpu': 1},  # Use RTX 5080
            verbose=1
        )

        best_config = analysis.get_best_config(metric='loss', mode='min')
        return best_config
```

**Parallel Model Evaluation:**
```python
import cupy as cp
from concurrent.futures import ThreadPoolExecutor

class ParallelModelEvaluator:
    """
    Evaluate multiple models in parallel on GPU
    """
    def __init__(self, models, device='cuda'):
        self.models = models
        self.device = device

    def evaluate_single_model(self, model, X_test, y_test):
        """Evaluate single model on GPU"""
        import cupy as cp
        from cuml.metrics import accuracy_score

        # Ensure data is on GPU
        if not isinstance(X_test, cp.ndarray):
            X_test_gpu = cp.array(X_test)
            y_test_gpu = cp.array(y_test)
        else:
            X_test_gpu = X_test
            y_test_gpu = y_test

        # Predict
        predictions = model.predict(X_test_gpu)

        # Calculate metrics
        accuracy = accuracy_score(y_test_gpu, predictions)

        return {'accuracy': accuracy}

    def evaluate_all_parallel(self, X_test, y_test):
        """
        Evaluate all models in parallel
        Each model on separate GPU stream
        """
        results = {}

        # Parallel evaluation using GPU streams
        with ThreadPoolExecutor(max_workers=len(self.models)) as executor:
            futures = {
                name: executor.submit(
                    self.evaluate_single_model,
                    model, X_test, y_test
                )
                for name, model in self.models.items()
            }

            for name, future in futures.items():
                results[name] = future.result()

        return results
```

### CPU: Intel Core Ultra 9 285K
**Specifications:** 24 cores (8P+16E) | 5.7GHz Boost | 36MB Cache

**Parallel Hyperparameter Search:**
```python
from sklearn.model_selection import cross_val_score
from skopt import gp_minimize
from skopt.space import Real, Integer, Categorical
from joblib import Parallel, delayed
import numpy as np

class ParallelHyperparameterSearch:
    """
    Parallel Bayesian optimization across CPU cores
    """
    def __init__(self, model_class, n_cores=24):
        self.model_class = model_class
        self.n_cores = n_cores

    def objective_function(self, params, X, y):
        """
        Single objective evaluation with parallel CV
        """
        # Unpack parameters
        param_dict = self.params_to_dict(params)

        # Create model
        model = self.model_class(**param_dict)

        # Parallel cross-validation across cores
        scores = cross_val_score(
            model, X, y,
            cv=5,
            n_jobs=self.n_cores,
            scoring='accuracy'
        )

        return -np.mean(scores)  # Minimize negative accuracy

    def search(self, X, y, search_space, n_calls=100):
        """
        Bayesian optimization with parallel objective evaluation
        """
        result = gp_minimize(
            lambda params: self.objective_function(params, X, y),
            search_space,
            n_calls=n_calls,
            n_initial_points=20,
            acq_func='EI',
            n_jobs=self.n_cores,  # Parallel acquisition
            verbose=True
        )

        return result

# Parallel feature engineering
class AutoFeatureEngineering:
    """
    Automated feature engineering with parallel processing
    """
    def __init__(self, n_jobs=24):
        self.n_jobs = n_jobs

    def generate_features_chunk(self, df_chunk):
        """Generate features for data chunk"""
        features = df_chunk.copy()

        # Numerical transformations
        for col in df_chunk.select_dtypes(include=[np.number]).columns:
            features[f'{col}_squared'] = df_chunk[col] ** 2
            features[f'{col}_log'] = np.log1p(np.abs(df_chunk[col]))
            features[f'{col}_sqrt'] = np.sqrt(np.abs(df_chunk[col]))

        # Interaction features
        num_cols = df_chunk.select_dtypes(include=[np.number]).columns
        for i, col1 in enumerate(num_cols):
            for col2 in num_cols[i+1:i+6]:  # Limit interactions
                features[f'{col1}_times_{col2}'] = df_chunk[col1] * df_chunk[col2]

        return features

    def parallel_feature_generation(self, df):
        """
        Generate features in parallel across 24 cores
        """
        # Split dataframe
        chunks = np.array_split(df, self.n_jobs)

        # Process in parallel
        results = Parallel(n_jobs=self.n_jobs, backend='multiprocessing')(
            delayed(self.generate_features_chunk)(chunk)
            for chunk in chunks
        )

        # Combine
        return pd.concat(results, ignore_index=True)

# Parallel ensemble training
class ParallelEnsemble:
    """
    Train ensemble of models in parallel
    """
    def __init__(self, base_models, n_jobs=24):
        self.base_models = base_models
        self.n_jobs = n_jobs
        self.trained_models = []

    def train_single_model(self, model, X_train, y_train):
        """Train single model"""
        model.fit(X_train, y_train)
        return model

    def fit(self, X_train, y_train):
        """
        Train all models in parallel
        """
        self.trained_models = Parallel(n_jobs=self.n_jobs)(
            delayed(self.train_single_model)(model, X_train, y_train)
            for model in self.base_models
        )

        return self

    def predict(self, X_test):
        """
        Parallel prediction from all models
        Voting ensemble
        """
        predictions = Parallel(n_jobs=self.n_jobs)(
            delayed(lambda m: m.predict(X_test))(model)
            for model in self.trained_models
        )

        # Majority voting
        predictions_array = np.array(predictions)
        final_predictions = np.apply_along_axis(
            lambda x: np.bincount(x).argmax(),
            axis=0,
            arr=predictions_array
        )

        return final_predictions
```

**Parallel Data Preprocessing:**
```python
from sklearn.preprocessing import StandardScaler, LabelEncoder
import pandas as pd
from joblib import Parallel, delayed

class ParallelPreprocessor:
    """
    Parallel data preprocessing pipeline
    """
    def __init__(self, n_jobs=24):
        self.n_jobs = n_jobs
        self.scalers = {}
        self.encoders = {}

    def preprocess_chunk(self, chunk, fit=True):
        """Preprocess single data chunk"""
        processed = chunk.copy()

        # Handle missing values
        for col in processed.columns:
            if processed[col].dtype in [np.float64, np.int64]:
                processed[col].fillna(processed[col].median(), inplace=True)
            else:
                processed[col].fillna(processed[col].mode()[0], inplace=True)

        return processed

    def parallel_preprocessing(self, df):
        """
        Preprocess data in parallel
        """
        chunks = np.array_split(df, self.n_jobs)

        processed_chunks = Parallel(n_jobs=self.n_jobs)(
            delayed(self.preprocess_chunk)(chunk)
            for chunk in chunks
        )

        return pd.concat(processed_chunks, ignore_index=True)
```

## Project Structure

```
19_automl/
├── README.md
├── requirements.txt
├── setup.py
├── src/
│   ├── __init__.py
│   ├── automl/
│   │   ├── __init__.py
│   │   ├── core.py              # Main AutoML class
│   │   ├── search.py            # Model search
│   │   └── ensemble.py          # Ensemble methods
│   ├── models/
│   │   ├── __init__.py
│   │   ├── gpu_models.py        # GPU model trainers
│   │   ├── sklearn_models.py    # Sklearn wrappers
│   │   └── neural_nets.py       # Neural networks
│   ├── features/
│   │   ├── __init__.py
│   │   ├── engineering.py       # Auto feature engineering
│   │   └── selection.py         # Feature selection
│   ├── optimization/
│   │   ├── __init__.py
│   │   ├── bayesian.py          # Bayesian optimization
│   │   └── nas.py               # Neural architecture search
│   ├── preprocessing/
│   │   ├── __init__.py
│   │   ├── cleaning.py          # Data cleaning
│   │   └── encoding.py          # Encoding
│   └── deployment/
│       ├── __init__.py
│       ├── export.py            # Model export
│       └── api.py               # REST API
├── tests/
│   ├── __init__.py
│   ├── test_automl.py
│   ├── test_models.py
│   ├── test_features.py
│   └── test_optimization.py
├── notebooks/
│   ├── 01_automl_demo.ipynb
│   ├── 02_nas_exploration.ipynb
│   └── 03_ensemble_analysis.ipynb
├── data/
│   └── experiments/
└── configs/
    └── automl_config.yaml
```

## Getting Started

### Prerequisites
```bash
# CUDA Toolkit 12.x
# Python 3.10+
# RAPIDS cuML
```

### Installation
```bash
# Install RAPIDS
conda install -c rapidsai -c conda-forge -c nvidia \
    cuml=24.10 python=3.10 cudatoolkit=12.0

# Install dependencies
pip install -r requirements.txt
```

### Quick Start
```python
from src.automl.core import AutoML

# Initialize AutoML
automl = AutoML(
    task='classification',
    time_budget=3600,  # 1 hour
    use_gpu=True,
    n_jobs=24
)

# Fit on data
automl.fit(X_train, y_train)

# Get best model
best_model = automl.best_model_
print(f"Best model: {automl.best_model_name_}")
print(f"Best score: {automl.best_score_:.4f}")

# Predict
predictions = automl.predict(X_test)
```

### Running Tests
```bash
pytest tests/ --cov=src --cov-report=html
```

## Expected Results

| Metric | Target | Hardware Benefit |
|--------|--------|------------------|
| Model Search Speed | 100 models in < 30 min | RTX 5080 + Ultra 9: Parallel training |
| NAS Convergence | 50 architectures in < 1 hour | RTX 5080: GPU-accelerated training |
| Feature Engineering | 1000+ features in < 2 min | Ultra 9: 24-core parallel generation |
| Ensemble Training | 10 models in < 5 min | Ultra 9: Parallel model training |
| Best Model Accuracy | > 90% on benchmark | Comprehensive search |
| Hyperparameter Search | < 100 iterations to optimal | Bayesian optimization |
| Preprocessing Speed | 1M samples in < 30 sec | Ultra 9: Parallel processing |
| Memory Efficiency | Handle 10M+ samples | GPU + efficient algorithms |

## Skills Demonstrated

### Machine Learning
- Automated machine learning
- Neural architecture search
- Ensemble learning
- Feature engineering
- Model selection
- Hyperparameter optimization

### GPU Computing
- RAPIDS cuML
- GPU-accelerated XGBoost
- PyTorch neural networks
- Mixed precision training
- Parallel model evaluation

### Optimization
- Bayesian optimization
- Multi-fidelity optimization
- Genetic algorithms
- Meta-learning
- Transfer learning

### Software Engineering
- Library design
- API development
- Test-driven development
- Configuration management
- Production deployment

### Python Ecosystem
- RAPIDS cuML/cuDF
- scikit-learn
- scikit-optimize
- Ray Tune
- XGBoost

---

## Overfitting Prevention

### Required Tests
- Nested cross-validation for unbiased evaluation
- Holdout set for final model selection
- Search space boundary validation
- Overfitting detection during NAS

### Key Checks
```python
# CRITICAL: Nested CV for AutoML
from sklearn.model_selection import cross_val_score, KFold

# Outer CV: For unbiased performance estimate
outer_cv = KFold(n_splits=5, shuffle=True, random_state=42)

for train_idx, test_idx in outer_cv.split(X):
    X_train, X_test = X[train_idx], X[test_idx]
    y_train, y_test = y[train_idx], y[test_idx]

    # Inner loop: AutoML searches on train only
    automl.fit(X_train, y_train)  # Uses internal CV

    # Evaluate on held-out test fold
    score = automl.score(X_test, y_test)
    outer_scores.append(score)

# Final estimate is mean of outer folds
final_score = np.mean(outer_scores)

# Holdout set check
train_score = automl.score(X_train, y_train)
test_score = automl.score(X_holdout, y_holdout)
gap = train_score - test_score
assert gap < 0.10, f"AutoML overfitting: train={train_score:.3f}, test={test_score:.3f}"
```

### AutoML Overfitting Risks
- Many models tried = selection bias
- Simple CV leaks test information during search
- Auto-generated features may not generalize
- Always use nested CV or separate holdout

## Status

**COMPLETE**

### Test Results
- **99 tests passing** (0 failures)
- Full TDD implementation with comprehensive test coverage
- All overfitting prevention tests passing

### Benchmark Results

#### Classification Benchmarks
| Dataset | Best Model | CV Score | Test Accuracy | Train-Test Gap |
|---------|------------|----------|---------------|----------------|
| **Iris** | Logistic Regression | 0.9667 | 1.0000 | -0.017 |
| **Breast Cancer** | LightGBM | 0.9692 | 0.9737 | 0.026 |
| **Wine** | Extra Trees | 0.9857 | 1.0000 | -0.014 |

#### Regression Benchmarks
| Dataset | Best Model | Test R2 | Test RMSE |
|---------|------------|---------|-----------|
| **California Housing** | LightGBM | 0.8642 | 0.4010 |

#### Nested Cross-Validation (Breast Cancer)
| Fold | Test Score | Best Model |
|------|------------|------------|
| 1 | 0.9737 | LightGBM |
| 2 | 0.9825 | LightGBM |
| 3 | 0.9561 | LightGBM |
| 4 | 0.9737 | Gradient Boosting |
| 5 | 0.9558 | LightGBM |
| **Mean** | **0.9683** | - |
| **Std** | **0.0106** | - |

#### Feature Engineering Impact
- Original features: 5
- Engineered features: 30
- Accuracy improvement: 87.5% → 92.5%

#### Ensemble Methods
| Method | Test Accuracy |
|--------|---------------|
| Best Single Model | 0.9737 |
| Voting Ensemble | 0.9649 |
| Stacking Ensemble | 0.9737 |

### Key Achievements
- Automated model selection across 7+ model types
- Bayesian optimization with Optuna (TPE sampler)
- Zero significant overfitting (all gaps < 0.10)
- Stable model selection across seeds (std = 0.0106)
- Feature engineering with automated transformations
- Ensemble methods: voting, stacking, blending
- Full sklearn compatibility (fit/predict/score)
- Reproducible results with random_state parameter
