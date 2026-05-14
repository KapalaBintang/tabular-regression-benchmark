# California Housing Regression Benchmark

A benchmarking and hyperparameter tuning project comparing multiple machine learning approaches for structured tabular regression tasks using the California Housing dataset.

Models compared:

- Neural Network (PyTorch)
- Random Forest
- XGBoost

---

## Project Overview

This project explores the performance differences between deep learning and tree-based ensemble methods on structured tabular data.

The main objective is to:

- Build baseline regression models
- Apply hyperparameter tuning
- Improve model generalization
- Compare performance across different approaches
- Analyze which models work best for tabular datasets

---

## Features

- PyTorch regression model
- Random Forest baseline
- XGBoost benchmark
- Early stopping
- Learning rate scheduler
- Hyperparameter tuning
- Dropout regularization experiments
- L2 weight decay experiments
- GridSearchCV for XGBoost
- Reproducibility with random seed
- Structured experiment comparison

---

## Dataset

This project uses the California Housing Dataset from Scikit-learn.

Dataset characteristics:

- Regression task
- Structured/tabular dataset
- Predicts California housing prices
- 8 numerical input features

Source:

- Scikit-learn `fetch_california_housing`

---

## Neural Network Architecture

Baseline architecture:

```text
128 → 64 → 1
```

Configuration:

- ReLU activation
- Adam optimizer
- MAE loss monitoring
- Learning rate scheduler
- Early stopping
- Dropout regularization
- L2 weight decay

---

## Models Compared

| Model                         | MSE    | MAE    |
| ----------------------------- | ------ | ------ |
| Neural Network (Baseline)     | 0.2701 | 0.3501 |
| Neural Network + Dropout      | 0.2585 | 0.3416 |
| Neural Network + Dropout + L2 | 0.2571 | 0.3429 |
| Random Forest                 | 0.2593 | 0.3318 |
| XGBoost Baseline              | 0.2408 | 0.3287 |
| XGBoost Tuned                 | 0.2002 | 0.2949 |

---

## Hyperparameter Tuning

### Neural Network Experiments

Experiments performed:

- Baseline architecture
- Dropout (0.2)
- L2 weight decay
- Learning rate scheduler
- Early stopping

### XGBoost Grid Search

GridSearchCV was used to find optimal hyperparameters.

Best parameters:

```python
{
  'colsample_bytree': 0.8,
  'learning_rate': 0.05,
  'max_depth': 7,
  'n_estimators': 300,
  'subsample': 0.8
}
```

---

## Key Findings

- XGBoost significantly outperformed Neural Networks on structured tabular data.
- Regularization techniques such as Dropout and L2 weight decay improved Neural Network generalization.
- Hyperparameter tuning substantially improved XGBoost performance.
- Deep learning is not always the best choice for tabular regression tasks.
- Tree-based ensemble methods remain highly effective for structured datasets.

---

## Insights

This project demonstrates that model selection is highly dependent on data characteristics.

Although Neural Networks improved after applying regularization techniques, XGBoost achieved the best performance after hyperparameter tuning.

This highlights an important machine learning insight:

> Deep learning is powerful, but classical machine learning methods can outperform neural networks on structured tabular datasets.

The project also demonstrates the importance of:

- systematic experimentation,
- hyperparameter optimization,
- regularization,
- and proper model comparison.

---

## Tech Stack

- Python
- PyTorch
- Scikit-learn
- XGBoost
- Pandas
- NumPy

---

## Installation

Clone the repository:

```bash
git clone https://github.com/KapalaBintang/tabular-regression-benchmark.git
```

Install dependencies:

```bash
pip install -r requirements.txt
```

---

## Run Experiments

Train Neural Network:

```bash
python train_nn.py
```

Tune Neural Network:

```bash
python tune_nn.py
```

Train Random Forest & Train XGBoost:

```bash
python train_tree_models.py
```

Tune XGBoost:

```bash
python tune_xgboost.py
```

---

## Future Improvements

Possible future improvements:

- Cross-validation experiments
- Feature engineering
- Experiment tracking with MLflow or Weights & Biases
- SHAP explainability analysis
- Model deployment with FastAPI
- Docker containerization
- CI/CD integration
- Automated training pipelines

---

## License

This project is open-source and available under the MIT License.
