import pandas as pd
import matplotlib.pyplot as plt
import xgboost

from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_error
)

from sklearn.model_selection import GridSearchCV

from utils.dataset import load_data

from models.tree_model import get_xgboost

import torch

# =========================================================
# DEVICE
# =========================================================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

# =========================================================
# LOAD DATA
# =========================================================

data = load_data(device)

# =========================================================
# EXPERIMENTS
# =========================================================

experiments = [
    {
        "name": "baseline",
        "params": {
            "n_estimators": 100,
            "learning_rate": 0.1,
            "max_depth": 5
        }
    },
    {
        "name": "deeper_tree",
        "params": {
            "n_estimators": 100,
            "learning_rate": 0.1,
            "max_depth": 7
        }
    },
    {
        "name": "low_lr",
        "params": {
            "n_estimators": 300,
            "learning_rate": 0.05,
            "max_depth": 5
        }
    }
]

# =========================================================
# RUN EXPERIMENTS
# =========================================================

results = []

for exp in experiments:

    print(f"\n===== {exp['name']} =====")

    model = get_xgboost(
        **exp["params"]
    )

    model.fit(
        data["X_train_np"],
        data["y_train_np"]
    )

    predictions = model.predict(
        data["X_test_np"]
    )

    mse = mean_squared_error(
        data["y_test_np"],
        predictions
    )

    mae = mean_absolute_error(
        data["y_test_np"],
        predictions
    )

    print(f"MSE: {mse:.4f}")

    print(f"MAE: {mae:.4f}")

    results.append({
        "Model": exp["name"],
        "MSE": mse,
        "MAE": mae
    })

# =========================================================
# SAVE EXPERIMENT RESULT
# =========================================================

results_df = pd.DataFrame(results)

results_df.to_csv(
    "results/xgboost/experiment_results.csv",
    index=False
)

print("\n===== EXPERIMENT RESULTS =====")

print(results_df)

# =========================================================
# GRID SEARCH
# =========================================================

params = {
    "n_estimators": [100, 300],
    "learning_rate": [0.01, 0.05, 0.1],
    "max_depth": [3, 5, 7],
    "subsample": [0.8, 1.0],
    "colsample_bytree": [0.8, 1.0]
}

grid_search = GridSearchCV(
    estimator=get_xgboost(),
    param_grid=params,
    scoring="neg_mean_squared_error",
    cv=3,
    verbose=1,
    n_jobs=-1
)

print("\n===== GRID SEARCH =====")

grid_search.fit(
    data["X_train_np"],
    data["y_train_np"]
)

# =========================================================
# BEST PARAMS
# =========================================================

print("\n===== BEST PARAMETERS =====")

print(grid_search.best_params_)

best_model = grid_search.best_estimator_

# =========================================================
# FINAL EVALUATION
# =========================================================

predictions = best_model.predict(
    data["X_test_np"]
)

mse = mean_squared_error(
    data["y_test_np"],
    predictions
)

mae = mean_absolute_error(
    data["y_test_np"],
    predictions
)

print("\n===== FINAL XGBOOST RESULT =====")

print(f"MSE: {mse:.4f}")

print(f"MAE: {mae:.4f}")

# =========================================================
# SAVE MODEL
# =========================================================

best_model.save_model(
    "results/xgboost/best_xgb_model.json"
)

# =========================================================
# FEATURE IMPORTANCE
# =========================================================

plt.figure(figsize=(10, 6))

xgboost.plot_importance(
    best_model,
    importance_type="gain"
)

plt.title("XGBoost Feature Importance")

plt.savefig(
    "results/xgboost/feature_importance.png"
)

plt.close()

# =========================================================
# SAVE GRID SEARCH RESULT
# =========================================================

grid_df = pd.DataFrame(
    grid_search.cv_results_
)

grid_df.to_csv(
    "results/xgboost/grid_search_results.csv",
    index=False
)
