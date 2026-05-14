import torch

from utils.seed import set_seed
from utils.dataset import load_data
from utils.metrics import evaluate_regression

from models.tree_model import (
    get_random_forest,
    get_xgboost
)

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

set_seed(42)

data = load_data(device)

rf = get_random_forest()

rf.fit(
    data["X_train_np"],
    data["y_train_np"]
)

rf_prediction = rf.predict(data["X_test_np"])

mse, mae = evaluate_regression(
    data["y_test_np"],
    rf_prediction
)

print("\n===== RANDOM FOREST =====")
print(f"MSE: {mse:.4f}")
print(f"MAE: {mae:.4f}")

# XGBoost

xgb_model = get_xgboost()

xgb_model.fit(
    data["X_train_np"],
    data["y_train_np"]
)

xgb_prediction = xgb_model.predict(
    data["X_test_np"]
)

mse, mae = evaluate_regression(
    data["y_test_np"],
    xgb_prediction
)

print("\n===== XGBOOST =====")
print(f"MSE: {mse:.4f}")
print(f"MAE: {mae:.4f}")
