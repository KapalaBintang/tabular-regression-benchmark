from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor


def get_random_forest():

    return RandomForestRegressor(
        n_estimators=100,
        random_state=42
    )


def get_xgboost(
    n_estimators=100,
    learning_rate=0.1,
    max_depth=5,
    subsample=1.0,
    colsample_bytree=1.0
):

    return XGBRegressor(
        n_estimators=n_estimators,
        learning_rate=learning_rate,
        max_depth=max_depth,
        subsample=subsample,
        colsample_bytree=colsample_bytree,
        random_state=42
    )
