import torch
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


def load_data(device):

    data = fetch_california_housing()

    X = data.data
    y = data.target

    # split
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )

    X_train, X_val, y_train, y_val = train_test_split(
        X_train,
        y_train,
        test_size=0.25,
        random_state=42
    )

    # save numpy version
    X_train_np = X_train.copy()
    X_test_np = X_test.copy()
    y_train_np = y_train.copy()
    y_test_np = y_test.copy()

    # scaling
    scaler = StandardScaler()

    X_train = scaler.fit_transform(X_train)
    X_val = scaler.transform(X_val)
    X_test = scaler.transform(X_test)

    # tensor
    X_train = torch.tensor(X_train, dtype=torch.float32).to(device)
    X_val = torch.tensor(X_val, dtype=torch.float32).to(device)
    X_test = torch.tensor(X_test, dtype=torch.float32).to(device)

    y_train = torch.tensor(y_train, dtype=torch.float32).view(-1, 1).to(device)
    y_val = torch.tensor(y_val, dtype=torch.float32).view(-1, 1).to(device)
    y_test = torch.tensor(y_test, dtype=torch.float32).view(-1, 1).to(device)

    return {
        "X_train": X_train,
        "X_val": X_val,
        "X_test": X_test,
        "y_train": y_train,
        "y_val": y_val,
        "y_test": y_test,
        "X_train_np": X_train_np,
        "X_test_np": X_test_np,
        "y_train_np": y_train_np,
        "y_test_np": y_test_np,
    }
