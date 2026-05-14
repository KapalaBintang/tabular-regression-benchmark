import torch
import torch.nn as nn

from torch.utils.data import (
    TensorDataset,
    DataLoader
)

from utils.dataset import load_data
from utils.seed import set_seed


# =========================================================
# DEVICE
# =========================================================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

set_seed(42)

# =========================================================
# DATA
# =========================================================

data = load_data(device)

dataset = TensorDataset(
    data["X_train"],
    data["y_train"]
)

loader = DataLoader(
    dataset,
    batch_size=32,
    shuffle=True
)

# =========================================================
# EXPERIMENT CONFIG
# =========================================================

experiments = [
    {
        "name": "baseline",
        "dropout": 0.0,
        "weight_decay": 0.0

    },
    {
        "name": "dropout_0.2",
        "dropout": 0.2,
        "weight_decay": 0.0
    },
    {
        "name": "dropout_l2",
        "dropout": 0.2,
        "weight_decay": 1e-4
    }
]

# =========================================================
# MODEL
# =========================================================


class TunedNN(nn.Module):

    def __init__(self, dropout=0.0):

        super().__init__()

        self.fc1 = nn.Linear(8, 128)

        self.dropout1 = nn.Dropout(dropout)

        self.fc2 = nn.Linear(128, 64)

        self.dropout2 = nn.Dropout(dropout)

        self.fc3 = nn.Linear(64, 1)

    def forward(self, x):

        x = torch.relu(self.fc1(x))

        x = self.dropout1(x)

        x = torch.relu(self.fc2(x))

        x = self.dropout2(x)

        x = self.fc3(x)

        return x

# =========================================================
# TRAIN FUNCTION
# =========================================================


def train_model(config):

    print(f"\n===== {config['name']} =====\n")

    model = TunedNN(
        dropout=config["dropout"]
    ).to(device)

    criterion = nn.MSELoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=0.001,
        weight_decay=config["weight_decay"]
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        patience=5,
        factor=0.5
    )

    best_val_loss = float("inf")

    patience = 10

    no_improve = 0

    epochs = 100

    for epoch in range(epochs):

        # =========================
        # TRAIN
        # =========================

        model.train()

        total_loss = 0

        for batch_X, batch_y in loader:

            optimizer.zero_grad()

            predictions = model(batch_X)

            loss = criterion(
                predictions,
                batch_y
            )

            loss.backward()

            optimizer.step()

            total_loss += loss.item()

        avg_train_loss = total_loss / len(loader)

        # =========================
        # VALIDATION
        # =========================

        model.eval()

        with torch.no_grad():

            val_predictions = model(
                data["X_val"]
            )

            val_loss = criterion(
                val_predictions,
                data["y_val"]
            )

            val_mae = torch.mean(
                torch.abs(
                    val_predictions - data["y_val"]
                )
            )

        scheduler.step(val_loss)

        # =========================
        # SAVE BEST
        # =========================

        if val_loss.item() < best_val_loss:

            best_val_loss = val_loss.item()

            no_improve = 0

            torch.save(
                model.state_dict(),
                f"results/nn/{config['name']}.pth"
            )

        else:

            no_improve += 1

        # =========================
        # PRINT
        # =========================

        if (epoch + 1) % 10 == 0:

            lr = optimizer.param_groups[0]["lr"]

            print(
                f"Epoch {epoch+1} | "
                f"Train Loss: {avg_train_loss:.4f} | "
                f"Validation Loss: {val_loss.item():.4f} | "
                f"Validation MAE: {val_mae.item():.4f} | "
                f"LR: {lr}"
            )

        # =========================
        # EARLY STOPPING
        # =========================

        if no_improve >= patience:

            print(
                f"\nEarly stopping at epoch {epoch+1}"
            )

            break

    # =====================================================
    # TEST
    # =====================================================

    model.load_state_dict(
        torch.load(
            f"results/nn/{config['name']}.pth"
        )
    )

    model.eval()

    with torch.no_grad():

        predictions = model(data["X_test"])

        test_loss = criterion(
            predictions,
            data["y_test"]
        )

        test_mae = torch.mean(
            torch.abs(
                predictions - data["y_test"]
            )
        )

    print(f"\n===== {config['name']} RESULT =====")

    print(f"Test Loss: {test_loss.item():.4f}")

    print(f"Test MAE: {test_mae.item():.4f}")

# =========================================================
# RUN ALL EXPERIMENTS
# =========================================================


for config in experiments:

    train_model(config)
