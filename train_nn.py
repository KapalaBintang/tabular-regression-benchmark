import torch
import torch.nn as nn

from torch.utils.data import TensorDataset, DataLoader

from utils.seed import set_seed
from utils.dataset import load_data
from utils.plotting import plot_losses
from utils.metrics import evaluate_regression

from models.neural_network import CaliforniaHousePriceModel
device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

set_seed(42)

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

model = CaliforniaHousePriceModel(
    input_size=8
).to(device)

criterion = nn.MSELoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.001,
    weight_decay=1e-4
)

scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode="min",
    patience=5,
    factor=0.5
)

epochs = 100
patience = 10
no_improve = 0


best_val_loss = float("inf")

train_losses = []
val_losses = []

for epoch in range(epochs):

    model.train()

    total_train_loss = 0

    for batch_X, batch_y in loader:

        optimizer.zero_grad()

        predictions = model(batch_X)

        loss = criterion(predictions, batch_y)

        loss.backward()

        optimizer.step()

        total_train_loss += loss.item()

    avg_train_loss = total_train_loss / len(loader)

    model.eval()

    with torch.no_grad():

        val_predictions = model(data["X_val"])

        val_loss = criterion(
            val_predictions,
            data["y_val"]
        )

        lossMSE, lossMAE = evaluate_regression(data["y_val"], val_predictions)

    scheduler.step(val_loss.item())

    train_losses.append(avg_train_loss)
    val_losses.append(val_loss.item())

    if val_loss.item() < best_val_loss:

        best_val_loss = val_loss.item()

        torch.save(
            model.state_dict(),
            "results/best_deep_model.pth"
        )

        no_improve = 0

    else:
        no_improve += 1

        if no_improve >= patience:
            print(f"Early stopping at epoch {epoch+1}")
            break

    if (epoch + 1) % 10 == 0:

        current_lr = optimizer.param_groups[0]["lr"]

        print(
            f"Epoch {epoch+1} | "
            f"LR: {current_lr:.6f} | "
            f"Loss (MAE): {lossMAE:.4f} | "
            f"Train Loss: {avg_train_loss:.4f} | "
            f"Val Loss: {val_loss.item():.4f}"
        )


plot_losses(train_losses, val_losses)


model.load_state_dict(
    torch.load(
        "results/best_deep_model.pth"
    )
)

model.eval()

with torch.no_grad():

    optimizer.zero_grad()

    predictions = model(data["X_test"])

    loss = criterion(predictions, data["y_test"])

    lossMSE, lossMAE = evaluate_regression(data["y_test"], predictions)

    print(f"Test Loss: {loss.item():.4f} |"
          f"Test Loss (MAE): {lossMAE:.4f} |"
          )
