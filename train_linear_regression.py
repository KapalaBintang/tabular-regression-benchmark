import torch
from utils.dataset import load_data
from models.regression_model import LinearRegressionModel
from torch.utils.data import DataLoader, TensorDataset


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

data = load_data(device)

model = LinearRegressionModel(8).to(device)

optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
criterion = torch.nn.MSELoss()

epochs = 100

dataset = TensorDataset(data["X_train"], data["y_train"])
loader = DataLoader(dataset, batch_size=32, shuffle=True)

print("\n===== TRAINING LINEAR REGRESSION =====\n")

for epoch in range(epochs):
    model.train()

    total_loss = 0

    for batch_X, batch_y in loader:

        optimizer.zero_grad()

        prediction = model(batch_X)

        loss = criterion(prediction, batch_y)

        loss.backward()

        optimizer.step()

        total_loss += loss.item()

    avg_loss = total_loss / len(loader)

    if (epoch + 1) % 10 == 0:
        print(f"Epoch: {epoch + 1} | Loss: {avg_loss}")


model.eval()

with torch.no_grad():
    prediction = model(data["X_test"])
    loss = criterion(prediction, data["y_test"])

    mae = torch.mean(torch.abs(prediction - data["y_test"]))
    print(f"Val Loss: {loss.item():.4f}")
    print(f"Val MAE: {mae.item():.4f}")

torch.save(model.state_dict(),
           "results/linear_regression/linear_regression_model.pth")
