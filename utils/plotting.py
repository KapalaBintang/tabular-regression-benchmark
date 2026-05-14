import matplotlib.pyplot as plt


def plot_losses(train_losses, val_losses):

    plt.figure(figsize=(10, 5))

    plt.plot(train_losses, label="Train Loss")
    plt.plot(val_losses, label="Validation Loss")

    plt.xlabel("Epoch")
    plt.ylabel("Loss")

    plt.title("Training Loss")

    plt.legend()

    plt.savefig("results/training_loss.png")

    plt.close()
