import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
import matplotlib.pyplot as plt

from src.dataset import get_loaders
from src.model import ArtCNN


def train_model():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_loader, _ = get_loaders()

    model = ArtCNN().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    epochs = 5
    history = []

    for epoch in range(epochs):
        model.train()
        total_loss = 0

        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        epoch_loss = total_loss / len(train_loader)
        history.append({
            "epoch": epoch + 1,
            "loss": epoch_loss
        })

        print(f"Epoch {epoch + 1}/{epochs}, Loss: {epoch_loss:.4f}")

    torch.save(model.state_dict(), "checkpoints/baseline.pth")
    pd.DataFrame(history).to_csv("results/training_history.csv", index=False)

    losses = [item["loss"] for item in history]
    epochs_list = range(1, epochs + 1)

    plt.plot(epochs_list, losses, marker="o")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training Loss")
    plt.savefig("results/training_loss.png")
    plt.close()


if __name__ == "__main__":
    train_model()
