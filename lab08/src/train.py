import torch
import torch.nn as nn
import torch.optim as optim
from model import CNN
from dataset import get_data
import os

def train():
    train_loader, val_loader, test_loader = get_data()

    device = torch.device("cpu")
    model = CNN().to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    for epoch in range(5):
        model.train()
        total_loss = 0

        for images, labels in train_loader:
            images, labels = images.to(device), labels.to(device)

            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        print(f"Epoch {epoch + 1}/5, Loss: {total_loss / len(train_loader):.4f}")

    model.eval()
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in test_loader:
            outputs = model(images)
            predictions = outputs.argmax(dim=1)
            correct += (predictions == labels).sum().item()
            total += labels.size(0)

    accuracy = correct / total
    print(f"Test accuracy: {accuracy:.4f}")
    os.makedirs("../results", exist_ok=True)
    torch.save(model.state_dict(), "../results/baseline.pth")

    with open("../results/metrics.json", "w") as file:
        import json
        json.dump({"accuracy": accuracy}, file, indent=4)


if __name__ == "__main__":
    train()