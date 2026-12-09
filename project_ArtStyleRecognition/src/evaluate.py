import torch
import pandas as pd
import os

from src.dataset import get_loaders
from src.model import ArtCNN


def evaluate_model():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    _, test_loader = get_loaders()

    model = ArtCNN().to(device)
    model.load_state_dict(torch.load(
        "checkpoints/baseline.pth",
        map_location=device,
        weights_only=True
    ))

    model.eval()
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            labels = labels.to(device)

            outputs = model(images)
            predictions = outputs.argmax(dim=1)

            total += labels.size(0)
            correct += (predictions == labels).sum().item()

    accuracy = 100 * correct / total
    print(f"Test Accuracy: {accuracy:.2f}%")

    os.makedirs("results", exist_ok=True)

    pd.DataFrame([{
        "model": "Baseline CNN",
        "accuracy": accuracy,
        "parameters": sum(p.numel() for p in model.parameters())
    }]).to_csv("results/baseline_metrics.csv", index=False)


def evaluate_student():
    device = torch.device("cpu")

    _, test_loader = get_loaders()

    from src.model import StudentCNN

    model = StudentCNN().to(device)
    model.load_state_dict(torch.load(
        "checkpoints/student.pth",
        map_location=device,
        weights_only=True
    ))

    model.eval()
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in test_loader:
            outputs = model(images)
            predictions = outputs.argmax(dim=1)

            total += labels.size(0)
            correct += (predictions == labels).sum().item()

    accuracy = 100 * correct / total
    print(f"Student Accuracy: {accuracy:.2f}%")


if __name__ == "__main__":
    evaluate_student()


