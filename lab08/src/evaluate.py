import torch
from model import CNN
from dataset import get_data


def evaluate():
    _, _, test_loader = get_data()

    model = CNN()
    model.load_state_dict(torch.load("../results/baseline.pth", map_location="cpu"))
    model.eval()

    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in test_loader:
            outputs = model(images)
            predictions = outputs.argmax(dim=1)
            correct += (predictions == labels).sum().item()
            total += labels.size(0)

    print(f"Accuracy: {correct / total:.4f}")


if __name__ == "__main__":
    evaluate()