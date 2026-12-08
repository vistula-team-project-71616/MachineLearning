import torch
import torch.nn as nn
import torch.nn.utils.prune as prune
import pandas as pd

from src.model import ArtCNN
from src.dataset import get_loaders


def prune_model():
    device = torch.device("cpu")

    model = ArtCNN().to(device)
    model.load_state_dict(torch.load(
        "checkpoints/baseline.pth",
        map_location=device,
        weights_only=True
    ))

    parameters = []

    for module in model.modules():
        if isinstance(module, (nn.Conv2d, nn.Linear)):
            parameters.append((module, "weight"))

    prune.global_unstructured(
        parameters,
        pruning_method=prune.L1Unstructured,
        amount=0.5
    )

    for module, name in parameters:
        prune.remove(module, name)

    torch.save(model.state_dict(), "checkpoints/pruned.pth")

    total = sum(p.numel() for p in model.parameters())
    nonzero = sum(torch.count_nonzero(p).item() for p in model.parameters())

    _, test_loader = get_loaders()
    model.eval()
    correct = 0
    total_images = 0

    with torch.no_grad():
        for images, labels in test_loader:
            outputs = model(images)
            predictions = outputs.argmax(dim=1)
            correct += (predictions == labels).sum().item()
            total_images += labels.size(0)

    accuracy = 100 * correct / total_images
    sparsity = 100 * (1 - nonzero / total)

    print(f"Accuracy: {accuracy:.2f}%")
    print(f"Parameters: {total}")
    print(f"Sparsity: {sparsity:.2f}%")

    pd.DataFrame([{
        "model": "Pruned CNN",
        "accuracy": accuracy,
        "parameters": total,
        "sparsity": sparsity
    }]).to_csv("results/pruning_metrics.csv", index=False)


if __name__ == "__main__":
    prune_model()
