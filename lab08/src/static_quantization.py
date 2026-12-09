import torch
import torch.ao.quantization as quant
import os
from model import CNN
from dataset import get_data
import time
import statistics

def evaluate(model, test_loader):
    model.eval()
    correct = 0
    total = 0

    with torch.no_grad():
        for images, labels in test_loader:
            outputs = model(images)
            predictions = outputs.argmax(dim=1)
            correct += (predictions == labels).sum().item()
            total += labels.size(0)

    return correct / total

def measure_latency(model):
    model.eval()
    sample = torch.randn(1, 1, 28, 28)
    times = []

    with torch.no_grad():
        for _ in range(10):
            model(sample)

        for _ in range(100):
            start = time.perf_counter()
            model(sample)
            times.append((time.perf_counter() - start) * 1000)

    return statistics.median(times)

train_loader, _, test_loader = get_data()

torch.backends.quantized.engine = "fbgemm"

model = CNN()
model.load_state_dict(torch.load("../results/baseline.pth", map_location="cpu"))
model.eval()

model.qconfig = quant.get_default_qconfig("fbgemm")

quant.fuse_modules(model, [
    ["features.0", "features.1"],
    ["features.3", "features.4"],
    ["classifier.1", "classifier.2"]
], inplace=True)

quant.prepare(model, inplace=True)

calibrated = 0

with torch.no_grad():
    for images, labels in train_loader:
        remaining = 500 - calibrated
        images = images[:remaining]
        model(images)
        calibrated += images.size(0)

        if calibrated == 500:
            break

quant.convert(model, inplace=True)

accuracy = evaluate(model, test_loader)

os.makedirs("../results", exist_ok=True)
torch.save(model.state_dict(), "../results/static_quantized.pth")

size = os.path.getsize("../results/static_quantized.pth") / 1024

latency = measure_latency(model)

print(f"Backend: {torch.backends.quantized.engine}")
print(f"Calibration images: {calibrated}")
print(f"Static quantization accuracy: {accuracy:.4f}")
print(f"Model size: {size:.2f} KB")
print(f"Static quantization latency: {latency:.4f} ms")