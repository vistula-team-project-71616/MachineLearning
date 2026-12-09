import torch
import torch.quantization
import os
import time
import statistics
from model import CNN
from dataset import get_data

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

    with torch.no_grad():
        model(sample)
        times = []

        for _ in range(100):
            start = time.perf_counter()
            model(sample)
            times.append((time.perf_counter() - start) * 1000)

    return statistics.median(times)


_, _, test_loader = get_data()

torch.backends.quantized.engine = "fbgemm"

model = CNN()
model.load_state_dict(torch.load("../results/baseline.pth", map_location="cpu"))
model.eval()

quantized_model = torch.quantization.quantize_dynamic(
    model,
    {torch.nn.Linear},
    dtype=torch.qint8
)

baseline_accuracy = evaluate(model, test_loader)
quantized_accuracy = evaluate(quantized_model, test_loader)

baseline_latency = measure_latency(model)
quantized_latency = measure_latency(quantized_model)

baseline_size = os.path.getsize("../results/baseline.pth") / 1024
torch.save(quantized_model.state_dict(), "../results/dynamic_quantized.pth")
quantized_size = os.path.getsize("../results/dynamic_quantized.pth") / 1024

print(f"Backend: {torch.backends.quantized.engine}")
print(f"Baseline accuracy: {baseline_accuracy:.4f}")
print(f"Dynamic accuracy: {quantized_accuracy:.4f}")
print(f"Baseline latency: {baseline_latency:.4f} ms")
print(f"Dynamic latency: {quantized_latency:.4f} ms")
print(f"Baseline size: {baseline_size:.2f} KB")
print(f"Dynamic size: {quantized_size:.2f} KB")