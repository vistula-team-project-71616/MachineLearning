import torch
import torch.nn.utils.prune as prune
import os
import time
import statistics
from model import CNN
from dataset import get_data

_, _, test_loader = get_data()

torch.backends.quantized.engine = "fbgemm"

model = CNN()
model.load_state_dict(torch.load("../results/baseline.pth", map_location="cpu"))

parameters = []

for module in model.modules():
    if isinstance(module, (torch.nn.Conv2d, torch.nn.Linear)):
        parameters.append((module, "weight"))

prune.global_unstructured(
    parameters,
    pruning_method=prune.L1Unstructured,
    amount=0.3
)

for module, name in parameters:
    prune.remove(module, name)

model = torch.quantization.quantize_dynamic(
    model,
    {torch.nn.Linear},
    dtype=torch.qint8
)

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

sample = torch.randn(1, 1, 28, 28)
times = []

with torch.no_grad():
    for _ in range(10):
        model(sample)

    for _ in range(100):
        start = time.perf_counter()
        model(sample)
        times.append((time.perf_counter() - start) * 1000)

latency = statistics.median(times)

os.makedirs("../results", exist_ok=True)
torch.save(model.state_dict(), "../results/pruned_quantized.pth")

size = os.path.getsize("../results/pruned_quantized.pth") / 1024

print(f"Pruned + quantized accuracy: {accuracy:.4f}")
print(f"Pruned + quantized latency: {latency:.4f} ms")
print(f"Pruned + quantized size: {size:.2f} KB")
