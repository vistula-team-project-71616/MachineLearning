import torch
import os
import time
import statistics
from model import StudentCNN
from dataset import get_data

_, _, test_loader = get_data()

torch.backends.quantized.engine = "fbgemm"

model = StudentCNN()
model.load_state_dict(torch.load("../results/distilled.pth", map_location="cpu"))
model.eval()

quantized_model = torch.quantization.quantize_dynamic(
    model,
    {torch.nn.Linear},
    dtype=torch.qint8
)

correct = 0
total = 0

with torch.no_grad():
    for images, labels in test_loader:
        outputs = quantized_model(images)
        predictions = outputs.argmax(dim=1)
        correct += (predictions == labels).sum().item()
        total += labels.size(0)

accuracy = correct / total

sample = torch.randn(1, 1, 28, 28)
times = []

with torch.no_grad():
    for _ in range(10):
        quantized_model(sample)

    for _ in range(100):
        start = time.perf_counter()
        quantized_model(sample)
        times.append((time.perf_counter() - start) * 1000)

latency = statistics.median(times)

os.makedirs("../results", exist_ok=True)
torch.save(quantized_model.state_dict(), "../results/distilled_quantized.pth")

size = os.path.getsize("../results/distilled_quantized.pth") / 1024

print(f"Distilled + quantized accuracy: {accuracy:.4f}")
print(f"Distilled + quantized latency: {latency:.4f} ms")
print(f"Distilled + quantized size: {size:.2f} KB")
