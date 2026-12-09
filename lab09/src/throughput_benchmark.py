import torch
import matplotlib.pyplot as plt
import time
import json
from pathlib import Path

from model import CNN


ROOT = Path(__file__).resolve().parent.parent

torch.manual_seed(42)

device = torch.device("cpu")

model = CNN().to(device)
model.load_state_dict(
    torch.load(ROOT / "results" / "baseline.pth", map_location=device)
)
model.eval()

batch_sizes = [1, 2, 4, 8, 16, 32, 64, 128]
results = []

for batch_size in batch_sizes:
    x = torch.randn(batch_size, 1, 28, 28)

    with torch.no_grad():
        for _ in range(10):
            model(x)

    times = []

    for _ in range(100):
        start = time.perf_counter()

        with torch.no_grad():
            model(x)

        times.append(time.perf_counter() - start)

    median_time = sorted(times)[len(times) // 2]
    throughput = batch_size / median_time

    results.append({
        "batch_size": batch_size,
        "latency_ms": median_time * 1000,
        "throughput": throughput
    })

    print(f"Batch {batch_size}: {throughput:.2f} images/sec")

with open(ROOT / "results" / "throughput.json", "w") as f:
    json.dump(results, f, indent=4)

batch_sizes = [item["batch_size"] for item in results]
throughputs = [item["throughput"] for item in results]

plt.plot(batch_sizes, throughputs, marker="o")
plt.xlabel("Batch Size")
plt.ylabel("Throughput (images/sec)")
plt.title("Throughput vs Batch Size")
plt.grid()
plt.savefig(ROOT / "results" / "throughput.png")
plt.close()
