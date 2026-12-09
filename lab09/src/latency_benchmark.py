import torch
import numpy as np
import matplotlib.pyplot as plt
import time
import json
from pathlib import Path

from model import CNN


ROOT = Path(__file__).resolve().parent.parent

torch.manual_seed(42)
np.random.seed(42)

device = torch.device("cpu")

model = CNN().to(device)
model.load_state_dict(
    torch.load(ROOT / "results" / "baseline.pth", map_location=device)
)
model.eval()

x = torch.randn(1, 1, 28, 28)

start = time.perf_counter()
with torch.no_grad():
    model(x)
cold_start = (time.perf_counter() - start) * 1000

for _ in range(10):
    with torch.no_grad():
        model(x)

times = []

for _ in range(100):
    start = time.perf_counter()
    with torch.no_grad():
        model(x)
    times.append((time.perf_counter() - start) * 1000)

results = {
    "cold_start_ms": cold_start,
    "p50_ms": float(np.percentile(times, 50)),
    "p95_ms": float(np.percentile(times, 95)),
    "p99_ms": float(np.percentile(times, 99))
}

print(results)

with open(ROOT / "results" / "latency.json", "w") as f:
    json.dump(results, f, indent=4)

plt.hist(times, bins=20)
plt.xlabel("Latency (ms)")
plt.ylabel("Frequency")
plt.title("Single-sample Inference Latency")
plt.savefig(ROOT / "results" / "latency_histogram.png")
plt.close()
