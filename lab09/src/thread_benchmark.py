import torch
import matplotlib.pyplot as plt
import time
import json
import os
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

max_threads = os.cpu_count()
thread_counts = sorted(set([1, 2, 4, 8, max_threads]))
results = []

x = torch.randn(32, 1, 28, 28)

for threads in thread_counts:
    torch.set_num_threads(threads)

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
    speedup = results[0]["latency_ms"] / (median_time * 1000) if results else 1.0

    results.append({
        "threads": threads,
        "latency_ms": median_time * 1000,
        "speedup": speedup,
        "ideal_speedup": threads
    })

    print(f"Threads {threads}: latency={median_time * 1000:.3f} ms, speedup={speedup:.2f}")

with open(ROOT / "results" / "thread_scaling.json", "w") as f:
    json.dump(results, f, indent=4)

threads = [item["threads"] for item in results]
speedups = [item["speedup"] for item in results]
ideal = [item["ideal_speedup"] for item in results]

plt.plot(threads, speedups, marker="o", label="Actual speedup")
plt.plot(threads, ideal, linestyle="--", label="Ideal speedup")
plt.xlabel("CPU Threads")
plt.ylabel("Speedup")
plt.title("CPU Thread Scaling")
plt.legend()
plt.grid()
plt.savefig(ROOT / "results" / "thread_scaling.png")
plt.close()
