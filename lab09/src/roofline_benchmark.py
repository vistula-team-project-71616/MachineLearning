import torch
import matplotlib.pyplot as plt
import time
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent

torch.manual_seed(42)
torch.set_num_threads(8)

sizes = [128, 256, 512, 1024, 2048]
results = []

for n in sizes:
    a = torch.randn(n, n)
    b = torch.randn(n, n)

    with torch.no_grad():
        for _ in range(5):
            torch.matmul(a, b)

    times = []

    with torch.no_grad():
        for _ in range(10):
            start = time.perf_counter()
            torch.matmul(a, b)
            times.append(time.perf_counter() - start)

    median_time = sorted(times)[len(times) // 2]
    flops = 2 * n ** 3
    gflops = flops / median_time / 1e9

    add_times = []

    with torch.no_grad():
        for _ in range(5):
            a + b

        for _ in range(10):
            start = time.perf_counter()
            c = a + b
            add_times.append(time.perf_counter() - start)

    add_time = sorted(add_times)[len(add_times) // 2]
    bandwidth = (3 * 4 * n * n) / add_time / 1e9

    results.append({
        "size": n,
        "matmul_time_ms": median_time * 1000,
        "gflops": gflops,
        "add_time_ms": add_time * 1000,
        "bandwidth_gb_s": bandwidth
    })

    print(
        f"Size {n}: {gflops:.2f} GFLOP/s, "
        f"Bandwidth: {bandwidth:.2f} GB/s"
    )

with open(ROOT / "results" / "roofline.json", "w") as f:
    json.dump(results, f, indent=4)

sizes = [item["size"] for item in results]
gflops = [item["gflops"] for item in results]
bandwidth = [item["bandwidth_gb_s"] for item in results]

plt.plot(sizes, gflops, marker="o")
plt.xlabel("Matrix Size")
plt.ylabel("GFLOP/s")
plt.title("Matrix Multiplication Performance")
plt.grid()
plt.savefig(ROOT / "results" / "roofline_compute.png")
plt.close()

plt.plot(sizes, bandwidth, marker="o")
plt.xlabel("Matrix Size")
plt.ylabel("GB/s")
plt.title("Element-wise Add Memory Bandwidth")
plt.grid()
plt.savefig(ROOT / "results" / "roofline_bandwidth.png")
plt.close()
