import os
import json

results = {
    "baseline": {
        "accuracy": 0.9046,
        "latency_ms": 0.4451,
        "size_kb": os.path.getsize("../results/baseline.pth") / 1024
    },
    "pruned": {
        "accuracy": 0.9041,
        "latency_ms": 0.6687,
        "size_kb": os.path.getsize("../results/pruned.pth") / 1024
    },
    "distilled": {
        "accuracy": 0.8898,
        "latency_ms": 0.4119,
        "size_kb": os.path.getsize("../results/distilled.pth") / 1024
    },
    "dynamic_quantization": {
        "accuracy": 0.9045,
        "latency_ms": 0.7191,
        "size_kb": os.path.getsize("../results/dynamic_quantized.pth") / 1024
    },
    "static_quantization": {
        "accuracy": 0.9058,
        "latency_ms": 0.5816,
        "size_kb": os.path.getsize("../results/static_quantized.pth") / 1024
    },
    "pruned_quantized": {
        "accuracy": 0.9048,
        "latency_ms": 0.7739,
        "size_kb": os.path.getsize("../results/pruned_quantized.pth") / 1024
    },
    "distilled_quantized": {
        "accuracy": 0.8898,
        "latency_ms": 0.7906,
        "size_kb": os.path.getsize("../results/distilled_quantized.pth") / 1024
    }
}

os.makedirs("../results", exist_ok=True)

with open("../results/comparison.json", "w") as file:
    json.dump(results, file, indent=4)

print("Model comparison:")
for name, metrics in results.items():
    print(f"\n{name}")
    print(f"Accuracy: {metrics['accuracy']:.4f}")
    print(f"Latency: {metrics['latency_ms']:.4f} ms")
    print(f"Size: {metrics['size_kb']:.2f} KB")

print("\nComparison saved.")
