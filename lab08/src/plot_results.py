import json
import matplotlib.pyplot as plt
import os

project_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
results_dir = os.path.join(project_dir, "results")

with open(os.path.join(results_dir, "comparison.json"), "r") as file:
    results = json.load(file)

names = list(results.keys())
accuracy = [results[name]["accuracy"] * 100 for name in names]
latency = [results[name]["latency_ms"] for name in names]
sizes = [results[name]["size_kb"] for name in names]

os.makedirs(results_dir, exist_ok=True)

plt.figure(figsize=(10, 6))
plt.scatter(latency, accuracy)

for i, name in enumerate(names):
    plt.annotate(name, (latency[i], accuracy[i]))

plt.xlabel("Latency (ms)")
plt.ylabel("Accuracy (%)")
plt.title("Accuracy vs Latency")
plt.grid()
plt.tight_layout()
plt.savefig(os.path.join(results_dir, "accuracy_latency.png"))
plt.show()
plt.close()

plt.figure(figsize=(10, 6))
plt.scatter(sizes, accuracy)

for i, name in enumerate(names):
    plt.annotate(name, (sizes[i], accuracy[i]))

plt.xlabel("Model Size (KB)")
plt.ylabel("Accuracy (%)")
plt.title("Accuracy vs Model Size")
plt.grid()
plt.tight_layout()
plt.savefig(os.path.join(results_dir, "accuracy_size.png"))
plt.show()
plt.close()

print("Graphs saved to:", results_dir)
print("Files:", os.listdir(results_dir))
