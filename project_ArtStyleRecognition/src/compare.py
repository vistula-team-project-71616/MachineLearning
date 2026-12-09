
import pandas as pd

data = [
    ["Teacher CNN", 39.99, 2193226, 8.37, 2.12],
    ["Pruned CNN", 40.05, 2193226, 8.37, 3.10],
    ["Student CNN", 38.99, 549290, 2.10, 0.84]
]

df = pd.DataFrame(data, columns=[
    "Model", "Accuracy", "Parameters", "Size (MB)", "Latency (ms)"
])

print(df)
df.to_csv("results/model_comparison.csv", index=False)


import matplotlib.pyplot as plt

metrics = ["Accuracy", "Size (MB)", "Latency (ms)"]

for metric in metrics:
    plt.figure()
    plt.bar(df["Model"], df[metric])
    plt.title(f"Model Comparison - {metric}")
    plt.ylabel(metric)
    plt.xticks(rotation=15)
    plt.tight_layout()
    plt.savefig(f"results/{metric.lower().replace(' ', '_').replace('(', '').replace(')', '')}.png")
    plt.close()
