import torch
import onnxruntime as ort
import numpy as np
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

onnx_session = ort.InferenceSession(
    str(ROOT / "results" / "baseline.onnx"),
    providers=["CPUExecutionProvider"]
)

x = torch.randn(1, 1, 28, 28)
x_numpy = x.numpy()

torch_times = []

with torch.no_grad():
    for _ in range(10):
        model(x)

    for _ in range(100):
        start = time.perf_counter()
        model(x)
        torch_times.append(time.perf_counter() - start)

onnx_times = []

for _ in range(10):
    onnx_session.run(None, {"input": x_numpy})

for _ in range(100):
    start = time.perf_counter()
    onnx_session.run(None, {"input": x_numpy})
    onnx_times.append(time.perf_counter() - start)

torch_median = float(np.median(torch_times) * 1000)
onnx_median = float(np.median(onnx_times) * 1000)

torch_std = float(np.std(torch_times) * 1000)
onnx_std = float(np.std(onnx_times) * 1000)

results = {
    "pytorch_median_ms": torch_median,
    "onnx_median_ms": onnx_median,
    "pytorch_std_ms": torch_std,
    "onnx_std_ms": onnx_std,
    "speedup": torch_median / onnx_median
}

with open(ROOT / "results" / "onnx_comparison.json", "w") as f:
    json.dump(results, f, indent=4)

print(results)
