import onnxruntime as ort
import numpy as np
import time
import statistics

session = ort.InferenceSession("../results/baseline.onnx")

x = np.random.randn(1, 1, 28, 28).astype(np.float32)

times = []

for _ in range(10):
    session.run(["output"], {"input": x})

for _ in range(100):
    start = time.perf_counter()
    session.run(["output"], {"input": x})
    times.append((time.perf_counter() - start) * 1000)

print(f"ONNX Runtime latency: {statistics.median(times):.4f} ms")