import torch
import onnxruntime as ort
import numpy as np
from model import CNN

model = CNN()
model.load_state_dict(torch.load("../results/baseline.pth", map_location="cpu"))
model.eval()

x = torch.randn(1, 1, 28, 28)

with torch.no_grad():
    pytorch_output = model(x).numpy()

session = ort.InferenceSession("../results/baseline.onnx")
onnx_output = session.run(
    ["output"],
    {"input": x.numpy()}
)[0]

difference = np.max(np.abs(pytorch_output - onnx_output))

print(f"Maximum difference: {difference:.8f}")
print(f"Validation: {difference < 1e-4}")