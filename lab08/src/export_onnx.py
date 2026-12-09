import torch
import onnx
from model import CNN

model = CNN()
model.load_state_dict(torch.load("../results/baseline.pth", map_location="cpu"))
model.eval()

dummy_input = torch.randn(1, 1, 28, 28)

torch.onnx.export(
    model,
    dummy_input,
    "results/baseline.onnx",
    input_names=["input"],
    output_names=["output"],
    opset_version=12
)

onnx_model = onnx.load("../results/baseline.onnx")
onnx.checker.check_model(onnx_model)

print("ONNX export successful")