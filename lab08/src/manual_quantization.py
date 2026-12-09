import torch
import os
from model import CNN


project_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
results_dir = os.path.join(project_dir, "results")


def quantize_tensor(weights, bits):
    qmax = 2 ** (bits - 1) - 1
    scale = weights.abs().max() / qmax
    quantized = torch.round(weights / scale).clamp(-qmax, qmax)
    reconstructed = quantized * scale
    return torch.mean((weights - reconstructed) ** 2).item()


def quantize_channel(weights, bits):
    qmax = 2 ** (bits - 1) - 1
    scales = weights.abs().amax(dim=(1, 2, 3), keepdim=True) / qmax
    quantized = torch.round(weights / scales).clamp(-qmax, qmax)
    reconstructed = quantized * scales
    return torch.mean((weights - reconstructed) ** 2).item()


model = CNN()
model.load_state_dict(
    torch.load(os.path.join(results_dir, "baseline.pth"), map_location="cpu")
)

weights = model.features[0].weight.data

with open(os.path.join(results_dir, "manual_quantization.txt"), "w") as file:
    for bits in [8, 4, 2]:
        tensor_mse = quantize_tensor(weights, bits)
        channel_mse = quantize_channel(weights, bits)

        result = (
            f"{bits}-bit:\n"
            f"Per-tensor MSE: {tensor_mse:.8f}\n"
            f"Per-channel MSE: {channel_mse:.8f}\n\n"
        )

        print(result)
        file.write(result)
