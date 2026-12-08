import os
import torch

from src.model import ArtCNN, StudentCNN


def measure_model(model, path):
    model.load_state_dict(torch.load(
        path,
        map_location="cpu",
        weights_only=True
    ))
    model.eval()

    size = os.path.getsize(path) / (1024 * 1024)
    images = torch.randn(1, 3, 64, 64)

    with torch.no_grad():
        for _ in range(10):
            model(images)

        start = torch.cuda.Event(enable_timing=True) if torch.cuda.is_available() else None

        import time
        start_time = time.time()

        for _ in range(100):
            model(images)

        latency = (time.time() - start_time) * 1000 / 100

    return size, latency


baseline = measure_model(ArtCNN(), "checkpoints/baseline.pth")
student = measure_model(StudentCNN(), "checkpoints/student.pth")

print(f"Baseline size: {baseline[0]:.2f} MB")
print(f"Baseline latency: {baseline[1]:.2f} ms")
print(f"Student size: {student[0]:.2f} MB")
print(f"Student latency: {student[1]:.2f} ms")
