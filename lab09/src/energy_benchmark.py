import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from codecarbon import EmissionsTracker
import json
from pathlib import Path

from model import CNN


ROOT = Path(__file__).resolve().parent.parent

torch.manual_seed(42)
torch.set_num_threads(8)

device = torch.device("cpu")

transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.2860,), (0.3530,))
])

train_data = datasets.FashionMNIST(
    root=ROOT / "data",
    train=True,
    download=True,
    transform=transform
)

test_data = datasets.FashionMNIST(
    root=ROOT / "data",
    train=False,
    download=True,
    transform=transform
)

train_loader = DataLoader(train_data, batch_size=128, shuffle=True)
test_loader = DataLoader(test_data, batch_size=128)

model = CNN().to(device)
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

tracker = EmissionsTracker(
    project_name="Lab09_Training",
    output_dir=str(ROOT / "results"),
    output_file="training_emissions.csv",
    measure_power_secs=1,
    log_level="error"
)

tracker.start()

model.train()

for images, labels in train_loader:
    images = images.to(device)
    labels = labels.to(device)

    optimizer.zero_grad()
    outputs = model(images)
    loss = criterion(outputs, labels)
    loss.backward()
    optimizer.step()

training_emissions = tracker.stop()

model = CNN().to(device)
model.load_state_dict(
    torch.load(ROOT / "results" / "baseline.pth", map_location=device)
)
model.eval()

tracker = EmissionsTracker(
    project_name="Lab09_Inference",
    output_dir=str(ROOT / "results"),
    output_file="inference_emissions.csv",
    measure_power_secs=1,
    log_level="error"
)

tracker.start()

with torch.no_grad():
    for images, labels in test_loader:
        model(images)

inference_emissions = tracker.stop()

results = {
    "training_emissions_kg": training_emissions,
    "inference_emissions_kg": inference_emissions
}

with open(ROOT / "results" / "energy.json", "w") as f:
    json.dump(results, f, indent=4)

print(results)
