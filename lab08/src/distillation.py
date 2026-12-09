import torch
import torch.nn as nn
import torch.nn.functional as F
import os
import time
import statistics
from model import CNN
from dataset import get_data

class StudentCNN(nn.Module):
    def __init__(self):
        super().__init__()

        self.features = nn.Sequential(
            nn.Conv2d(1, 8, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(8, 16, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )

        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(16 * 7 * 7, 64),
            nn.ReLU(),
            nn.Linear(64, 10)
        )

    def forward(self, x):
        x = self.features(x)
        return self.classifier(x)


train_loader, _, test_loader = get_data()

teacher = CNN()
teacher.load_state_dict(torch.load("../results/baseline.pth", map_location="cpu"))
teacher.eval()

student = StudentCNN()

optimizer = torch.optim.Adam(student.parameters(), lr=0.001)
temperature = 3
alpha = 0.5

for epoch in range(5):
    student.train()
    total_loss = 0

    for images, labels in train_loader:
        optimizer.zero_grad()

        with torch.no_grad():
            teacher_outputs = teacher(images)

        student_outputs = student(images)

        soft_loss = F.kl_div(
            F.log_softmax(student_outputs / temperature, dim=1),
            F.softmax(teacher_outputs / temperature, dim=1),
            reduction="batchmean"
        ) * temperature ** 2

        hard_loss = F.cross_entropy(student_outputs, labels)

        loss = alpha * soft_loss + (1 - alpha) * hard_loss
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    print(f"Epoch {epoch + 1}/5, Loss: {total_loss / len(train_loader):.4f}")

student.eval()
correct = 0
total = 0

with torch.no_grad():
    for images, labels in test_loader:
        outputs = student(images)
        predictions = outputs.argmax(dim=1)
        correct += (predictions == labels).sum().item()
        total += labels.size(0)

accuracy = correct / total

sample = torch.randn(1, 1, 28, 28)
times = []

with torch.no_grad():
    for _ in range(10):
        student(sample)

    for _ in range(100):
        start = time.perf_counter()
        student(sample)
        times.append((time.perf_counter() - start) * 1000)

latency = statistics.median(times)

os.makedirs("../results", exist_ok=True)
torch.save(student.state_dict(), "../results/distilled.pth")

size = os.path.getsize("../results/distilled.pth") / 1024

print(f"Distilled accuracy: {accuracy:.4f}")
print(f"Distilled latency: {latency:.4f} ms")
print(f"Distilled size: {size:.2f} KB")
