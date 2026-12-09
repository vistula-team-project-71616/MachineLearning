import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd

from src.dataset import get_loaders
from src.model import ArtCNN, StudentCNN


def train_student():
    device = torch.device("cpu")

    train_loader, _ = get_loaders()

    teacher = ArtCNN().to(device)
    teacher.load_state_dict(torch.load(
        "checkpoints/baseline.pth",
        map_location=device,
        weights_only=True
    ))
    teacher.eval()

    student = StudentCNN().to(device)

    optimizer = optim.Adam(student.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()
    distillation_loss = nn.KLDivLoss(reduction="batchmean")

    temperature = 4
    alpha = 0.5
    epochs = 5

    for epoch in range(epochs):
        student.train()
        total_loss = 0

        for images, labels in train_loader:
            images = images.to(device)
            labels = labels.to(device)

            with torch.no_grad():
                teacher_outputs = teacher(images)

            student_outputs = student(images)

            loss_ce = criterion(student_outputs, labels)

            loss_kl = distillation_loss(
                torch.log_softmax(student_outputs / temperature, dim=1),
                torch.softmax(teacher_outputs / temperature, dim=1)
            ) * temperature ** 2

            loss = alpha * loss_ce + (1 - alpha) * loss_kl

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        print(f"Epoch {epoch + 1}/{epochs}, Loss: {total_loss / len(train_loader):.4f}")

    torch.save(student.state_dict(), "checkpoints/student.pth")

    parameters = sum(p.numel() for p in student.parameters())

    pd.DataFrame([{
        "model": "Student CNN",
        "parameters": parameters
    }]).to_csv("results/student_metrics.csv", index=False)


if __name__ == "__main__":
    train_student()
