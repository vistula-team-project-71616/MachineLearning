from torchvision import datasets, transforms
from torch.utils.data import DataLoader, random_split

def get_data():
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.2860,), (0.3530,))
    ])

    train_data = datasets.FashionMNIST(
        root="data",
        train=True,
        download=True,
        transform=transform
    )

    test_data = datasets.FashionMNIST(
        root="data",
        train=False,
        download=True,
        transform=transform
    )

    train_set, val_set = random_split(
        train_data,
        [55000, 5000],
        generator=__import__("torch").Generator().manual_seed(42)
    )

    train_loader = DataLoader(train_set, batch_size=128, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=128)
    test_loader = DataLoader(test_data, batch_size=128)

    return train_loader, val_loader, test_loader