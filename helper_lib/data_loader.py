from typing import Tuple
import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

def get_mnist_loaders(batch_size: int = 128, root: str = "./data") -> Tuple[DataLoader, DataLoader]:
    # Normalize to [-1, 1] for Tanh generator
    tfm = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])
    train_ds = datasets.MNIST(root=root, train=True, transform=tfm, download=True)
    test_ds  = datasets.MNIST(root=root, train=False, transform=tfm, download=True)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, num_workers=0, drop_last=True)
    test_loader  = DataLoader(test_ds, batch_size=batch_size, shuffle=False, num_workers=0)
    return train_loader, test_loader
