"""CIFAR-10 data loaders (with a FakeData switch for smoke tests)."""
import torch
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms

from .utils import seed_worker

CIFAR_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR_STD = (0.2470, 0.2435, 0.2616)


def get_transforms():
    train_tf = transforms.Compose([
        transforms.RandomCrop(32, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize(CIFAR_MEAN, CIFAR_STD),
    ])
    test_tf = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(CIFAR_MEAN, CIFAR_STD),
    ])
    return train_tf, test_tf


def get_datasets(root: str = "./data", fake: bool = False):
    train_tf, test_tf = get_transforms()
    if fake:  # for CPU smoke tests without downloading CIFAR
        train = datasets.FakeData(512, (3, 32, 32), 10, transform=train_tf, random_offset=0)
        calib = datasets.FakeData(512, (3, 32, 32), 10, transform=test_tf, random_offset=0)
        test = datasets.FakeData(256, (3, 32, 32), 10, transform=test_tf, random_offset=10_000)
        return train, calib, test
    train = datasets.CIFAR10(root, train=True, download=True, transform=train_tf)
    # calibration set = training images WITHOUT augmentation (never the test set)
    calib = datasets.CIFAR10(root, train=True, download=True, transform=test_tf)
    test = datasets.CIFAR10(root, train=False, download=True, transform=test_tf)
    return train, calib, test


def make_loader(ds, batch_size: int, shuffle: bool, seed: int = 42, num_workers: int = 2):
    g = torch.Generator()
    g.manual_seed(seed)
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, num_workers=num_workers,
                      pin_memory=torch.cuda.is_available(), worker_init_fn=seed_worker,
                      generator=g, drop_last=False)


def calib_subset(calib_ds, n_images: int, seed: int = 42):
    """Fixed, seeded random subset of training images used for PTQ calibration."""
    g = torch.Generator().manual_seed(seed)
    idx = torch.randperm(len(calib_ds), generator=g)[:n_images].tolist()
    return Subset(calib_ds, idx)
