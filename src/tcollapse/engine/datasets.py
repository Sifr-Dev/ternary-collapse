# Dataset construction: CIFAR-10 / Fashion-MNIST with optional channel
# standardization and dataset-specific augmentation. The official test split
# is used as validation (10k images), following the standard practice for
# these benchmarks in the quantization-aware-training literature.

import torch
from torchvision import datasets, transforms

from ..utils.config import repo_root
from ..utils.seeding import num_workers


def build_transforms(dataset_name: str, ds_cfg: dict, augment: bool, normalize: bool):
    mean = ds_cfg.get("mean", [0.5])
    std = ds_cfg.get("std", [0.5])
    train_tf = [transforms.ToTensor()]
    if augment:
        if dataset_name == "cifar10":
            train_tf.append(transforms.RandomCrop(32, padding=4))
            train_tf.append(transforms.RandomHorizontalFlip())
        elif dataset_name == "fmnist":
            train_tf.append(transforms.RandomCrop(28, padding=2))
            train_tf.append(transforms.RandomHorizontalFlip())
    if normalize:
        train_tf.append(transforms.Normalize(mean=mean, std=std))
    if augment and dataset_name == "cifar10":
        train_tf.append(transforms.RandomErasing(p=0.5, scale=(0.02, 0.2)))
    val_tf_list = [transforms.ToTensor()]
    if normalize:
        val_tf_list.append(transforms.Normalize(mean=mean, std=std))
    return transforms.Compose(train_tf), transforms.Compose(val_tf_list)


def get_dataloaders(dataset_name: str, ds_cfg: dict, batch_size: int, augment: bool, normalize: bool):
    root = repo_root() / "data"
    root.mkdir(parents=True, exist_ok=True)
    train_tf, val_tf = build_transforms(dataset_name, ds_cfg, augment, normalize)
    if dataset_name == "cifar10":
        train_ds = datasets.CIFAR10(root=str(root), train=True, download=True, transform=train_tf)
        val_ds = datasets.CIFAR10(root=str(root), train=False, download=True, transform=val_tf)
    elif dataset_name == "fmnist":
        train_ds = datasets.FashionMNIST(root=str(root), train=True, download=True, transform=train_tf)
        val_ds = datasets.FashionMNIST(root=str(root), train=False, download=True, transform=val_tf)
    else:
        raise ValueError(f"unknown dataset {dataset_name!r}")
    nw = num_workers()
    pin = torch.cuda.is_available()
    train_loader = torch.utils.data.DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, num_workers=nw,
        pin_memory=pin, persistent_workers=nw > 0,
    )
    val_loader = torch.utils.data.DataLoader(
        val_ds, batch_size=batch_size, shuffle=False, num_workers=nw,
        pin_memory=pin, persistent_workers=nw > 0,
    )
    return train_loader, val_loader
