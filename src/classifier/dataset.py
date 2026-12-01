"""Dataset et DataLoaders PyTorch pour PathMNIST, construits sur src/data.py."""
from functools import lru_cache

import numpy as np
import torch
from sklearn.model_selection import train_test_split
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

from src.data import load_split, SEED

# TODO : importer MEAN / STD depuis src/data.py après le merge de l'EDA (branche feature/eda-baseline)
MEAN = (0.7405, 0.5330, 0.7058)
STD = (0.1404, 0.1952, 0.1388)


@lru_cache(maxsize=None) # permet de garder en mémoire le résultat de load_split() pour chaque split, afin de ne pas relire le fichier à chaque appel
def cached_split(split: str):
    """Comme load_split, mais garde le résultat en mémoire :
    le fichier n'est lu qu'une fois même si on lance beaucoup d'expériences."""
    return load_split(split)


def random_rot90(img):
    """Rotation aléatoire de 0, 90, 180 ou 270°.
    Le tissu n'a pas d'orientation (cf. EDA : images moyennes uniformes),
    donc une image tournée garde la même classe."""
    k = int(torch.randint(0, 4, ()))
    return torch.rot90(img, k, dims=(1, 2))   # img : (3, H, W) -> on tourne les axes H (1) et W (2)


def get_transforms(train: bool, augment: bool = True):
    """Prétraitements appliqués à chaque image.
    Augmentation uniquement sur le train, jamais sur val / test."""
    steps = [transforms.ToTensor()]   # (H, W, 3) uint8 [0, 255] -> (3, H, W) float [0, 1]
    if train and augment:
        steps += [
            transforms.RandomHorizontalFlip(),
            transforms.RandomVerticalFlip(),
            random_rot90,
            # léger jitter de couleur : le test vient d'un autre centre (coloration différente, cf. EDA)
            transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1, hue=0.02),
        ]
    steps.append(transforms.Normalize(MEAN, STD))   # normalisation avec les stats du train
    return transforms.Compose(steps)


class PathMNISTDataset(Dataset):
    """Enveloppe les tableaux numpy renvoyés par load_split() pour PyTorch.
    PyTorch impose deux méthodes : __len__ (nombre d'images) et __getitem__ (une image + son label)."""

    def __init__(self, images, labels, transform):
        self.images = images        # (N, H, W, 3) uint8
        self.labels = labels        # (N,)
        self.transform = transform

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        x = self.transform(self.images[idx])
        y = torch.tensor(self.labels[idx], dtype=torch.long)
        return x, y


def stratified_subset(labels, fraction: float, seed: int = SEED):
    """Indices d'un sous-échantillon du train qui garde la même proportion de chaque classe."""
    idx = np.arange(len(labels))
    subset, _ = train_test_split(idx, train_size=fraction, stratify=labels, random_state=seed)
    return np.sort(subset)


def get_dataloaders(batch_size: int = 128, augment: bool = True, train_fraction: float = 1.0,
                    num_workers: int = 0):
    """Renvoie les DataLoaders train / val / test.
    train_fraction < 1 : on n'utilise qu'une partie (stratifiée) du train, pour accélérer la recherche
    d'hyperparamètres. Val et test restent toujours complets.
    num_workers=0 par défaut : plus sûr sous Windows et dans Jupyter."""
    loaders = {}
    for split in ["train", "val", "test"]:
        images, labels = cached_split(split)
        is_train = split == "train"
        if is_train and train_fraction < 1.0:
            keep = stratified_subset(labels, train_fraction)
            images, labels = images[keep], labels[keep]
        dataset = PathMNISTDataset(images, labels, get_transforms(train=is_train, augment=augment))
        loaders[split] = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=is_train,   # on ne mélange que le train
            num_workers=num_workers,
            generator=torch.Generator().manual_seed(SEED) if is_train else None,  # ordre reproductible
        )
    return loaders["train"], loaders["val"], loaders["test"]
