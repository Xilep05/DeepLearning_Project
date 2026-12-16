"""Chargement commun du dataset PathMNIST pour tout le groupe."""
from pathlib import Path

import numpy as np
from medmnist import PathMNIST, INFO

# --- Conventions communes -------------------------------------------------
IMG_SIZE = 64          # résolution commune (28 ou 64, décidée en groupe)
SEED = 42              # seed commune pour la reproductibilité

# Dossier data/ à la racine du repo, quel que soit l'endroit d'où on lance le code
DATA_DIR = Path(__file__).resolve().parent.parent / "data"

# Noms des 9 classes, dans l'ordre des labels 0 à 8
labels_dict = INFO["pathmnist"]["label"]
CLASS_NAMES = [labels_dict[k] for k in sorted(labels_dict, key=int)]

# Normalisation (à remplir après l'EDA)
MEAN = (0.7405, 0.5330, 0.7058)
STD = (0.1404, 0.1952, 0.1388)


def load_split(split: str):
    """Charge un split ("train", "val" ou "test") et renvoie (images, labels) en numpy."""
    DATA_DIR.mkdir(exist_ok=True)
    dataset = PathMNIST(split=split, download=True, size=IMG_SIZE, root=str(DATA_DIR))
    images = dataset.imgs                 # (N, H, W, 3), uint8
    labels = dataset.labels.squeeze()     # (N, 1) -> (N,)
    return images, labels


if __name__ == "__main__":
    # Ce bloc ne s'exécute que si on lance directement ce fichier
    print("Classes :", CLASS_NAMES)
    for split in ["train", "val", "test"]:
        images, labels = load_split(split)
        print(f"\n--- {split} ---")
        print("Images :", images.shape, "| pixels min/max :", images.min(), images.max())
        print("Labels :", labels.shape, "| valeurs min/max :", labels.min(), labels.max())