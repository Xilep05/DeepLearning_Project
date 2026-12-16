"""Chargement commun du dataset PathMNIST pour tout le groupe."""
from pathlib import Path

import numpy as np
from medmnist import PathMNIST, INFO
from PIL import Image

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


def load_image(image):
    """Met n'importe quelle image au format du dataset : numpy (IMG_SIZE, IMG_SIZE, 3) uint8.
    Accepte un chemin, une PIL.Image ou un tableau numpy (H, W, 3) en uint8 [0, 255].
    Utilisé par les deux classifieurs (src/baseline/predict.py et src/classifier/predict.py).
    Attention (IA générative) : une image générée en float dans [-1, 1] doit d'abord être
    convertie en uint8 : ((img + 1) / 2 * 255).astype(np.uint8)."""
    if isinstance(image, (str, Path)):
        image = Image.open(image)
    if isinstance(image, np.ndarray):
        image = Image.fromarray(image.astype(np.uint8))
    image = image.convert("RGB")
    if image.size != (IMG_SIZE, IMG_SIZE):
        image = image.resize((IMG_SIZE, IMG_SIZE), Image.BILINEAR)
    return np.array(image)


if __name__ == "__main__":
    # Ce bloc ne s'exécute que si on lance directement ce fichier
    print("Classes :", CLASS_NAMES)
    for split in ["train", "val", "test"]:
        images, labels = load_split(split)
        print(f"\n--- {split} ---")
        print("Images :", images.shape, "| pixels min/max :", images.min(), images.max())
        print("Labels :", labels.shape, "| valeurs min/max :", labels.min(), labels.max())