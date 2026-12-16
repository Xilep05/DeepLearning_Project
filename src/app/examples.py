"""Images d'exemple pour la démo : une image du test set par classe.

Les images viennent du test set (jamais vu à l'entraînement), pour que la démo soit honnête.
Elles sont extraites au premier lancement de l'app dans examples/ (dossier non versionné).
"""
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent.parent
EXAMPLES_DIR = ROOT / "examples"


def get_example_images():
    """Renvoie la liste des chemins des images d'exemple, en les créant si besoin.
    Renvoie une liste vide si le dataset n'est pas disponible (l'app marche quand même)."""
    if not any(EXAMPLES_DIR.glob("*.png")):
        try:
            from src.data import load_split, CLASS_NAMES, SEED
            X, y = load_split("test")
        except Exception:
            return []
        EXAMPLES_DIR.mkdir(exist_ok=True)
        rng = np.random.default_rng(SEED)              # toujours les mêmes images
        for c, name in enumerate(CLASS_NAMES):
            i = rng.choice(np.where(y == c)[0])         # une image au hasard de la classe c
            Image.fromarray(X[i]).save(EXAMPLES_DIR / f"{c}_{name.replace(' ', '_')}.png")
    return sorted(str(p) for p in EXAMPLES_DIR.glob("*.png"))
