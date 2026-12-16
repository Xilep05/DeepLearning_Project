"""Sauvegarde, chargement et prédiction : l'interface utilisée par le reste du projet
(IA générative, application LangChain / Gradio).

Utilisation :
    from src.classifier.predict import load_classifier, predict_image
    model = load_classifier()
    result = predict_image(model, image)   # image : chemin, PIL.Image ou numpy (H, W, 3) uint8
    result["label"], result["confidence"], result["probabilities"]
"""
from pathlib import Path

import torch

from src.data import CLASS_NAMES, IMG_SIZE, load_image
from src.classifier.dataset import get_transforms, MEAN, STD
from src.classifier.model import build_model

# dossier models/ à la racine du repo (non versionné, cf. .gitignore)
DEFAULT_PATH = Path(__file__).resolve().parent.parent.parent / "models" / "dl_classifier.pt"


def save_classifier(model, model_name, model_kwargs, path=DEFAULT_PATH, extra=None):
    """Sauvegarde les poids ET tout ce qu'il faut pour reconstruire le modèle et préparer les images."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "model_name": model_name,
        "model_kwargs": model_kwargs,
        "state_dict": model.state_dict(),
        "img_size": IMG_SIZE,
        "mean": MEAN,
        "std": STD,
        "class_names": CLASS_NAMES,
        "extra": extra or {},          # ex : métriques de test, date, config
    }, path)
    print(f"Model saved to {path}")


def load_classifier(path=DEFAULT_PATH, device="cpu"):
    """Recharge le modèle sauvegardé, prêt pour la prédiction."""
    checkpoint = torch.load(path, map_location=device)
    kwargs = dict(checkpoint["model_kwargs"])
    if checkpoint["model_name"] == "resnet18":
        kwargs["pretrained"] = False   # les poids viennent du checkpoint, inutile de retélécharger ImageNet
    model = build_model(checkpoint["model_name"], **kwargs)
    model.load_state_dict(checkpoint["state_dict"])
    model.to(device)
    model.eval()
    return model


def prepare_image(image):
    """Met n'importe quelle image au format attendu par le modèle : tensor (1, 3, 64, 64) normalisé.
    Accepte un chemin, une PIL.Image ou un tableau numpy (H, W, 3) en uint8 [0, 255] (cf. load_image)."""
    x = get_transforms(train=False)(load_image(image))   # mêmes prétraitements que val / test
    return x.unsqueeze(0)                                # ajoute la dimension batch : (3, H, W) -> (1, 3, H, W)


@torch.no_grad()
def predict_image(model, image, device="cpu"):
    """Prédit la classe d'une image. Renvoie un dictionnaire facile à afficher dans Gradio."""
    x = prepare_image(image).to(device)
    probs = torch.softmax(model(x), dim=1)[0].cpu().numpy()
    k = int(probs.argmax())
    return {
        "class_id": k,
        "label": CLASS_NAMES[k],
        "confidence": float(probs[k]),
        "probabilities": {name: float(p) for name, p in zip(CLASS_NAMES, probs)},
    }
