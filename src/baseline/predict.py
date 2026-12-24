"""Sauvegarde, chargement et prédiction de la baseline : l'interface utilisée par le reste du projet
(IA générative, application LangChain / Gradio). Même format que src/classifier/predict.py.

Utilisation :
    from src.baseline.predict import load_baseline, predict_image
    baseline = load_baseline()
    result = predict_image(baseline, image)   # image : chemin, PIL.Image ou numpy (H, W, 3) uint8
    result["label"], result["confidence"], result["probabilities"]
"""
from pathlib import Path

import joblib

from src.data import CLASS_NAMES, IMG_SIZE, load_image
from src.baseline.features import extract_one, combine

# models/baseline.joblib à la racine du repo (non versionné, cf. .gitignore)
DEFAULT_PATH = Path(__file__).resolve().parent.parent.parent / "models" / "baseline.joblib"


def save_baseline(model, families, path=DEFAULT_PATH, extra=None):
    """Sauvegarde le modèle ET la liste des features qu'il attend."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({
        "model": model,                 # pipeline standardisation + SVM, calibré (predict_proba disponible)
        "families": list(families),     # ex : ["color", "lbp", "glcm"]
        "img_size": IMG_SIZE,
        "class_names": CLASS_NAMES,
        "extra": extra or {},           # ex : scores de validation / test
    }, path)
    print(f"Baseline saved to {path}")


def load_baseline(path=DEFAULT_PATH):
    """Recharge la baseline sauvegardée, prête pour la prédiction."""
    return joblib.load(path)


def predict_image(baseline, image):
    """Prédit la classe d'une image. Renvoie un dictionnaire facile à afficher dans Gradio."""
    img = load_image(image)                      # numpy (64, 64, 3) uint8, comme le dataset
    feats = extract_one(img)
    x = combine({f: feats[f][None, :] for f in baseline["families"]}, baseline["families"])   # (1, d)
    probs = baseline["model"].predict_proba(x)[0]
    k = int(probs.argmax())
    return {
        "class_id": k,
        "label": CLASS_NAMES[k],
        "confidence": float(probs[k]),
        "probabilities": {name: float(p) for name, p in zip(CLASS_NAMES, probs)},
    }
