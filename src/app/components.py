"""Les 4 briques IA du projet, réunies derrière des fonctions simples.

    classify_baseline(image)   -> baseline ML (SVM)          : src/baseline/predict.py
    classify_cnn(image)        -> classifieur deep learning  : src/classifier/predict.py
    generate_image(class_name) -> IA générative (cVAE)       : src/generative/cvae.py
    answer_question(question)  -> LLM + RAG                  : src/rag/rag.py

Chaque modèle est chargé UNE seule fois (au premier appel), puis gardé en mémoire.
Si une brique n'est pas prête (poids pas encore entraînés, Ollama éteint...),
la fonction lève ComponentNotReady avec un message clair : l'application continue
de tourner et affiche ce message au lieu de planter.
"""
from pathlib import Path

import numpy as np

from src.data import CLASS_NAMES

ROOT = Path(__file__).resolve().parent.parent.parent
MODELS_DIR = ROOT / "models"

# Mots-clés (anglais + français) pour retrouver une classe dans un prompt texte
CLASS_KEYWORDS = {
    "adipose": ["adipose", "adipeux", "graisse", "fat"],
    "background": ["background", "fond", "arrière-plan"],
    "debris": ["debris", "débris", "nécrose", "necrosis"],
    "lymphocytes": ["lymphocyte"],
    "mucus": ["mucus"],
    "smooth muscle": ["muscle"],
    "normal colon mucosa": ["mucosa", "muqueuse", "normal"],
    "cancer-associated stroma": ["stroma"],
    "colorectal adenocarcinoma epithelium": ["adenocarcinoma", "adénocarcinome", "tumour", "tumor",
                                             "tumeur", "cancer", "epithelium", "épithélium"],
}


class ComponentNotReady(Exception):
    """Une brique du projet n'est pas encore disponible."""


# ---------------------------------------------------------------------------
# Chargement des modèles (une seule fois)
# ---------------------------------------------------------------------------
_loaded = {}   # modèles déjà chargés : {"baseline": ..., "cnn": ..., "cvae": ...}


def _load_once(name, load):
    """Appelle load() au premier appel, puis renvoie toujours le même modèle."""
    if name not in _loaded:
        _loaded[name] = load()
    return _loaded[name]


def _load_baseline():
    path = MODELS_DIR / "baseline.joblib"
    if not path.exists():
        raise ComponentNotReady(
            "Baseline : models/baseline.joblib introuvable. "
            "Lancer notebooks/02_baseline.ipynb pour l'entraîner et la sauvegarder.")
    from src.baseline.predict import load_baseline
    return load_baseline(path)


def _load_cnn():
    try:
        from src.classifier.predict import load_classifier
    except ImportError:
        raise ComponentNotReady("Classifieur DL : PyTorch n'est pas installé.")
    path = MODELS_DIR / "dl_classifier.pt"
    if not path.exists():
        raise ComponentNotReady(
            "Classifieur DL : models/dl_classifier.pt introuvable. "
            "Récupérer les poids entraînés (notebooks/03_dl_classifier.ipynb).")
    return load_classifier(path)


def _load_cvae():
    try:
        import torch
        from src.generative.cvae import ConditionalVAE
    except ImportError:
        raise ComponentNotReady("IA générative : PyTorch n'est pas installé.")
    path = MODELS_DIR / "cvae" / "best.pt"
    if not path.exists():
        raise ComponentNotReady(
            "IA générative : models/cvae/best.pt introuvable. "
            "Entraîner le cVAE : python -m src.generative.train_cvae --epochs 30")
    checkpoint = torch.load(path, map_location="cpu")
    model = ConditionalVAE(latent_dim=checkpoint["latent_dim"])
    model.load_state_dict(checkpoint["model"])
    model.eval()
    return model


# ---------------------------------------------------------------------------
# 1) et 2) Classification : baseline ML et CNN
# ---------------------------------------------------------------------------
def classify_baseline(image):
    """Classe une image avec la baseline. Renvoie le dict de src/baseline/predict.py."""
    baseline = _load_once("baseline", _load_baseline)
    from src.baseline.predict import predict_image
    return predict_image(baseline, image)


def classify_cnn(image):
    """Classe une image avec le CNN. Renvoie le dict de src/classifier/predict.py."""
    cnn = _load_once("cnn", _load_cnn)
    from src.classifier.predict import predict_image
    return predict_image(cnn, image)


def classify_both(image):
    """Classe une image avec les deux modèles. Un modèle pas prêt renvoie {"error": message}."""
    results = {}
    for name, classify in [("baseline", classify_baseline), ("cnn", classify_cnn)]:
        try:
            results[name] = classify(image)
        except ComponentNotReady as e:
            results[name] = {"error": str(e)}
    return results


# ---------------------------------------------------------------------------
# 3) IA générative (VAE conditionnel)
# ---------------------------------------------------------------------------
def find_class(text):
    """Retrouve la classe demandée dans un texte libre (ex : "génère des lymphocytes").
    Renvoie le nom de la classe, ou None si aucun mot-clé n'est trouvé."""
    text = text.lower()
    # on teste d'abord le nom exact de la classe, puis les mots-clés
    for name in CLASS_NAMES:
        if name in text:
            return name
    for name, keywords in CLASS_KEYWORDS.items():
        if any(k in text for k in keywords):
            return name
    return None


def generate_image(class_name, seed=None):
    """Génère une image 64x64 de la classe demandée avec le cVAE.
    Renvoie un tableau numpy (64, 64, 3) en uint8, prêt à être affiché ou classé."""
    if class_name not in CLASS_NAMES:
        raise ValueError(f"Classe inconnue : {class_name}")
    cvae = _load_once("cvae", _load_cvae)

    import torch
    if seed is not None:
        torch.manual_seed(seed)
    label = torch.tensor([CLASS_NAMES.index(class_name)])
    img = cvae.sample(label)[0]                                   # (3, 64, 64) dans [-1, 1]
    img = img.permute(1, 2, 0).numpy()                            # -> (64, 64, 3)
    return ((img + 1) / 2 * 255).clip(0, 255).astype(np.uint8)    # -> uint8 [0, 255]


# ---------------------------------------------------------------------------
# 4) LLM + RAG
# ---------------------------------------------------------------------------
def answer_question(question):
    """Répond à une question sur le dataset / l'histologie avec le RAG (src/rag/rag.py)."""
    try:
        from src.rag.rag import answer
        return answer(question)
    except Exception as e:   # Ollama éteint, modèle pas téléchargé, dépendance manquante...
        raise ComponentNotReady(f"RAG : erreur pendant la réponse ({e}). "
                                "Vérifier que `ollama serve` tourne et que les modèles sont téléchargés.")
