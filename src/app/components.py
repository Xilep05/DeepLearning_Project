"""Les 4 briques IA du projet, réunies derrière des fonctions simples.

    classify_baseline(image)  -> baseline ML (Victor)        : src/baseline/predict.py
    classify_cnn(image)       -> classifieur deep learning (Yann) : src/classifier/predict.py
    generate_image(class_name)-> IA générative, cVAE (Guilhem) : src/generative/cvae.py
    answer_question(question) -> LLM + RAG (Hugo)            : src/rag/

Chaque modèle est chargé UNE seule fois (au premier appel), puis gardé en mémoire.
Si une brique n'est pas encore prête (branche pas mergée, poids pas entraînés...),
la fonction lève ComponentNotReady avec un message clair : l'application continue
de tourner et affiche ce message au lieu de planter.
"""
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
MODELS_DIR = ROOT / "models"

from src.rag.config import LLM_MODEL   # modèle Ollama commun (assistant + RAG)

# Les 9 classes de PathMNIST (même ordre que medmnist.INFO["pathmnist"]["label"])
# Recopiées ici pour que l'appli puisse démarrer même sans medmnist installé.
CLASS_NAMES = [
    "adipose", "background", "debris", "lymphocytes", "mucus", "smooth muscle",
    "normal colon mucosa", "cancer-associated stroma", "colorectal adenocarcinoma epithelium",
]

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


# Cache des modèles déjà chargés : {"baseline": ..., "cnn": ..., "cvae": ...}
_loaded = {}


# ---------------------------------------------------------------------------
# 1) Baseline ML (SVM sur features couleur + texture)
# ---------------------------------------------------------------------------
def classify_baseline(image):
    """Classe une image avec la baseline. Renvoie le dict de src/baseline/predict.py."""
    if "baseline" not in _loaded:
        path = MODELS_DIR / "baseline.joblib"
        if not path.exists():
            raise ComponentNotReady(
                "Baseline : models/baseline.joblib introuvable. "
                "Lancer notebooks/02_baseline.ipynb pour l'entraîner et la sauvegarder.")
        from src.baseline.predict import load_baseline
        _loaded["baseline"] = load_baseline(path)

    from src.baseline.predict import predict_image
    return predict_image(_loaded["baseline"], image)


# ---------------------------------------------------------------------------
# 2) Classifieur deep learning (ResNet18 fine-tuné)
# ---------------------------------------------------------------------------
def classify_cnn(image):
    """Classe une image avec le CNN. Renvoie le dict de src/classifier/predict.py."""
    if "cnn" not in _loaded:
        try:
            from src.classifier.predict import load_classifier
        except ImportError:
            raise ComponentNotReady(
                "Classifieur DL : src/classifier/predict.py absent "
                "(branche feature/classifier pas encore mergée dans main).")
        path = MODELS_DIR / "dl_classifier.pt"
        if not path.exists():
            raise ComponentNotReady(
                "Classifieur DL : models/dl_classifier.pt introuvable. "
                "Récupérer les poids entraînés (notebooks/03_dl_classifier.ipynb).")
        _loaded["cnn"] = load_classifier(path)

    from src.classifier.predict import predict_image
    return predict_image(_loaded["cnn"], image)


def classify_both(image):
    """Classe une image avec les deux modèles. Un modèle pas prêt renvoie {"error": message}."""
    results = {}
    for name, fn in [("baseline", classify_baseline), ("cnn", classify_cnn)]:
        try:
            results[name] = fn(image)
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

    if "cvae" not in _loaded:
        try:
            import torch
            from src.generative.cvae import ConditionalVAE
        except ImportError:
            raise ComponentNotReady(
                "IA générative : src/generative/cvae.py absent "
                "(branche feature/generative pas encore mergée dans main).")
        path = MODELS_DIR / "cvae" / "best.pt"
        if not path.exists():
            raise ComponentNotReady(
                "IA générative : models/cvae/best.pt introuvable. "
                "Entraîner le cVAE : python -m src.generative.train_cvae --epochs 30")
        checkpoint = torch.load(path, map_location="cpu")
        model = ConditionalVAE(latent_dim=checkpoint["latent_dim"])
        model.load_state_dict(checkpoint["model"])
        model.eval()
        _loaded["cvae"] = model

    import torch
    if seed is not None:
        torch.manual_seed(seed)
    label = torch.tensor([CLASS_NAMES.index(class_name)])
    img = _loaded["cvae"].sample(label)[0]                  # (3, 64, 64) dans [-1, 1]
    img = img.permute(1, 2, 0).numpy()                      # -> (64, 64, 3)
    return ((img + 1) / 2 * 255).clip(0, 255).astype(np.uint8)   # -> uint8 [0, 255]


# ---------------------------------------------------------------------------
# 4) LLM + RAG
# ---------------------------------------------------------------------------
def answer_question(question):
    """Répond à une question sur le dataset / l'histologie.

    Interface attendue du module RAG de Hugo :
        src/rag/rag.py  avec une fonction  answer(question: str) -> str
    Tant qu'il n'existe pas, on interroge directement le LLM Ollama
    (sans recherche documentaire), en le signalant dans la réponse.
    """
    try:
        from src.rag.rag import answer
    except ImportError:
        answer = None

    if answer is not None:
        try:
            return answer(question)
        except Exception as e:   # Ollama éteint, modèle pas téléchargé...
            raise ComponentNotReady(f"RAG : erreur pendant la réponse ({e}). "
                                    "Vérifier que `ollama serve` tourne et que les modèles sont téléchargés.")

    # Solution de secours : LLM seul, sans RAG
    try:
        from langchain_ollama import ChatOllama
        llm = ChatOllama(model=LLM_MODEL, temperature=0)
        prompt = (
            "You are an assistant for a project on the PathMNIST dataset (colorectal cancer "
            "histology, H&E stained 64x64 patches, 9 classes: " + ", ".join(CLASS_NAMES) + "). "
            "Answer briefly.\n\nQuestion: " + question
        )
        reply = llm.invoke(prompt).content
    except Exception as e:
        raise ComponentNotReady(f"LLM : impossible de joindre Ollama ({e}). Lancer `ollama serve`.")
    return "[RAG pas encore branché : réponse du LLM seul]\n\n" + reply
