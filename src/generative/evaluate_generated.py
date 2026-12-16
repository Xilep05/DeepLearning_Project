"""Passe les images générées dans le classifieur entraîné et mesure si la classe demandée
est bien reconnue (exigence du sujet : "generated images must be passed through the trained classifier").

    classify_generated(generator, classifier, preprocess) attend :
      - classifier : nn.Module  (N,3,H,W) -> logits (N, 9)
      - preprocess : conversion de nos images [-1, 1] vers le format du classifieur
                     (classifier_preprocess : [0, 1] puis normalisation mean/std de src/data.py,
                     exactement comme les images de val / test du classifieur).

Usage (depuis la racine du repo, une fois le cVAE et le classifieur entraînés) :
    python -m src.generative.evaluate_generated
Résultats : reports/generative_per_class.csv, reports/figures/generated_samples.png,
            reports/figures/generative_confusion.png
"""
import argparse
from pathlib import Path

import torch
from sklearn.metrics import confusion_matrix

from src.generative.cvae import NUM_CLASSES


ROOT = Path(__file__).resolve().parent.parent.parent


def to_01(x: torch.Tensor) -> torch.Tensor:
    """[-1, 1] -> [0, 1]. Preprocess par défaut si le classifieur attend des images dans [0, 1]."""
    return ((x + 1) / 2).clamp(0, 1)


@torch.no_grad()
def classify_generated(generator, classifier, preprocess=to_01, n_per_class: int = 200, device="cpu"):
    """Génère n_per_class images par classe, les classe, et renvoie les métriques.

    Retourne un dict : accuracy globale, accuracy par classe, matrice de confusion
    (lignes = classe demandée, colonnes = classe prédite).
    """
    generator.eval().to(device)
    classifier.eval().to(device)

    wanted = torch.arange(NUM_CLASSES).repeat_interleave(n_per_class)
    preds = []
    for chunk in wanted.split(256):
        imgs = generator.sample(chunk, device=device)
        preds.append(classifier(preprocess(imgs)).argmax(1).cpu())
    preds = torch.cat(preds).numpy()
    wanted = wanted.numpy()

    cm = confusion_matrix(wanted, preds, labels=list(range(NUM_CLASSES)))
    per_class = cm.diagonal() / cm.sum(axis=1)
    return {
        "accuracy": float((preds == wanted).mean()),
        "per_class_accuracy": per_class,
        "confusion_matrix": cm,
    }


def classifier_preprocess(x: torch.Tensor) -> torch.Tensor:
    """[-1, 1] -> [0, 1] -> normalisation avec la moyenne / l'écart-type du train
    (mêmes prétraitements que get_transforms(train=False) dans src/classifier/dataset.py)."""
    from src.data import MEAN, STD
    mean = torch.tensor(MEAN, device=x.device).view(1, 3, 1, 1)
    std = torch.tensor(STD, device=x.device).view(1, 3, 1, 1)
    return (to_01(x) - mean) / std


def save_sample_grid(generator, path, n_per_class=8, device="cpu"):
    """Figure : une ligne par classe, n_per_class images générées par ligne."""
    import matplotlib.pyplot as plt
    from src.data import CLASS_NAMES

    y = torch.arange(NUM_CLASSES).repeat_interleave(n_per_class)
    imgs = to_01(generator.sample(y, device=device)).cpu()
    fig, axes = plt.subplots(NUM_CLASSES, n_per_class, figsize=(n_per_class * 1.1, NUM_CLASSES * 1.2))
    for i, ax in enumerate(axes.flat):
        ax.imshow(imgs[i].permute(1, 2, 0))
        ax.axis("off")
    for c in range(NUM_CLASSES):
        axes[c, 0].set_title(CLASS_NAMES[c], fontsize=7, loc="left")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def load_generator(path, device="cpu"):
    """Recharge le cVAE sauvegardé par train_cvae.py."""
    from src.generative.cvae import ConditionalVAE
    ckpt = torch.load(path, map_location=device)
    generator = ConditionalVAE(latent_dim=ckpt["latent_dim"])
    generator.load_state_dict(ckpt["model"])
    return generator


def save_confusion_matrix(cm, path):
    """Matrice de confusion normalisée par ligne (= par classe demandée)."""
    import matplotlib.pyplot as plt
    from sklearn.metrics import ConfusionMatrixDisplay

    short = ["ADI", "BACK", "DEB", "LYM", "MUC", "MUS", "NORM", "STR", "TUM"]
    fig, ax = plt.subplots(figsize=(8, 7))
    ConfusionMatrixDisplay(cm / cm.sum(axis=1, keepdims=True), display_labels=short).plot(
        ax=ax, cmap="Blues", values_format=".2f", colorbar=False)
    ax.set_xlabel("predicted by the classifier")
    ax.set_ylabel("class requested from the cVAE")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def main():
    import pandas as pd
    from src.data import CLASS_NAMES, SEED
    from src.classifier.predict import load_classifier

    p = argparse.ArgumentParser()
    p.add_argument("--cvae", default=str(ROOT / "models" / "cvae" / "best.pt"))
    p.add_argument("--classifier", default=str(ROOT / "models" / "dl_classifier.pt"))
    p.add_argument("--n-per-class", type=int, default=200)
    args = p.parse_args()

    torch.manual_seed(SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # 1) chargement des deux modèles entraînés
    generator = load_generator(args.cvae, device)
    classifier = load_classifier(args.classifier, device=device)

    # 2) génération + classification
    res = classify_generated(generator, classifier, classifier_preprocess,
                             n_per_class=args.n_per_class, device=device)
    print(f"Images générées reconnues comme la classe demandée : {res['accuracy']:.1%}")

    # 3) sauvegarde des résultats pour le rapport
    reports = ROOT / "reports"
    (reports / "figures").mkdir(parents=True, exist_ok=True)
    per_class = pd.DataFrame({"class": CLASS_NAMES, "accuracy": res["per_class_accuracy"]})
    per_class.to_csv(reports / "generative_per_class.csv", index=False)
    print(per_class.to_string(index=False))
    save_confusion_matrix(res["confusion_matrix"], reports / "figures" / "generative_confusion.png")
    save_sample_grid(generator, reports / "figures" / "generated_samples.png", device=device)
    print("Saved to reports/")


if __name__ == "__main__":
    main()
