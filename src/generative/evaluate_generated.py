"""Passe les images générées dans le classifieur entraîné et mesure si la classe demandée
est bien reconnue (exigence du sujet : "generated images must be passed through the trained classifier").

    classify_generated(generator, classifier, preprocess) attend :
      - classifier : nn.Module  (N,3,H,W) -> logits (N, 9)
      - preprocess : conversion de nos images [-1, 1] vers le format du classifieur
                     (classifier_preprocess : [0, 1] puis normalisation mean/std de src/data.py,
                     exactement comme les images de val / test du classifieur).

Usage (depuis la racine du repo, une fois le cVAE et le classifieur entraînés) :
    python -m src.generative.evaluate_generated
    python -m src.generative.evaluate_generated --with baseline   # sans les poids du CNN
Résultats : reports/generative_per_class_<cnn|baseline>.csv, reports/figures/generated_samples.png,
            reports/figures/generative_confusion_<cnn|baseline>.png
Pour la diffusion : --generator models/diffusion/model.pt (fichiers diffusion_* au lieu de generative_*).
"""
import argparse
from pathlib import Path

import numpy as np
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
    return generation_metrics(wanted.numpy(), preds)


def generation_metrics(wanted, preds):
    """Accuracy globale, accuracy par classe et matrice de confusion
    (lignes = classe demandée, colonnes = classe prédite)."""
    cm = confusion_matrix(wanted, preds, labels=list(range(NUM_CLASSES)))
    per_class = cm.diagonal() / cm.sum(axis=1)
    return {
        "accuracy": float((preds == wanted).mean()),
        "per_class_accuracy": per_class,
        "confusion_matrix": cm,
    }


@torch.no_grad()
def classify_generated_with_baseline(generator, baseline, n_per_class: int = 200, device="cpu"):
    """Même évaluation avec la baseline (SVM sur features couleur + texture),
    utile tant que les poids du CNN ne sont pas disponibles."""
    from src.baseline.predict import predict_image

    generator.eval().to(device)
    wanted = torch.arange(NUM_CLASSES).repeat_interleave(n_per_class)
    imgs = to_01(generator.sample(wanted, device=device))                # [0, 1]
    imgs = (imgs * 255).round().byte().permute(0, 2, 3, 1).cpu().numpy()   # uint8 (N, 64, 64, 3)
    preds = np.array([predict_image(baseline, img)["class_id"] for img in imgs])
    return generation_metrics(wanted.numpy(), preds)


@torch.no_grad()
def classify_reconstructions(generator, classifier, preprocess, n_per_class: int = 100, device="cpu"):
    """Part des images RÉELLES de validation dont la reconstruction par le cVAE est bien classée.
    Sert à séparer deux causes d'échec : le flou du VAE (reconstructions mal classées aussi)
    ou un mauvais conditionnement par la classe (reconstructions bien classées, générations non)."""
    from src.data import load_split, SEED
    from src.generative.train_cvae import to_model_input

    x_va, y_va = load_split("val")
    rng = np.random.default_rng(SEED)
    by_class = [np.where(y_va == c)[0] for c in range(NUM_CLASSES)]
    idx = np.concatenate([rng.choice(ids, min(n_per_class, len(ids)), replace=False) for ids in by_class])
    x = to_model_input(torch.from_numpy(x_va[idx]).permute(0, 3, 1, 2)).to(device)
    y = torch.from_numpy(y_va[idx]).long().to(device)
    generator.eval().to(device)
    classifier.eval().to(device)
    mu, _ = generator.encode(x, y)
    real = classifier(preprocess(x)).argmax(1)
    recon = classifier(preprocess(generator.decode(mu, y))).argmax(1)
    per_class = [float((recon[y == c] == c).float().mean()) for c in range(NUM_CLASSES)]
    return {"real_accuracy": float((real == y).float().mean()),
            "reconstruction_accuracy": float((recon == y).float().mean()),
            "reconstruction_per_class": per_class}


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
    """Recharge un générateur : cVAE (train_cvae.py) ou diffusion (train_diffusion.py)."""
    ckpt = torch.load(path, map_location=device)
    if ckpt.get("kind") == "diffusion":
        from src.generative.diffusion import ConditionalDiffusion
        generator = ConditionalDiffusion(base=ckpt["base"])
    else:
        from src.generative.cvae import ConditionalVAE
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
    ax.set_ylabel("class requested from the generator")
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def main():
    import pandas as pd
    from src.data import CLASS_NAMES, SEED
    from src.classifier.predict import load_classifier

    p = argparse.ArgumentParser()
    p.add_argument("--generator", "--cvae", dest="generator", help="cVAE (best.pt) ou diffusion (model.pt)",
                   default=str(ROOT / "models" / "cvae" / "best.pt"))
    p.add_argument("--classifier-path", default=str(ROOT / "models" / "dl_classifier.pt"))
    p.add_argument("--n-per-class", type=int, default=200)
    p.add_argument("--with", dest="classifier", choices=["auto", "cnn", "baseline"], default="auto",
                   help="auto = le CNN si ses poids existent, sinon la baseline")
    args = p.parse_args()
    if args.classifier == "auto":
        args.classifier = "cnn" if Path(args.classifier_path).exists() else "baseline"
    print("Classifieur utilisé :", args.classifier)

    torch.manual_seed(SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # 1) chargement des deux modèles entraînés
    generator = load_generator(args.generator, device)
    # noms de fichiers différents pour que la diffusion n'écrase pas les résultats du cVAE
    is_diffusion = type(generator).__name__ == "ConditionalDiffusion"
    prefix, grid = ("diffusion", "diffusion_samples") if is_diffusion else ("generative", "generated_samples")

    # 2) génération + classification
    if args.classifier == "cnn":
        classifier = load_classifier(args.classifier_path, device=device)
        res = classify_generated(generator, classifier, classifier_preprocess,
                                 n_per_class=args.n_per_class, device=device)
    else:
        from src.baseline.predict import load_baseline
        res = classify_generated_with_baseline(generator, load_baseline(),
                                               n_per_class=args.n_per_class, device=device)
    print(f"Images générées reconnues comme la classe demandée : {res['accuracy']:.1%}")

    # 3) sauvegarde des résultats pour le rapport
    reports = ROOT / "reports"
    (reports / "figures").mkdir(parents=True, exist_ok=True)
    per_class = pd.DataFrame({"class": CLASS_NAMES, "accuracy": res["per_class_accuracy"]})
    if args.classifier == "cnn" and not is_diffusion:   # la diffusion n'a pas d'encodeur : rien à reconstruire
        rec = classify_reconstructions(generator, classifier, classifier_preprocess, device=device)
        print(f"Images réelles bien classées : {rec['real_accuracy']:.1%} | "
              f"leurs reconstructions par le cVAE : {rec['reconstruction_accuracy']:.1%}")
        per_class["reconstruction_accuracy"] = rec["reconstruction_per_class"]
    per_class.to_csv(reports / f"{prefix}_per_class_{args.classifier}.csv", index=False)
    print(per_class.to_string(index=False))
    save_confusion_matrix(res["confusion_matrix"],
                          reports / "figures" / f"{prefix}_confusion_{args.classifier}.png")
    save_sample_grid(generator, reports / "figures" / f"{grid}.png", device=device)
    print("Saved to reports/")


if __name__ == "__main__":
    main()
