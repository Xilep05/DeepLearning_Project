"""Effet de la guidance sur les images du modèle de diffusion : classe reconnue vs diversité.

Une guidance forte donne des images plus typiques de leur classe, donc mieux reconnues par le
classifieur, mais moins variées. L'accuracy seule ne montre pas cette perte : on mesure aussi
  - diversity        : écart-type des pixels entre images d'une même classe, moyenné sur les classes ;
  - light_background : part des images "background" claires (luminosité moyenne > 0.8). Environ
                       22 % des vraies le sont, les autres vont du violet foncé au mauve.
La première ligne du tableau donne les mêmes mesures sur de vraies images de validation.

Usage (depuis la racine du repo) :
    python -m src.generative.compare_guidance --generator models/diffusion/model.pt
Résultat : reports/diffusion_guidance.csv
"""
import argparse

import numpy as np
import pandas as pd
import torch

from src.classifier.predict import load_classifier
from src.data import CLASS_NAMES, SEED, load_split
from src.generative.cvae import NUM_CLASSES
from src.generative.evaluate_generated import ROOT, classifier_preprocess, load_generator, to_01


@torch.no_grad()
def measure(x, y, classifier, device):
    """x : images dans [-1, 1] (N, 3, 64, 64) ; y : classes demandées (N,)."""
    preds = torch.cat([classifier(classifier_preprocess(b.to(device))).argmax(1).cpu() for b in x.split(256)])
    img = to_01(x)
    background = img[y == CLASS_NAMES.index("background")]
    return {
        "accuracy": float((preds == y).float().mean()),
        "diversity": float(np.mean([img[y == c].std(dim=0).mean() for c in range(NUM_CLASSES)])),
        "light_background": float((background.mean(dim=(1, 2, 3)) > 0.8).float().mean()),
    }


def real_images(n_per_class):
    """n_per_class vraies images de validation par classe, dans [-1, 1]."""
    x, y = load_split("val")
    rng = np.random.default_rng(SEED)
    idx = np.concatenate([rng.choice(np.where(y == c)[0], n_per_class, replace=False) for c in range(NUM_CLASSES)])
    return torch.from_numpy(x[idx]).permute(0, 3, 1, 2).float() / 127.5 - 1, torch.from_numpy(y[idx]).long()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--generator", default=str(ROOT / "models" / "diffusion" / "model.pt"))
    p.add_argument("--classifier-path", default=str(ROOT / "models" / "dl_classifier.pt"))
    p.add_argument("--guidance", type=float, nargs="+", default=[1, 2, 3])
    p.add_argument("--n-per-class", type=int, default=100)
    args = p.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    generator = load_generator(args.generator, device).to(device).eval()
    classifier = load_classifier(args.classifier_path, device=device)

    x, y = real_images(args.n_per_class)
    rows = [{"images": "real (validation)", **measure(x, y, classifier, device)}]
    for g in args.guidance:
        torch.manual_seed(SEED)   # même bruit de départ pour chaque guidance : seule la guidance change
        x = generator.sample(y, device=device, guidance=g).cpu()
        rows.append({"images": f"guidance {g:g}", **measure(x, y, classifier, device)})
        print(rows[-1], flush=True)

    table = pd.DataFrame(rows)
    table.to_csv(ROOT / "reports" / "diffusion_guidance.csv", index=False)
    print(table.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
