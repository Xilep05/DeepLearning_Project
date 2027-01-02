"""Le modèle de diffusion recopie-t-il des images d'entraînement ?

Pour chaque image, on cherche l'image de train la plus proche dans sa classe (retournements compris,
car l'entraînement en utilise), avec deux mesures :
  - pixels    : écart quadratique moyen (RMSE) entre images dans [0, 1]. Attention : favorise les images
                peu contrastées, qui sont "proches" de tout sans rien recopier ;
  - structure : corrélation des images après avoir retiré la couleur moyenne (1 = même dessin).
Une mesure seule ne dit rien, donc on compare trois groupes :
  - generated : images générées ;
  - real      : images de validation, qui ne viennent pas du train (référence) ;
  - copies    : images de train retournées et bruitées, que le test DOIT détecter (contrôle).
"suspicious" = part des images plus proches du train que les 5 % de vraies images les plus proches
(par classe). Sans copie, on attend donc environ 5 %.

Limite : pour les images unies (surtout "background"), il n'y a presque pas de structure à comparer.

Usage (depuis la racine du repo ; environ 7 min sur CPU) :
    python -m src.generative.check_copies
Résultats : reports/diffusion_copies.csv, reports/figures/diffusion_nearest_train.png
"""
import argparse

import numpy as np
import pandas as pd
import torch

from src.data import CLASS_NAMES, SEED, load_split
from src.generative.cvae import NUM_CLASSES
from src.generative.evaluate_generated import ROOT, load_generator, to_01

FLIPS = [(), (3,), (2,), (2, 3)]   # identité, horizontal, vertical, les deux


def to_float(x):
    """uint8 (N, 64, 64, 3) -> float [0, 1] (N, 3, 64, 64)."""
    return torch.from_numpy(x).permute(0, 3, 1, 2).float() / 255


def structure(x):
    """Retire la moyenne de chaque canal puis norme : le produit scalaire devient une corrélation."""
    return torch.nn.functional.normalize((x - x.mean((2, 3), keepdim=True)).flatten(1), dim=1)


def generate(path, n_per_class, seed=SEED):
    """n_per_class images par classe, dans [0, 1]."""
    torch.manual_seed(seed)
    y = torch.arange(NUM_CLASSES).repeat_interleave(n_per_class)
    return to_01(load_generator(path).eval().sample(y)), y


def pick(x, y, n, rng):
    """n images par classe, tirées au hasard, et leurs indices."""
    ids = np.concatenate([rng.choice(np.where(y == c)[0], n, replace=False) for c in range(NUM_CLASSES)])
    return to_float(x[ids]), torch.from_numpy(y[ids]).long(), ids


def nearest(x, y, x_train, y_train):
    """Image de train la plus proche de chaque image : {mesure: (valeurs, indices)}."""
    res = {k: (torch.empty(len(x)), torch.empty(len(x), dtype=torch.long)) for k in ("pixels", "structure")}
    for c in range(NUM_CLASSES):
        q = torch.where(y == c)[0]
        ids = torch.from_numpy(np.where(y_train == c)[0])
        ref = to_float(x_train[ids.numpy()])
        flat, struct = ref.flatten(1), structure(ref)
        flips = [x[q].flip(f) if f else x[q] for f in FLIPS]
        rmse = torch.stack([torch.cdist(f.flatten(1), flat) for f in flips]).amin(0) / flat.shape[1] ** 0.5
        corr = torch.stack([structure(f) @ struct.T for f in flips]).amax(0)
        for k, best in (("pixels", rmse.min(1)), ("structure", corr.max(1))):
            res[k][0][q], res[k][1][q] = best.values, ids[best.indices]
    return res


def save_pairs(x, y, res, x_train, path):
    """Pour chaque classe, les 2 images générées les plus proches du train (structure) et leurs voisines."""
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(NUM_CLASSES, 6, figsize=(8, 13))
    for c in range(NUM_CLASSES):
        q = torch.where(y == c)[0]
        for k, i in enumerate(q[res["structure"][0][q].argsort(descending=True)[:2]]):
            panels = [(CLASS_NAMES[c][:24], x[i].permute(1, 2, 0)),
                      (f"train, pixels {res['pixels'][0][i]:.2f}", x_train[res["pixels"][1][i]]),
                      (f"train, structure {res['structure'][0][i]:.2f}", x_train[res["structure"][1][i]])]
            for j, (title, img) in enumerate(panels):
                axes[c, 3 * k + j].imshow(img)
                axes[c, 3 * k + j].set_title(title, fontsize=6, fontweight="bold" if j == 0 else "normal")
                axes[c, 3 * k + j].axis("off")
    plt.tight_layout()
    plt.savefig(path, dpi=130)
    plt.close()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--generator", default=str(ROOT / "models" / "diffusion" / "model.pt"))
    p.add_argument("--n-per-class", type=int, default=10)
    p.add_argument("--generated", help="images déjà générées : fichier torch (images [0, 1], labels)")
    args = p.parse_args()

    x_train, y_train = load_split("train")
    x_val, y_val = load_split("val")
    x_gen, y_gen = torch.load(args.generated) if args.generated else generate(args.generator, args.n_per_class)

    rng = np.random.default_rng(SEED)
    torch.manual_seed(SEED)
    x_real, y_real, _ = pick(x_val, y_val, 100, rng)
    x_copy, y_copy, ids_copy = pick(x_train, y_train, 10, rng)
    x_copy = (x_copy.flip(3) + 0.03 * torch.randn_like(x_copy)).clamp(0, 1)

    groups = {"generated": (x_gen, y_gen), "real": (x_real, y_real), "copies": (x_copy, y_copy)}
    res = {name: nearest(x, y, x_train, y_train) for name, (x, y) in groups.items()}
    for k in ("pixels", "structure"):
        print(f"copies retrouvées ({k}) : {(res['copies'][k][1].numpy() == ids_copy).mean():.0%}")

    ref = res["real"]
    low = torch.stack([ref["pixels"][0][y_real == c].quantile(0.05) for c in range(NUM_CLASSES)])
    high = torch.stack([ref["structure"][0][y_real == c].quantile(0.95) for c in range(NUM_CLASSES)])
    rows = []
    for name, (x, y) in groups.items():
        pix, struct = res[name]["pixels"][0], res[name]["structure"][0]
        rows.append({"images": name, "n": len(y),
                     "contrast_median": float(x.std((2, 3)).mean(1).median()),
                     "pixels_median": float(pix.median()),
                     "pixels_suspicious": float((pix < low[y]).float().mean()),
                     "structure_median": float(struct.median()),
                     "structure_max": float(struct.max()),
                     "structure_suspicious": float((struct > high[y]).float().mean())})
    table = pd.DataFrame(rows).round(3)
    table.to_csv(ROOT / "reports" / "diffusion_copies.csv", index=False)
    print(table.to_string(index=False))
    save_pairs(x_gen, y_gen, res["generated"], x_train, ROOT / "reports" / "figures" / "diffusion_nearest_train.png")


if __name__ == "__main__":
    main()
