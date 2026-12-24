"""Choix de beta pour le cVAE (poids de la KL dans la perte, cf. TP2 VAE : perte = reconstruction + KL).

Petit beta : reconstructions plus nettes, mais l'espace latent suit moins bien N(0, I),
donc les images tirées au hasard (génération) sont moins réalistes.
Grand beta : espace latent plus régulier, mais images plus floues.

Protocole (rapide, pour comparer, pas pour le modèle final) :
    - chaque beta est entraîné quelques epochs sur un sous-échantillon stratifié du train ;
    - on mesure sur la validation la reconstruction (MSE par image) et la KL ;
    - on génère n images par classe et on regarde si un classifieur entraîné
      reconnaît la classe demandée (taux de reconnaissance).

Usage (depuis la racine du repo) :
    python -m src.generative.beta_search
Résultats : reports/cvae_beta_search.csv
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from src.data import SEED, load_split
from src.generative.cvae import NUM_CLASSES, ConditionalVAE, vae_loss
from src.generative.train_cvae import to_model_input, to_tensor_dataset

ROOT = Path(__file__).resolve().parent.parent.parent


def stratified_indices(labels, n, seed=SEED):
    """n indices tirés en gardant la proportion de chaque classe."""
    rng = np.random.default_rng(seed)
    idx = [rng.choice(np.where(labels == c)[0], round(n * np.mean(labels == c)), replace=False)
           for c in range(NUM_CLASSES)]
    return np.sort(np.concatenate(idx))


def train_for(beta, train_loader, epochs, latent_dim=128):
    """Entraîne un cVAE avec ce beta (mêmes réglages que train_cvae.py)."""
    torch.manual_seed(SEED)
    model = ConditionalVAE(latent_dim=latent_dim)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    for _ in range(epochs):
        model.train()
        for x, y in train_loader:
            x = to_model_input(x)
            recon, mu, logvar = model(x, y)
            loss, _, _ = vae_loss(recon, x, mu, logvar, beta)
            opt.zero_grad()
            loss.backward()
            opt.step()
    return model


@torch.no_grad()
def validation_terms(model, val_loader):
    """Reconstruction (somme des erreurs au carré par image) et KL moyennes sur la validation."""
    model.eval()
    rec_total, kl_total, n = 0.0, 0.0, 0
    for x, y in val_loader:
        x = to_model_input(x)
        recon, mu, logvar = model(x, y)
        _, rec, kl = vae_loss(recon, x, mu, logvar, beta=1.0)
        rec_total += rec.item() * len(y)
        kl_total += kl.item() * len(y)
        n += len(y)
    return rec_total / n, kl_total / n


@torch.no_grad()
def recognition_rate(model, classify, n_per_class):
    """Part des images générées dont la classe prédite est la classe demandée."""
    model.eval()
    torch.manual_seed(SEED)
    wanted = torch.arange(NUM_CLASSES).repeat_interleave(n_per_class)
    imgs = model.sample(wanted)                                          # [-1, 1]
    imgs = ((imgs + 1) / 2 * 255).clamp(0, 255).byte().permute(0, 2, 3, 1).numpy()
    predicted = np.array([classify(img) for img in imgs])
    return float((predicted == wanted.numpy()).mean())


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--betas", type=float, nargs="+", default=[0.5, 1.0, 2.0])
    p.add_argument("--epochs", type=int, default=4)
    p.add_argument("--train-size", type=int, default=27000)   # 30 % du train
    p.add_argument("--n-per-class", type=int, default=100)
    args = p.parse_args()

    from src.baseline.predict import load_baseline, predict_image
    baseline = load_baseline()

    def classify(img):
        return predict_image(baseline, img)["class_id"]

    x_tr, y_tr = load_split("train")
    x_va, y_va = load_split("val")
    keep = stratified_indices(y_tr, args.train_size)
    train_loader = DataLoader(to_tensor_dataset(x_tr[keep], y_tr[keep]), 128, shuffle=True, drop_last=True)
    val_loader = DataLoader(to_tensor_dataset(x_va, y_va), 256)

    rows = []
    for beta in args.betas:
        model = train_for(beta, train_loader, args.epochs)
        rec, kl = validation_terms(model, val_loader)
        rate = recognition_rate(model, classify, args.n_per_class)
        rows.append({"beta": beta, "epochs": args.epochs, "train_size": len(keep),
                     "val_reconstruction": rec, "val_kl": kl, "recognised_by_baseline": rate})
        print(rows[-1], flush=True)

    out = ROOT / "reports" / "cvae_beta_search.csv"
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"Saved to {out}")


if __name__ == "__main__":
    main()
