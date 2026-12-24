"""Entraînement du cVAE sur PathMNIST (train split uniquement).

Usage (depuis la racine du repo) :
    python -m src.generative.train_cvae --epochs 30
    python -m src.generative.train_cvae --epochs 1 --subset 2000   # test rapide sur CPU

Les checkpoints sont écrits régulièrement dans --out (mettre un dossier Google Drive
sur Colab pour ne pas perdre l'entraînement si la session se déconnecte).
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, TensorDataset

from src.data import SEED, load_split
from src.generative.cvae import ConditionalVAE, vae_loss


def to_tensor_dataset(images: np.ndarray, labels: np.ndarray) -> TensorDataset:
    """uint8 (N,H,W,3) -> uint8 (N,3,H,W). Les images restent en uint8 (4x moins de mémoire
    que du float32 : ~1 Go au lieu de ~4,5 Go pour le train) ; to_model_input les convertit par batch."""
    x = torch.from_numpy(images).permute(0, 3, 1, 2)
    y = torch.from_numpy(labels).long()
    return TensorDataset(x, y)


def to_model_input(x: torch.Tensor) -> torch.Tensor:
    """Batch uint8 [0, 255] -> float32 dans [-1, 1] (sortie tanh du décodeur)."""
    return x.float() / 127.5 - 1.0


def evaluate(model, loader, device, beta):
    model.eval()
    total, n = 0.0, 0
    with torch.no_grad():
        for x, y in loader:
            x, y = to_model_input(x.to(device)), y.to(device)
            recon, mu, logvar = model(x, y)
            loss, _, _ = vae_loss(recon, x, mu, logvar, beta)
            total += loss.item() * x.size(0)
            n += x.size(0)
    return total / n


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--latent-dim", type=int, default=128)
    p.add_argument("--beta", type=float, default=1.0)
    p.add_argument("--subset", type=int, default=0, help="0 = tout le train ; sinon N images (debug)")
    p.add_argument("--out", type=str, default="models/cvae")
    p.add_argument("--save-every", type=int, default=5)
    args = p.parse_args()

    torch.manual_seed(SEED)
    np.random.seed(SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Device :", device)

    # Train pour apprendre, val pour suivre le sur-apprentissage. Le test n'est PAS utilisé ici.
    x_tr, y_tr = load_split("train")
    x_va, y_va = load_split("val")
    if args.subset:
        x_tr, y_tr = x_tr[: args.subset], y_tr[: args.subset]
        x_va, y_va = x_va[: args.subset // 5], y_va[: args.subset // 5]
    train_loader = DataLoader(to_tensor_dataset(x_tr, y_tr), args.batch_size, shuffle=True, drop_last=True)
    val_loader = DataLoader(to_tensor_dataset(x_va, y_va), args.batch_size)

    model = ConditionalVAE(latent_dim=args.latent_dim).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    best_val = float("inf")
    history = []   # une ligne par epoch, sauvegardée dans out/history.csv

    for epoch in range(1, args.epochs + 1):
        model.train()
        run_loss, run_rec, run_kl, n = 0.0, 0.0, 0.0, 0
        for x, y in train_loader:
            x, y = to_model_input(x.to(device)), y.to(device)
            recon, mu, logvar = model(x, y)
            loss, rec, kl = vae_loss(recon, x, mu, logvar, args.beta)
            opt.zero_grad()
            loss.backward()
            opt.step()
            b = x.size(0)
            run_loss += loss.item() * b
            run_rec += rec.item() * b
            run_kl += kl.item() * b
            n += b

        val_loss = evaluate(model, val_loader, device, args.beta)
        print(f"epoch {epoch:3d} | train {run_loss/n:8.2f} (rec {run_rec/n:8.2f}, kl {run_kl/n:6.2f}) | val {val_loss:8.2f}")
        history.append({"epoch": epoch, "train_loss": run_loss / n, "train_rec": run_rec / n,
                        "train_kl": run_kl / n, "val_loss": val_loss})
        pd.DataFrame(history).to_csv(out / "history.csv", index=False)

        state = {"model": model.state_dict(), "latent_dim": args.latent_dim, "epoch": epoch, "val_loss": val_loss}
        if val_loss < best_val:
            best_val = val_loss
            torch.save(state, out / "best.pt")
        if epoch % args.save_every == 0 or epoch == args.epochs:
            torch.save(state, out / "last.pt")


if __name__ == "__main__":
    main()
