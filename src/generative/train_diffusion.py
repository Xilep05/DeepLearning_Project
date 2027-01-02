"""Entraînement du modèle de diffusion sur PathMNIST (train split uniquement).

Usage (depuis la racine du repo) :
    python -m src.generative.train_diffusion --epochs 60 --max-hours 3 --out <dossier Drive>
    python -m src.generative.train_diffusion --epochs 1 --subset 512 --base 32   # test rapide CPU

Relancer la même commande reprend l'entraînement là où il s'était arrêté.
Fichiers écrits dans --out :
    model.pt         poids à utiliser pour générer (moyenne EMA)
    last.pt          état complet, pour reprendre l'entraînement
    history.csv      pertes par epoch
    samples_XXX.png  images générées au fil de l'entraînement
"""
import argparse
import copy
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.data import SEED, load_split
from src.generative.diffusion import ConditionalDiffusion
from src.generative.evaluate_generated import save_sample_grid
from src.generative.train_cvae import to_model_input, to_tensor_dataset


@torch.no_grad()
def update_ema(ema, model, step, decay=0.999):
    """EMA : moyenne glissante des poids. Elle lisse les oscillations de l'entraînement et
    donne de bien meilleures images que les poids bruts."""
    d = min(decay, (1 + step) / (10 + step))   # moyenne plus courte au début
    for e, p in zip(ema.parameters(), model.parameters()):
        e.lerp_(p, 1 - d)


@torch.no_grad()
def validation_loss(model, x, y, device, batch_size):
    """Perte sur la validation, avec toujours les mêmes t et le même bruit (epochs comparables)."""
    g = torch.Generator(device).manual_seed(SEED)
    total = 0.0
    for xb, yb in zip(x.split(batch_size), y.split(batch_size)):
        total += model.loss(to_model_input(xb.to(device)), yb.to(device), 0.0, g).item() * len(xb)
    return total / len(x)


def save(state, path):
    """Ecrit dans un fichier temporaire puis renomme : une déconnexion ne corrompt pas le checkpoint."""
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    os.replace(tmp, path)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--max-hours", type=float, default=0, help="arrêt propre après cette durée (0 = pas de limite)")
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--base", type=int, default=64, help="nombre de canaux du premier niveau du U-Net")
    p.add_argument("--subset", type=int, default=0, help="0 = tout le train ; sinon N images (debug)")
    p.add_argument("--sample-every", type=int, default=5)
    p.add_argument("--out", type=str, default="models/diffusion")
    args = p.parse_args()

    torch.manual_seed(SEED)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    amp = device == "cuda"   # précision mixte (float16) : plus rapide sur GPU
    print("Device :", device, flush=True)

    x_tr, y_tr = to_tensor_dataset(*load_split("train")).tensors
    x_va, y_va = to_tensor_dataset(*load_split("val")).tensors
    if args.subset:
        rng = np.random.default_rng(SEED)
        keep = torch.from_numpy(rng.choice(len(x_tr), args.subset, replace=False))
        x_tr, y_tr = x_tr[keep], y_tr[keep]
        x_va, y_va = x_va[: args.subset // 4], y_va[: args.subset // 4]

    model = ConditionalDiffusion(base=args.base).to(device)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    scaler = torch.amp.GradScaler(device, enabled=amp)
    print(f"{sum(q.numel() for q in model.parameters()) / 1e6:.1f} M paramètres")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    first_epoch, step, history = 1, 0, []
    if (out / "last.pt").exists():
        ckpt = torch.load(out / "last.pt", map_location=device)
        if ckpt["base"] != args.base:
            raise SystemExit(f"{out}/last.pt a été entraîné avec --base {ckpt['base']} : changer --out ou --base.")
        model.load_state_dict(ckpt["model"])
        ema.load_state_dict(ckpt["ema"])
        opt.load_state_dict(ckpt["opt"])
        scaler.load_state_dict(ckpt["scaler"])
        first_epoch, step, history = ckpt["epoch"] + 1, ckpt["step"], ckpt["history"]
        print(f"Reprise après l'epoch {ckpt['epoch']}")

    start = time.time()
    for epoch in range(first_epoch, args.epochs + 1):
        t0 = time.time()
        torch.manual_seed(SEED + epoch)
        model.train()
        total, n = 0.0, 0
        for idx in torch.randperm(len(x_tr)).split(args.batch_size):
            x, y = to_model_input(x_tr[idx].to(device)), y_tr[idx].to(device)
            # Un tissu n'a ni haut ni bas : les miroirs donnent des images tout aussi valides
            if torch.rand(1) < 0.5:
                x = x.flip(3)
            if torch.rand(1) < 0.5:
                x = x.flip(2)
            with torch.autocast(device, dtype=torch.float16, enabled=amp):
                loss = model.loss(x, y)
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            step += 1
            update_ema(ema, model, step)
            total += loss.item() * len(idx)
            n += len(idx)

        val = validation_loss(ema, x_va, y_va, device, args.batch_size)
        minutes = (time.time() - t0) / 60
        history.append({"epoch": epoch, "train_loss": total / n, "val_loss": val, "minutes": minutes})
        pd.DataFrame(history).to_csv(out / "history.csv", index=False)
        print(f"epoch {epoch:3d}/{args.epochs} | train {total/n:.4f} | val {val:.4f} | {minutes:.1f} min", flush=True)

        save({"kind": "diffusion", "base": args.base, "model": ema.state_dict(), "epoch": epoch, "val_loss": val},
             out / "model.pt")
        save({"base": args.base, "model": model.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(),
              "scaler": scaler.state_dict(), "epoch": epoch, "step": step, "history": history}, out / "last.pt")

        # on s'arrête si l'epoch suivante risque de dépasser la durée demandée
        stop = args.max_hours and (time.time() - start) / 60 + minutes > args.max_hours * 60
        if epoch % args.sample_every == 0 or epoch == args.epochs or stop:
            torch.manual_seed(SEED)   # même bruit de départ : les grilles sont comparables entre elles
            save_sample_grid(ema, out / f"samples_{epoch:03d}.png", device=device)
        if stop:
            print("Durée maximale atteinte : relancer la même commande pour continuer.")
            break


if __name__ == "__main__":
    main()
