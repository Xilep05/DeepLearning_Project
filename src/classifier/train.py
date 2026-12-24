"""Entraînement et évaluation du classifieur deep learning."""
import copy
import random
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

from src.data import SEED
from src.classifier.dataset import get_dataloaders
from src.classifier.model import build_model, count_parameters


def set_seed(seed: int = SEED):
    """Fixe toutes les sources d'aléatoire pour pouvoir reproduire une expérience."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def get_device():
    """GPU NVIDIA si disponible, sinon GPU Apple (mps), sinon CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def compute_metrics(y_true, y_pred):
    """Accuracy + précision / rappel / F1 en moyenne macro (chaque classe a le même poids)."""
    precision, recall, f1, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0)
    return {"accuracy": accuracy_score(y_true, y_pred),
            "precision_macro": precision, "recall_macro": recall, "f1_macro": f1}


def train_one_epoch(model, loader, criterion, optimizer, device):
    """Un passage complet sur le train. Renvoie la loss moyenne."""
    model.train()                          # active Dropout et BatchNorm en mode entraînement
    total_loss, n = 0.0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        optimizer.zero_grad()              # remet les gradients à zéro (sinon ils s'additionnent)
        logits = model(x)                  # forward
        loss = criterion(logits, y)
        loss.backward()                    # backward : calcul des gradients
        optimizer.step()                   # mise à jour des poids
        total_loss += loss.item() * len(y)
        n += len(y)
    return total_loss / n


@torch.no_grad()                           # pas de calcul de gradient en évaluation (plus rapide)
def evaluate(model, loader, device, criterion=None):
    """Évalue le modèle sur un loader.
    Renvoie (metrics, y_true, y_pred, probs) ; probs = probabilités softmax (N, 9)."""
    model.eval()                           # désactive Dropout, BatchNorm utilise ses stats apprises
    criterion = criterion or nn.CrossEntropyLoss()
    all_y, all_probs, total_loss, n = [], [], 0.0, 0
    for x, y in loader:
        x, y = x.to(device), y.to(device)
        logits = model(x)
        total_loss += criterion(logits, y).item() * len(y)
        n += len(y)
        all_probs.append(torch.softmax(logits, dim=1).cpu())
        all_y.append(y.cpu())
    probs = torch.cat(all_probs).numpy()
    y_true = torch.cat(all_y).numpy()
    y_pred = probs.argmax(axis=1)
    metrics = compute_metrics(y_true, y_pred)
    metrics["loss"] = total_loss / n
    return metrics, y_true, y_pred, probs


def fit(model, train_loader, val_loader, lr=1e-3, weight_decay=0.0, epochs=20, patience=4,
        device=None, verbose=True):
    """Boucle d'entraînement avec early stopping sur le F1 macro de validation.
    À la fin, le modèle est remis dans l'état de sa meilleure epoch."""
    device = device or get_device()
    model.to(device)
    criterion = nn.CrossEntropyLoss()
    trainable = [p for p in model.parameters() if p.requires_grad]   # utile si une partie est gelée
    optimizer = torch.optim.Adam(trainable, lr=lr, weight_decay=weight_decay)
    # divise le learning rate par 2 quand le F1 de validation stagne
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=1)

    best_f1, best_state, best_epoch, wait = -1.0, None, 0, 0
    history = []
    for epoch in range(1, epochs + 1):
        start = time.time()
        train_loss = train_one_epoch(model, train_loader, criterion, optimizer, device)
        val_metrics, _, _, _ = evaluate(model, val_loader, device, criterion)
        scheduler.step(val_metrics["f1_macro"])

        history.append({"epoch": epoch, "train_loss": train_loss, "val_loss": val_metrics["loss"],
                        "val_accuracy": val_metrics["accuracy"], "val_f1_macro": val_metrics["f1_macro"],
                        "lr": optimizer.param_groups[0]["lr"], "seconds": time.time() - start})
        if verbose:
            print(f"epoch {epoch:2d} | train loss {train_loss:.4f} | val loss {val_metrics['loss']:.4f} "
                  f"| val acc {val_metrics['accuracy']:.4f} | val F1 {val_metrics['f1_macro']:.4f} "
                  f"| {time.time() - start:.0f}s")

        if val_metrics["f1_macro"] > best_f1:          # nouvelle meilleure epoch : on sauvegarde les poids
            best_f1, best_epoch, wait = val_metrics["f1_macro"], epoch, 0
            best_state = copy.deepcopy(model.state_dict())
        else:
            wait += 1
            if wait >= patience:                        # pas d'amélioration depuis `patience` epochs
                if verbose:
                    print(f"Early stopping — best epoch: {best_epoch}")
                break

    model.load_state_dict(best_state)
    return model, pd.DataFrame(history)


def run_experiment(name, model_name="small_cnn", model_kwargs=None, lr=1e-3, weight_decay=0.0,
                   batch_size=128, augment=True, train_fraction=1.0, epochs=20, patience=4,
                   device=None, verbose=True):
    """Une expérience complète : données -> modèle -> entraînement -> score de validation.
    Renvoie (model, history, summary) ; summary est une ligne du tableau de résultats."""
    model_kwargs = model_kwargs or {}
    device = device or get_device()
    if verbose:
        print(f"\n=== {name} ===")
    set_seed()   # même initialisation et même ordre des données pour chaque expérience -> comparaison équitable
    train_loader, val_loader, _ = get_dataloaders(batch_size, augment, train_fraction)
    model = build_model(model_name, **model_kwargs)

    start = time.time()
    model, history = fit(model, train_loader, val_loader, lr, weight_decay, epochs, patience, device, verbose)
    val_metrics, _, _, _ = evaluate(model, val_loader, device)

    summary = {"name": name, "model": model_name, **model_kwargs, "lr": lr, "weight_decay": weight_decay,
               "batch_size": batch_size, "augment": augment, "train_fraction": train_fraction,
               "trainable_params": count_parameters(model), "epochs_run": len(history),
               "best_epoch": int(history["val_f1_macro"].idxmax()) + 1,
               "minutes": (time.time() - start) / 60,
               **{f"val_{k}": v for k, v in val_metrics.items()}}
    return model, history, summary
