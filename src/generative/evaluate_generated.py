"""Passe les images générées dans le classifieur entraîné et mesure si la classe demandée
est bien reconnue (exigence du sujet : "generated images must be passed through the trained classifier").

Le classifieur de Yann n'est pas encore branché : cette fonction attend simplement
  - classifier : nn.Module  (N,3,H,W) -> logits (N, 9)
  - preprocess : fonction qui convertit nos images [-1, 1] vers le format attendu par son
                 classifieur (ex. [0,1] puis normalisation mean/std de src/data.py).
A adapter une fois que ses poids et sa normalisation sont connus.
"""
import numpy as np
import torch
from sklearn.metrics import confusion_matrix

from src.generative.cvae import NUM_CLASSES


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
