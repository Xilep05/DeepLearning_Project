"""Scores des deux classifieurs, affichés dans l'onglet Classification de l'application.

Les chiffres sont lus dans reports/ (écrits par les notebooks 02 et 03), jamais recopiés à la main :
si un modèle est réentraîné et son rapport mis à jour, l'application suit.
"""
import json
from pathlib import Path

import pandas as pd

REPORTS_DIR = Path(__file__).resolve().parent.parent.parent / "reports"


def get_scores_table():
    """Tableau Markdown des scores (moyenne macro), ou un message si les rapports sont absents."""
    try:
        baseline = pd.read_csv(REPORTS_DIR / "baseline_results.csv")
        dl = json.loads((REPORTS_DIR / "dl_results.json").read_text(encoding="utf-8"))
    except FileNotFoundError:
        return "Scores indisponibles : fichiers de résultats absents de reports/."

    baseline_val = baseline.iloc[0]      # ligne "validation"
    baseline_test = baseline.iloc[-1]    # ligne "test (SVM + calibration, final)" = le modèle de l'app
    rows = [
        ("Baseline (SVM)", baseline_val["f1"], baseline_test["f1"], baseline_test["precision"],
         baseline_test["recall"], baseline_test["accuracy"]),
        ("Deep learning (ResNet18)", dl["validation"]["f1_macro"], dl["test"]["f1_macro"],
         dl["test"]["precision_macro"], dl["test"]["recall_macro"], dl["test"]["accuracy"]),
    ]
    lines = ["| Modèle | F1 validation | F1 test | Précision test | Rappel test | Accuracy test |",
             "|---|---|---|---|---|---|"]
    for name, *values in rows:
        lines.append(f"| {name} | " + " | ".join(f"{v:.3f}" for v in values) + " |")
    lines.append("")
    lines.append("Précision, rappel et F1 en moyenne macro. Le test (7 180 images) vient d'un autre "
                 "hôpital que le train et la validation : c'est lui qui départage les modèles.")
    return "\n".join(lines)
