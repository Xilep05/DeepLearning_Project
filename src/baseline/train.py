"""Entraînement et évaluation des classifieurs de la baseline.

Toutes les expériences suivent le même protocole :
    entraînement sur le train officiel  ->  score sur la validation officielle (choix des features et hyperparamètres)
    le test n'est utilisé qu'une fois, pour le modèle final (notebooks/02_baseline.ipynb).

Les résultats de chaque expérience sont mis en cache dans models/baseline_cache/ (ignoré par Git) :
relancer le notebook est alors instantané. Passer recompute=True pour tout recalculer.
"""
import time
from pathlib import Path

import joblib
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src.data import SEED

ROOT = Path(__file__).resolve().parent.parent.parent
CACHE_DIR = ROOT / "models" / "baseline_cache"
MODEL_PATH = ROOT / "models" / "baseline.joblib"


def build_model(name, **params):
    """Pipeline standardisation + classifieur.
    La standardisation (moyenne 0, écart-type 1 par feature) est apprise sur le train uniquement ;
    indispensable pour la régression logistique et le SVM, sans effet sur les modèles à base d'arbres."""
    if name == "logreg":
        clf = LogisticRegression(max_iter=2000, random_state=SEED, **params)
    elif name == "random_forest":
        clf = RandomForestClassifier(n_jobs=-1, random_state=SEED, **params)
    elif name == "svm_rbf":
        clf = SVC(kernel="rbf", random_state=SEED, **params)
    elif name == "hist_gb":
        clf = HistGradientBoostingClassifier(random_state=SEED, **params)
    else:
        raise ValueError(f"Unknown model: {name}")
    return make_pipeline(StandardScaler(), clf)


def stratified_subset(y, n, seed=SEED):
    """Indices de n exemples tirés en respectant les proportions des classes (pour accélérer le SVM)."""
    rng = np.random.default_rng(seed)
    idx = []
    for c in np.unique(y):
        cls = np.where(y == c)[0]
        k = int(round(n * len(cls) / len(y)))
        idx.append(rng.choice(cls, k, replace=False))
    return np.sort(np.concatenate(idx))


def scores(y_true, y_pred, prefix):
    """Accuracy + precision / recall / F1 en moyenne macro (chaque classe compte autant, cf. EDA)."""
    p, r, f, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    return {f"{prefix}_accuracy": accuracy_score(y_true, y_pred),
            f"{prefix}_precision": p, f"{prefix}_recall": r, f"{prefix}_f1": f}


def fit_and_evaluate(model_name, params, X_train, y_train, X_val, y_val, train_size=None, return_model=False):
    """Entraîne un modèle sur le train (ou un sous-échantillon stratifié) et le score sur la validation."""
    if train_size is not None and train_size < len(y_train):
        keep = stratified_subset(y_train, train_size)
        X_train, y_train = X_train[keep], y_train[keep]
    model = build_model(model_name, **params)
    t0 = time.time()
    model.fit(X_train, y_train)
    fit_time = time.time() - t0
    t0 = time.time()
    y_pred = model.predict(X_val)
    pred_time = time.time() - t0
    result = {"model": model_name, "params": params, "n_train": len(y_train),
              "fit_time_s": fit_time, "predict_time_ms_per_image": 1000 * pred_time / len(y_val),
              **scores(y_val, y_pred, "val")}
    if return_model:
        result["fitted_model"] = model
        result["val_pred"] = y_pred
    return result


def cached(name, fn, recompute=False):
    """Exécute fn() une seule fois et garde son résultat dans models/baseline_cache/<name>.joblib."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    path = CACHE_DIR / f"{name}.joblib"
    if path.exists() and not recompute:
        return joblib.load(path)
    out = fn()
    joblib.dump(out, path)
    return out


def train_final_model():
    """Ré-entraîne le modèle final de la baseline, exactement comme dans notebooks/02_baseline.ipynb
    (features couleur + LBP + GLCM, SVM RBF C=100, calibration sigmoïde sur la validation),
    puis le sauvegarde dans models/baseline.joblib.

    Usage (depuis la racine du repo) :  python -m src.baseline.train
    Utile pour obtenir models/baseline.joblib sans relancer tout le notebook."""
    from sklearn.calibration import CalibratedClassifierCV
    from sklearn.frozen import FrozenEstimator

    from src.data import load_split
    from src.baseline.features import load_or_compute_features, combine
    from src.baseline.predict import save_baseline

    families = ["color", "lbp", "glcm"]
    X_train, y_train = load_split("train")
    X_val, y_val = load_split("val")
    X_test, y_test = load_split("test")
    Xtr = combine(load_or_compute_features("train", X_train), families)
    Xva = combine(load_or_compute_features("val", X_val), families)
    Xte = combine(load_or_compute_features("test", X_test), families)

    r = fit_and_evaluate("svm_rbf", {"C": 100.0, "gamma": "scale"}, Xtr, y_train, Xva, y_val, return_model=True)
    # le SVM est figé ; seule la conversion score -> probabilité est apprise, sur la validation
    model = CalibratedClassifierCV(FrozenEstimator(r["fitted_model"]), method="sigmoid").fit(Xva, y_val)

    test = scores(y_test, model.predict(Xte), "test")
    print(f"validation macro F1: {r['val_f1']:.4f} | test macro F1: {test['test_f1']:.4f}")
    save_baseline(model, families, path=MODEL_PATH,
                  extra={"val_macro_f1": r["val_f1"], "test_macro_f1": test["test_f1"]})


if __name__ == "__main__":
    train_final_model()
