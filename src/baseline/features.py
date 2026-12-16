"""Extraction de caractéristiques « faites à la main » pour la baseline de machine learning classique.

Quatre familles de features, motivées par l'EDA (notebooks/01_eda.ipynb) :
- couleur  : moyennes / écarts-types RGB + histogrammes HSV      -> la coloration H&E distingue certaines classes
- LBP      : histogrammes de motifs binaires locaux (2 échelles) -> texture fine, invariante à la rotation
- GLCM     : statistiques de co-occurrence des niveaux de gris   -> texture plus globale (homogénéité, contraste...)
- HOG      : histogrammes de gradients orientés                  -> contours et structures (glandes, fibres)
Plus une famille de référence :
- pixels   : l'image réduite à 8x8 et aplatie                     -> ce qu'obtient un modèle sans feature engineering

Utilisation :
    from src.baseline.features import load_or_compute_features
    F_train = load_or_compute_features("train", X_train)   # dict {famille: tableau (N, d)}
"""
from pathlib import Path

import numpy as np
from joblib import Parallel, delayed
from skimage.color import rgb2gray, rgb2hsv
from skimage.feature import graycomatrix, graycoprops, hog, local_binary_pattern
from skimage.transform import resize

FAMILIES = ["pixels", "color", "lbp", "glcm", "hog"]

# dossier de cache : data/features/ à la racine du repo (ignoré par Git)
FEATURES_DIR = Path(__file__).resolve().parent.parent.parent / "data" / "features"

# --- paramètres (justifiés dans notebooks/02_baseline.ipynb) ---------------------------------
HSV_BINS = 16                                  # 16 classes d'histogramme par canal H, S, V
LBP_SCALES = [(8, 1), (16, 2)]                 # (nombre de voisins P, rayon R) : texture à 2 échelles
GLCM_LEVELS = 32                               # niveaux de gris après quantification (256 -> 32)
GLCM_DISTANCES = [1, 2, 4]                     # distances entre pixels comparés
GLCM_ANGLES = [0, np.pi / 4, np.pi / 2, 3 * np.pi / 4]
GLCM_PROPS = ["contrast", "dissimilarity", "homogeneity", "energy", "correlation", "ASM"]
HOG_PARAMS = dict(orientations=9, pixels_per_cell=(16, 16), cells_per_block=(2, 2))
PIXELS_SIZE = 8                                # résolution de la référence "pixels bruts" (8x8x3 = 192 valeurs)


def color_features(img):
    """Moyenne et écart-type des 3 canaux RGB + histogrammes normalisés de H, S et V (6 + 48 = 54 valeurs)."""
    rgb = img.astype(np.float32) / 255.0
    moments = np.concatenate([rgb.mean(axis=(0, 1)), rgb.std(axis=(0, 1))])
    hsv = rgb2hsv(img)
    hists = [np.histogram(hsv[..., ch], bins=HSV_BINS, range=(0, 1))[0] for ch in range(3)]
    hists = np.concatenate(hists) / (img.shape[0] * img.shape[1])   # proportions plutôt que comptages
    return np.concatenate([moments, hists])


def lbp_features(gray_u8):
    """Histogrammes LBP 'uniform' à 2 échelles (P + 2 valeurs par échelle : 10 + 18 = 28 valeurs).
    Le mode 'uniform' est invariant à la rotation : adapté à des tissus sans orientation (cf. EDA)."""
    feats = []
    for P, R in LBP_SCALES:
        codes = local_binary_pattern(gray_u8, P, R, method="uniform")
        hist, _ = np.histogram(codes, bins=P + 2, range=(0, P + 2))
        feats.append(hist / hist.sum())
    return np.concatenate(feats)


def glcm_features(gray_u8):
    """Propriétés de la matrice de co-occurrence, moyennées sur 4 directions (invariance à la rotation).
    6 propriétés x 3 distances = 18 valeurs."""
    quantized = (gray_u8 // (256 // GLCM_LEVELS)).astype(np.uint8)
    glcm = graycomatrix(quantized, distances=GLCM_DISTANCES, angles=GLCM_ANGLES,
                        levels=GLCM_LEVELS, symmetric=True, normed=True)
    # graycoprops renvoie (n_distances, n_angles) : on moyenne sur les angles
    return np.concatenate([graycoprops(glcm, p).mean(axis=1) for p in GLCM_PROPS])


def hog_features(gray_float):
    """HOG sur l'image en niveaux de gris : 3x3 blocs de 2x2 cellules de 16x16 pixels, 9 orientations (324 valeurs)."""
    return hog(gray_float, **HOG_PARAMS, feature_vector=True)


def pixel_features(img):
    """Référence sans feature engineering : image réduite à 8x8x3 et aplatie (192 valeurs)."""
    small = resize(img, (PIXELS_SIZE, PIXELS_SIZE), anti_aliasing=True)   # renvoie des valeurs dans [0, 1]
    return small.astype(np.float32).ravel()


def extract_one(img):
    """Toutes les familles de features pour une image (H, W, 3) uint8."""
    gray = rgb2gray(img)                           # float dans [0, 1]
    gray_u8 = (gray * 255).astype(np.uint8)
    return {
        "pixels": pixel_features(img),
        "color": color_features(img),
        "lbp": lbp_features(gray_u8),
        "glcm": glcm_features(gray_u8),
        "hog": hog_features(gray),
    }


def _extract_chunk(images):
    rows = [extract_one(img) for img in images]
    return {f: np.stack([r[f] for r in rows]).astype(np.float32) for f in FAMILIES}


def extract_features(X, n_jobs=-1, chunk_size=1000):
    """Extrait toutes les familles pour un tableau d'images (N, H, W, 3), en parallèle sur tous les cœurs CPU."""
    chunks = [X[i:i + chunk_size] for i in range(0, len(X), chunk_size)]
    results = Parallel(n_jobs=n_jobs)(delayed(_extract_chunk)(c) for c in chunks)
    return {f: np.concatenate([r[f] for r in results]) for f in FAMILIES}


def load_or_compute_features(split, X, n_jobs=-1):
    """Charge les features d'un split depuis data/features/ si elles existent, sinon les calcule et les sauvegarde.
    Le calcul complet (107 000 images) prend quelques minutes ; ensuite le chargement est instantané."""
    FEATURES_DIR.mkdir(parents=True, exist_ok=True)
    paths = {f: FEATURES_DIR / f"{split}_{f}.npy" for f in FAMILIES}
    if all(p.exists() for p in paths.values()):
        feats = {f: np.load(p) for f, p in paths.items()}
        if all(len(v) == len(X) for v in feats.values()):
            return feats
    feats = extract_features(X, n_jobs=n_jobs)
    for f, p in paths.items():
        np.save(p, feats[f])
    return feats


def combine(features, families):
    """Concatène plusieurs familles en une seule matrice (N, d1 + d2 + ...)."""
    return np.hstack([features[f] for f in families])
