"""Petit CNN « juge » pour évaluer les images générées, tant que les poids du ResNet18 final
(models/dl_classifier.pt) ne sont pas partagés.

Même architecture et même code d'entraînement que le classifieur DL (src/classifier : SmallCNN,
base 32, dropout 0.3, augmentation), 3 epochs sur tout le train. Résultat obtenu :
macro-F1 0.963 en validation, 0.900 sur le test.

Usage (depuis la racine du repo) :
    python -m src.generative.train_judge
    python -m src.generative.evaluate_generated --with cnn --classifier-path models/judge_small_cnn.pt
"""
import json
from src.classifier.train import run_experiment, evaluate, get_device
from src.classifier.dataset import get_dataloaders
from src.classifier.predict import save_classifier

kwargs = {"base_channels": 32, "dropout": 0.3}
model, history, summary = run_experiment("judge", "small_cnn", kwargs, lr=1e-3, batch_size=64,
                                         augment=True, epochs=3, patience=3)
_, _, test_loader = get_dataloaders(64, False)
test_metrics, *_ = evaluate(model, test_loader, get_device())
save_classifier(model, "small_cnn", kwargs, path="models/judge_small_cnn.pt",
                extra={"val": summary["val_f1_macro"], "test": test_metrics})
print(json.dumps({"val_f1": summary["val_f1_macro"], "test": test_metrics}, default=float))
