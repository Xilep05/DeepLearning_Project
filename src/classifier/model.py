"""Architectures du classifieur deep learning."""
import torch.nn as nn
from torchvision import models

NUM_CLASSES = 9


def conv_block(in_ch, out_ch):
    """Deux convolutions 3x3 (+ BatchNorm + ReLU) puis un MaxPool qui divise la taille par 2."""
    return nn.Sequential(
        nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
        nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1),
        nn.BatchNorm2d(out_ch),
        nn.ReLU(inplace=True),
        nn.MaxPool2d(2),
    )


class SmallCNN(nn.Module):
    """CNN entraîné from scratch.
    64x64 -> 32x32 -> 16x16 -> 8x8, puis Global Average Pooling et une couche linéaire."""

    def __init__(self, base_channels: int = 32, dropout: float = 0.3, num_classes: int = NUM_CLASSES):
        super().__init__()
        c = base_channels
        self.features = nn.Sequential(
            conv_block(3, c),          # (3, 64, 64)  -> (c, 32, 32)
            conv_block(c, 2 * c),      # -> (2c, 16, 16)
            conv_block(2 * c, 4 * c),  # -> (4c, 8, 8)
        )
        # Global Average Pooling : moyenne de chaque carte -> (4c, 1, 1).
        # La position n'est pas informative (EDA) et ça évite une grosse couche dense.
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(4 * c, num_classes),   # logits : pas de softmax, CrossEntropyLoss s'en charge
        )

    def forward(self, x):
        return self.classifier(self.pool(self.features(x)))


def resnet18_pretrained(num_classes: int = NUM_CLASSES, freeze_backbone: bool = False,
                        pretrained: bool = True):
    """Transfer learning : ResNet18 pré-entraîné sur ImageNet, dernière couche remplacée.
    pretrained=False sert uniquement au rechargement d'un modèle déjà entraîné (predict.py)."""
    weights = models.ResNet18_Weights.DEFAULT if pretrained else None
    model = models.resnet18(weights=weights)
    if freeze_backbone:
        for p in model.parameters():
            p.requires_grad = False   # on n'entraîne que la nouvelle tête
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model


def build_model(name: str = "small_cnn", **kwargs):
    """Point d'entrée unique pour créer un modèle à partir de son nom."""
    if name == "small_cnn":
        return SmallCNN(**kwargs)
    if name == "resnet18":
        return resnet18_pretrained(**kwargs)
    raise ValueError(f"Modèle inconnu : {name}")


def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
