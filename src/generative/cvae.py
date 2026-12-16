"""Conditional VAE (cVAE) pour PathMNIST 64x64.

Le label de classe (0..8) est donné à l'encodeur ET au décodeur :
- encodeur : q(z | x, y)  -> (mu, logvar)
- décodeur : p(x | z, y)  -> image reconstruite

Pour générer une image de la classe c : on tire z ~ N(0, I) et on décode (z, c).
Les images sont dans [-1, 1] (sortie du décodeur en tanh).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

NUM_CLASSES = 9
IMG_SIZE = 64


class ConditionalVAE(nn.Module):
    def __init__(self, latent_dim: int = 128, num_classes: int = NUM_CLASSES, base: int = 32):
        super().__init__()
        self.latent_dim = latent_dim
        self.num_classes = num_classes

        # Le label devient un "canal" supplémentaire (carte constante) pour l'encodeur
        self.label_to_map = nn.Embedding(num_classes, IMG_SIZE * IMG_SIZE)

        # Encodeur : (3+1, 64, 64) -> 4 convolutions stride 2 -> (8*base, 4, 4)
        self.encoder = nn.Sequential(
            nn.Conv2d(4, base, 4, 2, 1), nn.BatchNorm2d(base), nn.LeakyReLU(0.2),                # 32x32
            nn.Conv2d(base, base * 2, 4, 2, 1), nn.BatchNorm2d(base * 2), nn.LeakyReLU(0.2),     # 16x16
            nn.Conv2d(base * 2, base * 4, 4, 2, 1), nn.BatchNorm2d(base * 4), nn.LeakyReLU(0.2), # 8x8
            nn.Conv2d(base * 4, base * 8, 4, 2, 1), nn.BatchNorm2d(base * 8), nn.LeakyReLU(0.2), # 4x4
        )
        self.enc_out = base * 8 * 4 * 4
        self.fc_mu = nn.Linear(self.enc_out, latent_dim)
        self.fc_logvar = nn.Linear(self.enc_out, latent_dim)

        # Décodeur : (z, onehot(y)) -> (8*base, 4, 4) -> 4 déconvolutions -> (3, 64, 64)
        self.base = base
        self.fc_dec = nn.Linear(latent_dim + num_classes, self.enc_out)
        self.decoder = nn.Sequential(
            nn.ConvTranspose2d(base * 8, base * 4, 4, 2, 1), nn.BatchNorm2d(base * 4), nn.ReLU(),  # 8x8
            nn.ConvTranspose2d(base * 4, base * 2, 4, 2, 1), nn.BatchNorm2d(base * 2), nn.ReLU(),  # 16x16
            nn.ConvTranspose2d(base * 2, base, 4, 2, 1), nn.BatchNorm2d(base), nn.ReLU(),          # 32x32
            nn.ConvTranspose2d(base, 3, 4, 2, 1), nn.Tanh(),                                       # 64x64
        )

    def encode(self, x, y):
        label_map = self.label_to_map(y).view(-1, 1, IMG_SIZE, IMG_SIZE)
        h = self.encoder(torch.cat([x, label_map], dim=1)).flatten(1)
        return self.fc_mu(h), self.fc_logvar(h)

    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        return mu + std * torch.randn_like(std)

    def decode(self, z, y):
        y_onehot = F.one_hot(y, self.num_classes).float()
        h = self.fc_dec(torch.cat([z, y_onehot], dim=1))
        return self.decoder(h.view(-1, self.base * 8, 4, 4))

    def forward(self, x, y):
        mu, logvar = self.encode(x, y)
        z = self.reparameterize(mu, logvar)
        return self.decode(z, y), mu, logvar

    @torch.no_grad()
    def sample(self, y, device=None):
        """Génère une image par label dans `y` (tensor de classes). Sortie dans [-1, 1]."""
        device = device or next(self.parameters()).device
        y = y.to(device)
        z = torch.randn(len(y), self.latent_dim, device=device)
        return self.decode(z, y)


def vae_loss(recon, x, mu, logvar, beta: float = 1.0):
    """Perte = reconstruction (MSE) + beta * KL(q(z|x,y) || N(0, I)).

    Les deux termes sont sommés sur les pixels / dimensions latentes puis
    moyennés sur le batch, pour que `beta` ait un sens stable.
    """
    recon_loss = F.mse_loss(recon, x, reduction="sum") / x.size(0)
    kl = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp()) / x.size(0)
    return recon_loss + beta * kl, recon_loss, kl
