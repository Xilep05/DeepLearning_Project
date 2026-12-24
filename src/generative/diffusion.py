"""Modèle de diffusion conditionnel (DDPM) pour PathMNIST 64x64.

Idée :
  - aller (fixé, rien à apprendre) : on ajoute du bruit à une image x0 en T étapes
        x_t = sqrt(ab_t) * x0 + sqrt(1 - ab_t) * eps,   eps ~ N(0, I)
    où ab_t (alpha_bar) descend de ~1 (image nette) à ~0 (bruit pur) ;
  - retour (appris) : un U-Net reçoit (x_t, t, classe) et prédit le bruit eps.
    La perte est une simple MSE entre le vrai bruit et le bruit prédit.
Pour générer, on part de bruit pur et on enlève le bruit prédit petit à petit.

Classe : pendant l'entraînement, le label est remplacé 1 fois sur 10 par un label "vide".
Le même réseau sait donc prédire avec ET sans la classe, ce qui permet à la génération de
renforcer l'effet de la classe (classifier-free guidance, cf. sample()).

Références : DDPM (Ho et al. 2020), DDIM (Song et al. 2021), CFG (Ho & Salimans 2022).
Les images sont dans [-1, 1], comme pour le cVAE.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.generative.cvae import IMG_SIZE, NUM_CLASSES


def timestep_embedding(t, dim):
    """Encode l'entier t en un vecteur de sinus / cosinus (comme les positions d'un Transformer)."""
    half = dim // 2
    freqs = torch.exp(-math.log(10000) * torch.arange(half, device=t.device) / half)
    args = t.float()[:, None] * freqs[None]
    return torch.cat([args.cos(), args.sin()], dim=1)


class ResBlock(nn.Module):
    """Deux convolutions + connexion résiduelle. L'embedding (temps + classe) module les
    cartes de features par une échelle et un décalage."""

    def __init__(self, in_ch, out_ch, emb_dim):
        super().__init__()
        self.norm1 = nn.GroupNorm(8, in_ch)
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1)
        self.emb = nn.Linear(emb_dim, 2 * out_ch)
        self.norm2 = nn.GroupNorm(8, out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1)
        self.skip = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x, emb):
        h = self.conv1(F.silu(self.norm1(x)))
        scale, shift = self.emb(F.silu(emb))[:, :, None, None].chunk(2, dim=1)
        h = self.norm2(h) * (1 + scale) + shift
        return self.skip(x) + self.conv2(F.silu(h))


class Attention(nn.Module):
    """Self-attention entre les positions : relie des zones éloignées de l'image."""

    def __init__(self, ch, heads=4):
        super().__init__()
        self.heads = heads
        self.norm = nn.GroupNorm(8, ch)
        self.qkv = nn.Conv2d(ch, 3 * ch, 1)
        self.out = nn.Conv2d(ch, ch, 1)

    def forward(self, x):
        b, c, h, w = x.shape
        # (b, 3c, h, w) -> 3 tenseurs (b, heads, h*w, c/heads)
        q, k, v = self.qkv(self.norm(x)).view(b, 3, self.heads, c // self.heads, h * w).transpose(3, 4).unbind(1)
        y = F.scaled_dot_product_attention(q, k, v)
        return x + self.out(y.transpose(2, 3).reshape(b, c, h, w))


class UNet(nn.Module):
    """Prédit le bruit. Descente 64 -> 32 -> 16 -> 8, puis remontée avec des connexions
    directes (skip) qui redonnent les détails fins. Attention seulement en 16x16 et 8x8."""

    def __init__(self, base=64, mults=(1, 2, 3, 4)):
        super().__init__()
        self.base = base
        emb_dim = 4 * base
        chs = [base * m for m in mults]
        self.time_mlp = nn.Sequential(nn.Linear(base, emb_dim), nn.SiLU(), nn.Linear(emb_dim, emb_dim))
        self.class_emb = nn.Embedding(NUM_CLASSES + 1, emb_dim)   # +1 : label "vide"
        self.conv_in = nn.Conv2d(3, base, 3, padding=1)

        def attn(level):
            return Attention(chs[level]) if level >= 2 else nn.Identity()

        # Descente : un ResBlock par niveau, puis convolution stride 2
        self.down, self.downsample = nn.ModuleList(), nn.ModuleList()
        prev = base
        for i, ch in enumerate(chs):
            self.down.append(nn.ModuleList([ResBlock(prev, ch, emb_dim), attn(i)]))
            last = i == len(chs) - 1
            self.downsample.append(nn.Identity() if last else nn.Conv2d(ch, ch, 3, stride=2, padding=1))
            prev = ch

        self.mid1, self.mid_attn, self.mid2 = ResBlock(prev, prev, emb_dim), Attention(prev), ResBlock(prev, prev, emb_dim)

        # Remontée : on concatène la sortie du même niveau de la descente
        self.up, self.upsample = nn.ModuleList(), nn.ModuleList()
        for i in reversed(range(len(chs))):
            self.up.append(nn.ModuleList([ResBlock(prev + chs[i], chs[i], emb_dim), attn(i)]))
            self.upsample.append(nn.Identity() if i == 0 else nn.Sequential(
                nn.Upsample(scale_factor=2, mode="nearest"), nn.Conv2d(chs[i], chs[i], 3, padding=1)))
            prev = chs[i]

        self.out = nn.Sequential(nn.GroupNorm(8, prev), nn.SiLU(), nn.Conv2d(prev, 3, 3, padding=1))
        nn.init.zeros_(self.out[-1].weight)   # départ stable : le réseau prédit 0 au début
        nn.init.zeros_(self.out[-1].bias)

    def forward(self, x, t, y):
        emb = self.time_mlp(timestep_embedding(t, self.base)) + self.class_emb(y)
        h, skips = self.conv_in(x), []
        for (block, attn), down in zip(self.down, self.downsample):
            h = attn(block(h, emb))
            skips.append(h)
            h = down(h)
        h = self.mid2(self.mid_attn(self.mid1(h, emb)), emb)
        for (block, attn), up in zip(self.up, self.upsample):
            h = up(attn(block(torch.cat([h, skips.pop()], dim=1), emb)))
        return self.out(h)


class ConditionalDiffusion(nn.Module):
    NULL_CLASS = NUM_CLASSES   # indice 9 = "pas de classe"

    def __init__(self, base=64, timesteps=1000):
        super().__init__()
        self.base, self.timesteps = base, timesteps
        self.unet = UNet(base)
        betas = torch.linspace(1e-4, 0.02, timesteps)   # bruit ajouté à chaque étape (DDPM)
        self.register_buffer("alpha_bar", torch.cumprod(1 - betas, dim=0))

    def loss(self, x0, y, drop_class=0.1, generator=None):
        """MSE entre le bruit ajouté et le bruit prédit, à un instant t tiré au hasard par image."""
        b, dev = x0.size(0), x0.device
        t = torch.randint(0, self.timesteps, (b,), device=dev, generator=generator)
        eps = torch.randn(x0.shape, device=dev, generator=generator)
        if drop_class > 0:
            drop = torch.rand(b, device=dev, generator=generator) < drop_class
            y = torch.where(drop, self.NULL_CLASS, y)
        ab = self.alpha_bar[t].view(-1, 1, 1, 1)
        x_t = ab.sqrt() * x0 + (1 - ab).sqrt() * eps
        return F.mse_loss(self.unet(x_t, t, y).float(), eps)

    def predict_noise(self, x, t, y, guidance):
        """Classifier-free guidance : eps = eps_sans + guidance * (eps_avec - eps_sans).
        guidance = 1 : modèle conditionnel simple ; > 1 : classe plus marquée, mais moins de diversité."""
        if guidance == 1:
            return self.unet(x, t, y)
        null = torch.full_like(y, self.NULL_CLASS)
        with_y, without_y = self.unet(torch.cat([x, x]), torch.cat([t, t]), torch.cat([y, null])).chunk(2)
        return without_y + guidance * (with_y - without_y)

    @torch.no_grad()
    def sample(self, y, device=None, steps=50, guidance=2.0, chunk=64):
        """Génère une image par label dans `y`. Sortie dans [-1, 1] (même interface que le cVAE).

        DDIM : au lieu des 1000 étapes, on en parcourt `steps`. A chaque étape, on estime
        l'image nette x0, puis on la re-bruite au niveau (plus faible) de l'étape suivante."""
        device = device or self.alpha_bar.device
        times = torch.linspace(self.timesteps - 1, 0, steps, device=device).round().long()
        out = []
        for labels in y.to(device).split(chunk):   # par paquets, pour limiter la mémoire
            x = torch.randn(len(labels), 3, IMG_SIZE, IMG_SIZE, device=device)
            for i, t in enumerate(times):
                ab = self.alpha_bar[t]
                ab_next = self.alpha_bar[times[i + 1]] if i + 1 < steps else torch.ones_like(ab)
                eps = self.predict_noise(x, t.expand(len(labels)), labels, guidance)
                x0 = ((x - (1 - ab).sqrt() * eps) / ab.sqrt()).clamp(-1, 1)
                eps = (x - ab.sqrt() * x0) / (1 - ab).sqrt()   # cohérent avec le x0 borné
                x = ab_next.sqrt() * x0 + (1 - ab_next).sqrt() * eps
            out.append(x)
        return torch.cat(out)
