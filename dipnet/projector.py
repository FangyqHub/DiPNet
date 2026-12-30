"""Image conditioning and the shared background projector."""

import math
import random

import torch
import torch.nn.functional as F
from torch import nn

RETENTIONS = (0.3, 0.5, 0.7)


def high_pass(image):
    return image - F.avg_pool2d(image, 5, stride=1, padding=2)


def candidate_mask(image, threshold=1.5, kernel=9):
    """Estimate candidate regions from the image alone, independently per sample."""
    high = high_pass(image).abs()
    mean = high.mean((2, 3), keepdim=True)
    std = high.std((2, 3), keepdim=True, unbiased=False)
    # Zero padding can create a large boundary response even on a flat image.
    contrast = image.std((2, 3), keepdim=True, unbiased=False)
    valid = (contrast > 1e-6) & (std > 1e-6) & (high.amax((2, 3), keepdim=True) > 1e-4)
    response = (high - mean - threshold * std) / std.clamp_min(1e-6)
    mask = torch.where(valid, torch.sigmoid(10 * response), 0.0)
    return F.max_pool2d(mask, kernel, stride=1, padding=kernel // 2)


def training_candidates(image):
    """Stage 1 uses the standard mask half the time and perturbs the rest."""
    masks = []
    for sample in image.split(1):
        if random.random() < 0.5:
            masks.append(candidate_mask(sample))
            continue
        threshold = random.choice((1.0, 1.5, 2.0))
        mask = candidate_mask(sample, threshold, random.choice((5, 9, 13)))
        if random.random() < 0.25:
            dx, dy = random.randint(-2, 2), random.randint(-2, 2)
            # Negative padding crops the opposite edge without wrapping.
            mask = F.pad(mask, (dx, -dx, dy, -dy))
        masks.append(mask)
    return torch.cat(masks)


def condition(image, candidate, t, *, training):
    """Attenuate only candidate regions. Noise is disabled at inference."""
    attenuated = t.view(-1, 1, 1, 1) * image
    if training:
        jitter = torch.rand(len(image), 1, 1, 1, device=image.device) < 0.25
        attenuated = attenuated + torch.randn_like(image) * 0.02 * jitter
    return candidate * attenuated.clamp(0, 1) + (1 - candidate) * image


class TimeEmbedding(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.dim = dim
        self.mlp = nn.Sequential(nn.Linear(dim, dim * 4), nn.SiLU(), nn.Linear(dim * 4, dim))

    def forward(self, t):
        half = self.dim // 2
        freqs = torch.exp(
            -math.log(10000)
            * torch.arange(half, device=t.device, dtype=torch.float32)
            / max(half - 1, 1)
        )
        args = t[:, None].float() * freqs[None]
        emb = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        if self.dim % 2 == 1:
            emb = F.pad(emb, (0, 1))
        return self.mlp(emb)


class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch, time_dim):
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, 1, 1, bias=False)
        self.norm1 = nn.GroupNorm(8, out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, 1, 1, bias=False)
        self.norm2 = nn.GroupNorm(8, out_ch)
        self.time_proj = nn.Linear(time_dim, out_ch)
        self.skip = nn.Conv2d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x, time_emb):
        h = self.conv1(x)
        h = self.norm1(h)
        h = h + self.time_proj(time_emb).view(time_emb.size(0), -1, 1, 1)
        h = F.silu(h)
        h = F.silu(self.norm2(self.conv2(h)))
        return h + self.skip(x)


class BackgroundProjector(nn.Module):
    """Estimate a background in [0, 1] from the conditioned image and retention t."""

    def __init__(self, base_channels=16, time_dim=128):
        super().__init__()
        self.time_embed = TimeEmbedding(time_dim)

        self.enc1 = ConvBlock(1, base_channels, time_dim)
        self.down1 = nn.Conv2d(base_channels, base_channels * 2, 4, 2, 1)
        self.enc2 = ConvBlock(base_channels * 2, base_channels * 2, time_dim)
        self.down2 = nn.Conv2d(base_channels * 2, base_channels * 4, 4, 2, 1)
        self.enc3 = ConvBlock(base_channels * 4, base_channels * 4, time_dim)

        self.mid = ConvBlock(base_channels * 4, base_channels * 4, time_dim)

        self.up2 = nn.ConvTranspose2d(base_channels * 4, base_channels * 2, 4, 2, 1)
        self.dec2 = ConvBlock(base_channels * 4, base_channels * 2, time_dim)
        self.up1 = nn.ConvTranspose2d(base_channels * 2, base_channels, 4, 2, 1)
        self.dec1 = ConvBlock(base_channels * 2, base_channels, time_dim)

        self.out = nn.Sequential(
            nn.Conv2d(base_channels, base_channels, 3, 1, 1),
            nn.SiLU(),
            nn.Conv2d(base_channels, 1, 1),
        )

    def forward(self, z, t):
        if t.dim() == 0:
            t = t.expand(z.size(0))
        if t.dim() > 1:
            t = t.view(z.size(0))

        time_emb = self.time_embed(t)
        e1 = self.enc1(z, time_emb)
        e2 = self.enc2(self.down1(e1), time_emb)
        e3 = self.enc3(self.down2(e2), time_emb)
        m = self.mid(e3, time_emb)

        d2 = self.up2(m)
        d2 = self.dec2(torch.cat([d2, e2], dim=1), time_emb)
        d1 = self.up1(d2)
        d1 = self.dec1(torch.cat([d1, e1], dim=1), time_emb)
        return torch.sigmoid(self.out(d1))


@torch.no_grad()
def project(projector, image, *, training):
    """Use the same frozen parameters for all three independent projections."""
    mask = candidate_mask(image)
    backgrounds = []
    for retention in RETENTIONS:
        t = image.new_full((len(image),), retention)
        z = condition(image, mask, t, training=training)
        backgrounds.append(projector(z, t))
    stack = torch.stack(backgrounds)
    background = stack.mean(0)
    residuals = image.unsqueeze(0) - stack
    return {
        "candidate_mask": mask,
        "background": background,
        "residual_signed": residuals.mean(0),
        "residual_magnitude": residuals.abs().mean(0),
        "high_residual": high_pass(image) - high_pass(background),
        "dispersion": residuals.std(0, unbiased=False),
    }
