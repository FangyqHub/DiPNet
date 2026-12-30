"""Training objectives for background projection and target detection."""

import torch
from torch.nn import functional as F


def _mean_on(value, mask):
    """Average over a set, defining the empty-set contribution as zero."""
    return (value * mask).sum() / mask.sum().clamp_min(1)


def _regional_l1(pred, target, weight):
    # Normalize each image independently. Ignore regions below one effective pixel.
    mass = weight.sum((1, 2, 3))
    error = ((pred - target).abs() * weight).sum((1, 2, 3))
    return _mean_on(error / mass.clamp_min(1e-6), mass >= 1)


def projection_loss(pred, image, pseudo_background, supervision_mask, candidate_mask):
    """Stage 1. Split the image into target, false candidate and background regions."""
    pred = pred.float()
    outside = 1 - supervision_mask
    target = _regional_l1(pred, pseudo_background, supervision_mask)
    candidate = _regional_l1(pred, image, outside * candidate_mask)
    background = _regional_l1(pred, image, outside * (1 - candidate_mask))
    gradient = sum(F.l1_loss(pred.diff(dim=d), pseudo_background.diff(dim=d)) for d in (-1, -2))
    return target + 0.5 * candidate + background + 0.4 * gradient


def _readout_loss(logits, target, positive, hard):
    logits = logits.float()
    bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    focal = (1 - (-bce).exp()).square() * bce
    balanced = _mean_on(focal, positive) + 0.5 * _mean_on(focal, ~positive)

    prob = logits.sigmoid()
    dims = (1, 2, 3)
    overlap = (prob * target).sum(dims)
    area = target.sum(dims)
    total = prob.sum(dims) + area
    iou = 1 - (overlap + 1e-6) / (total - overlap + 1e-6)
    dice = 1 - (2 * overlap + 1e-6) / (total + 1e-6)
    # Empty images penalize mean foreground probability for both overlap terms.
    empty = prob.mean(dims)
    return (
        balanced
        + 3 * torch.where(area > 0, iou, empty).mean()
        + 3 * torch.where(area > 0, dice, empty).mean()
        + 0.5 * _mean_on(F.softplus(logits), hard)
        + 0.1 * _mean_on(F.softplus(2 - logits), positive)
    )


def detection_loss(output, target):
    """Stage 2. Supervise both readouts and the shared spatial reliability map."""
    target = target.float()
    positive = target > 0.5
    before = output["permission_logits"]
    with torch.no_grad():
        background = F.max_pool2d(target, 3, 1, 1) <= 0.5
        base = output["base_logits"].float().sigmoid()
        hard = background & (torch.maximum(base, before.float().sigmoid()) > 0.5)

    score = output["reliability_score"].float().clamp(1e-6, 1 - 1e-6)
    reliability = _mean_on(-score.log(), positive) + 2 * _mean_on(-torch.log1p(-score), hard)
    final_loss = _readout_loss(output["logits"], target, positive, hard)
    aux_loss = _readout_loss(before, target, positive, hard)
    return final_loss + 0.5 * aux_loss + 0.3 * reliability
