"""Residual evidence, reliability estimation and complementary gating."""

import math

import torch
from torch import nn
from torch.nn import functional as F


def _gaussian(size, sigma):
    axis = torch.arange(size, dtype=torch.float32) - (size - 1) / 2
    y, x = torch.meshgrid(axis, axis, indexing="ij")
    kernel = torch.exp(-(x.square() + y.square()) / (2 * sigma**2))
    return (kernel / kernel.sum()).view(1, 1, size, size)


def _positive_power(x, exponent=0.5):
    # Avoid the singular derivative of a fractional power at exactly zero.
    positive = x > 0
    safe = torch.where(positive, x, 1.0)
    return torch.where(positive, safe.pow(exponent), 0.0)


def _block(inputs, outputs, kernel=3, groups=1):
    return (
        nn.Conv2d(inputs, outputs, kernel, padding=kernel // 2, groups=groups, bias=False),
        nn.GroupNorm(8, outputs),
        nn.SiLU(inplace=True),
    )


class ResidualEvidenceEncoder(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.net = nn.Sequential(*_block(4, dim), *_block(dim, dim))

    def forward(self, cues):
        maps = [
            cues["residual_signed"],
            cues["residual_magnitude"],
            cues["high_residual"].abs(),
            cues["dispersion"],
        ]
        return self.net(torch.cat(maps, dim=1))


class ProjectionConsistency(nn.Module):
    def __init__(self):
        super().__init__()
        self.gain_raw = nn.Parameter(torch.tensor(3.0))
        self.threshold_raw = nn.Parameter(torch.tensor(0.0))
        self.uncertainty_penalty_raw = nn.Parameter(torch.tensor(0.0))
        self.contrast_scale_raw = nn.Parameter(torch.tensor(0.5))

    def forward(self, magnitude, dispersion, background):
        mean = F.avg_pool2d(background, 15, 1, 7)
        second = F.avg_pool2d(background.square(), 15, 1, 7)
        std = ((second - mean.square()).clamp_min(0) + 1e-6).sqrt()
        contrast = magnitude / (std + 0.01)
        scale = F.softplus(self.contrast_scale_raw) + 1e-6
        strength = 1 - torch.exp(-contrast / scale)
        relative = dispersion / (magnitude + dispersion + 1e-6)
        penalty = F.softplus(self.uncertainty_penalty_raw) * relative
        gain = 1 + F.softplus(self.gain_raw)
        return torch.sigmoid(gain * (strength - penalty - self.threshold_raw.sigmoid()))


class PointSourceConsistency(nn.Module):
    """Gaussian center-surround contrast and directional energy balance."""

    scales = ((3, 0.8, 7, 1.8), (5, 1.1, 9, 2.4), (7, 1.5, 13, 3.2))

    def __init__(self):
        super().__init__()
        for i, (kc, sc, ks, ss) in enumerate(self.scales):
            self.register_buffer(f"center_kernel_{i}", _gaussian(kc, sc))
            self.register_buffer(f"surround_kernel_{i}", _gaussian(ks, ss))
        sobel = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]]) / 8.0
        self.register_buffer("sobel_x", sobel.view(1, 1, 3, 3))
        self.register_buffer("sobel_y", sobel.T.contiguous().view(1, 1, 3, 3))
        self.response_scale_raw = nn.Parameter(torch.tensor(0.0))

    def forward(self, signed, high):
        q = signed.relu() + 0.5 * high.abs()
        context = F.avg_pool2d(q, 15, 1, 7) + 0.01
        scale = F.softplus(self.response_scale_raw) + 1e-6
        responses = []
        for i, (kc, _, ks, _) in enumerate(self.scales):
            center = F.conv2d(q, getattr(self, f"center_kernel_{i}"), padding=kc // 2)
            surround = F.conv2d(q, getattr(self, f"surround_kernel_{i}"), padding=ks // 2)
            response = (center - surround).relu() / context
            responses.append(1 - torch.exp(-response / scale))
        contrast = torch.stack(responses).amax(0)

        ex = F.avg_pool2d(F.conv2d(q, self.sobel_x, padding=1).square(), 5, 1, 2)
        ey = F.avg_pool2d(F.conv2d(q, self.sobel_y, padding=1).square(), 5, 1, 2)
        balance = 2 * _positive_power(ex * ey) / (ex + ey + 1e-6)
        return _positive_power(contrast * balance).clamp(0, 1)


class SemanticSupport(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.net = nn.Sequential(*_block(dim, dim // 2), nn.Conv2d(dim // 2, 1, 1))

    def forward(self, semantic):
        return self.net(semantic).float().sigmoid()


class ReliabilityAggregator(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("gamma", torch.tensor(0.25))

    def forward(self, background, point, semantic):
        return semantic * _positive_power(background * point, self.gamma)


class ReliabilityEstimator(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.background_score = ProjectionConsistency()
        self.point_score = PointSourceConsistency()
        self.semantic_score = SemanticSupport(dim)
        self.aggregator = ReliabilityAggregator()

    def forward(self, cues, semantic):
        # Evaluate small variances, ratios and fractional powers in FP32.
        with torch.autocast(device_type=semantic.device.type, enabled=False):
            sb = self.background_score(
                cues["residual_magnitude"].float(),
                cues["dispersion"].float(),
                cues["background"].float(),
            )
            sp = self.point_score(cues["residual_signed"].float(), cues["high_residual"].float())
        ss = self.semantic_score(semantic)
        return {
            "background_score": sb,
            "point_score": sp,
            "semantic_score": ss,
            "reliability_score": self.aggregator(sb, sp, ss),
        }


class Proposal(nn.Module):
    def __init__(self, inputs, hidden, outputs):
        super().__init__()
        self.net = nn.Sequential(
            *_block(inputs, hidden, kernel=1),
            *_block(hidden, hidden, groups=hidden),
            nn.Conv2d(hidden, outputs, 1),
        )

    def forward(self, *features):
        return self.net(torch.cat(features, dim=1))


class ResidualReliabilityController(nn.Module):
    """Generate both proposals before applying either reliability gate."""

    def __init__(self, dim, gain):
        super().__init__()
        if not math.isfinite(gain) or gain < 0:
            raise ValueError("Correction gain must be finite and non-negative")
        self.feature_proposal = Proposal(3 * dim, dim // 2, dim)
        self.correction_proposal = Proposal(4 * dim, dim // 2, 1)
        self.detection_head = nn.Conv2d(dim, 1, 1)
        self.positive_scale_raw = nn.Parameter(torch.tensor(-2.0))
        self.register_buffer("negative_scale", torch.tensor(4.0))
        self.gain = gain

    def forward(self, detector, evidence, semantic, reliability, return_aux):
        features = (evidence, detector, semantic)
        alpha = 0.5 * self.positive_scale_raw.sigmoid()
        update = alpha * self.feature_proposal(*features).tanh()
        correction = self.negative_scale * self.correction_proposal(*features, update).sigmoid()
        before = self.detection_head(detector + reliability * update)
        logits = before - self.gain * (1 - reliability) * correction
        if not return_aux:
            return logits
        # The base readout is only used to mine hard background pixels.
        with torch.no_grad():
            base = self.detection_head(detector)
        return {
            "logits": logits,
            "permission_logits": before,
            "base_logits": base,
            "feature_proposal": update,
            "correction_proposal": correction,
        }
