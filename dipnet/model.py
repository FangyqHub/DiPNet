"""DiPNet detector and multiscale feature fusion."""

import torch
from torch import nn
from torch.nn import functional as F

from .projector import BackgroundProjector, project
from .rrc import ReliabilityEstimator, ResidualEvidenceEncoder, ResidualReliabilityController


class BasicConv(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 3):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size, 1, kernel_size // 2, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.conv(x)


class ResDilatedBlock(nn.Module):
    def __init__(self, dim: int, dilation: int = 1):
        super().__init__()
        self.conv1 = nn.Conv2d(dim, dim, 3, padding=dilation, dilation=dilation, bias=False)
        self.bn1 = nn.BatchNorm2d(dim)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(dim, dim, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.relu(out + x)


class MultiDilatedContextBlock(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.branches = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Conv2d(dim, dim, 3, 1, dilation, dilation=dilation, groups=dim, bias=False),
                    nn.BatchNorm2d(dim),
                    nn.ReLU(inplace=True),
                )
                for dilation in (1, 3, 5)
            ]
        )
        self.project = nn.Sequential(
            nn.Conv2d(dim * 3, dim, 1, bias=False),
            nn.BatchNorm2d(dim),
        )
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        context = torch.cat([branch(x) for branch in self.branches], dim=1)
        return self.act(x + self.project(context))


def _downsample(dim, dilation):
    return (
        nn.Conv2d(dim, dim, 3, 2, 1, bias=False),
        nn.BatchNorm2d(dim),
        nn.ReLU(inplace=True),
        ResDilatedBlock(dim, dilation),
    )


class Backbone(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.layer1 = nn.Sequential(BasicConv(1, dim), ResDilatedBlock(dim))
        self.layer2 = nn.Sequential(*_downsample(dim, 2))
        self.layer3 = nn.Sequential(*_downsample(dim, 4))
        self.layer4 = nn.Sequential(*_downsample(dim, 4), BasicConv(dim, dim))
        self.context = MultiDilatedContextBlock(dim)

    def forward(self, x):
        f1 = self.layer1(x)
        f2 = self.layer2(f1)
        f3 = self.layer3(f2)
        f4 = self.context(self.layer4(f3))
        return f1, f2, f3, f4


def _merge(skip, deep):
    up = F.interpolate(deep, scale_factor=2, mode="bilinear", align_corners=False)
    return torch.cat((skip, up), dim=1)


class DiPNet(nn.Module):
    """Single-channel infrared detector. Load a trained projector before Stage 2."""

    def __init__(self, gain=1.0):
        super().__init__()
        dim = 64
        self.projector = BackgroundProjector().requires_grad_(False).eval()
        self.backbone = Backbone(dim)
        self.up_conv3 = BasicConv(2 * dim, dim)
        self.up_conv2 = BasicConv(2 * dim, dim)
        self.up_conv1 = BasicConv(2 * dim, dim)
        self.semantic_context = BasicConv(dim, dim, kernel_size=1)
        self.evidence_encoder = ResidualEvidenceEncoder(dim)
        self.reliability_estimator = ReliabilityEstimator(dim)
        self.controller = ResidualReliabilityController(dim, gain)

    def train(self, mode=True):
        super().train(mode)
        self.projector.eval()
        return self

    def forward(self, x, return_aux=False):
        """Return [B, 1, H, W] logits, or the intermediate maps for training."""
        if x.ndim != 4 or x.size(1) != 1 or not x.is_floating_point():
            raise ValueError("Expected a floating-point [B, 1, H, W] image batch")
        h, w = x.shape[-2:]
        if h % 8 or w % 8:
            x = F.pad(x, (0, -w % 8, 0, -h % 8))

        cues = project(self.projector, x, training=self.training)
        f1, f2, f3, f4 = self.backbone(x)
        m3 = self.up_conv3(_merge(f3, f4))
        m2 = self.up_conv2(_merge(f2, m3))
        detector = self.up_conv1(_merge(f1, m2))
        semantic = F.interpolate(
            self.semantic_context(f4), size=x.shape[-2:], mode="bilinear", align_corners=False
        )
        evidence = self.evidence_encoder(cues)
        scores = self.reliability_estimator(cues, semantic)
        outputs = self.controller(
            detector, evidence, semantic, scores["reliability_score"], return_aux
        )
        if not return_aux:
            return outputs[..., :h, :w]
        maps = {**outputs, **scores, **cues}
        return {key: value[..., :h, :w] for key, value in maps.items()}
