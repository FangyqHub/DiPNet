"""Pixel and target metrics at original image resolution."""

import numpy as np
import torch
from scipy import ndimage
from torch.utils.data import DataLoader

from .data import pad_image


@torch.inference_mode()
def predict(model, images):
    """Return probabilities cropped to the unpadded image dimensions."""
    h, w = images.shape[-2:]
    model.eval()
    return model(pad_image(images))[..., :h, :w].sigmoid()


def evaluate(model, dataset, device, threshold=0.5):
    metrics = Metrics(threshold)
    for image, mask in DataLoader(dataset, batch_size=1):
        metrics.update(predict(model, image.to(device)), mask)
    return metrics.compute()


def _components(mask):
    """Return centroids and areas of 8-connected regions in scan order."""
    labels, count = ndimage.label(mask, structure=np.ones((3, 3)))
    if not count:
        return np.empty((0, 2)), np.empty(0, dtype=int)
    rows, cols = np.nonzero(labels)
    ids = labels[rows, cols] - 1
    areas = np.bincount(ids)
    sums = np.column_stack((np.bincount(ids, rows), np.bincount(ids, cols)))
    return sums / areas[:, None], areas


class Metrics:
    """Accumulate mIoU, nIoU, F1, Pd and Fa as fractions across images."""

    def __init__(self, threshold=0.5):
        if not 0 <= threshold <= 1:
            raise ValueError("threshold must be in [0, 1]")
        self.threshold = threshold
        self.tp = self.fp = self.fn = 0
        self.iou_sum = 0.0
        self.images = self.pixels = 0
        self.targets = self.hits = self.false_pixels = 0

    def update(self, probability, mask):
        """Update from equally sized [B, 1, H, W] tensors after removing padding."""
        if probability.shape != mask.shape or mask.ndim != 4 or mask.shape[1] != 1:
            raise ValueError("Expected matching [B, 1, H, W] probability and mask tensors")
        preds = (probability[:, 0] > self.threshold).cpu().numpy()
        truths = (mask[:, 0] > 0).cpu().numpy()
        for pred, truth in zip(preds, truths):
            tp = np.count_nonzero(pred & truth)
            fp = np.count_nonzero(pred) - tp
            fn = np.count_nonzero(truth) - tp
            self.tp += tp
            self.fp += fp
            self.fn += fn
            union = tp + fp + fn
            self.iou_sum += tp / union if union else 1.0
            self.images += 1
            self.pixels += pred.size

            centers, areas = _components(pred)
            targets, _ = _components(truth)
            self.targets += len(targets)
            for center in targets:
                # Each target claims the first unmatched region within three pixels.
                distance_sq = np.sum((centers - center) ** 2, axis=1)
                matches = np.flatnonzero((areas > 0) & (distance_sq < 9))
                if matches.size:
                    self.hits += 1
                    areas[matches[0]] = 0
            self.false_pixels += int(areas.sum())

    def compute(self):
        if not self.images:
            raise ValueError("No images evaluated")
        return {
            "mIoU": self.tp / max(1, self.tp + self.fp + self.fn),
            "nIoU": self.iou_sum / self.images,
            "F1": 2 * self.tp / max(1, 2 * self.tp + self.fp + self.fn),
            "Pd": self.hits / max(1, self.targets),
            "Fa": self.false_pixels / self.pixels,
        }
