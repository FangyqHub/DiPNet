"""Grayscale infrared images and binary target masks."""

import random
import warnings
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import Dataset


def _gray(path):
    with Image.open(path) as image:
        return image.convert("L")


def _tensor(image):
    return torch.from_numpy(np.array(image, dtype=np.float32)).unsqueeze(0) / 255.0


def load_image(path):
    """Read an 8-bit image as a [1, H, W] float tensor in [0, 1]."""
    return _tensor(_gray(path))


def pad_image(x, multiple=32):
    """Pad only the bottom and right edges before full-resolution inference."""
    h, w = x.shape[-2:]
    return F.pad(x, (0, -w % multiple, 0, -h % multiple))


def projection_targets(images, masks):
    """Create Stage 1 supervision on the CPU, independently of conditioning."""
    import cv2

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    backgrounds, regions = [], []
    for image, mask in zip(images[:, 0], masks[:, 0]):
        pixels = (image.numpy() * 255).round().astype(np.uint8)
        region = cv2.dilate(mask.numpy().astype(np.uint8), kernel)
        backgrounds.append(cv2.inpaint(pixels, region, 3, cv2.INPAINT_TELEA))
        regions.append(region)
    pseudo = torch.from_numpy(np.stack(backgrounds)).unsqueeze(1).float() / 255
    supervision = torch.from_numpy(np.stack(regions)).unsqueeze(1).float()
    return pseudo, supervision


def _augment(image, mask, size):
    for flip in (Image.Transpose.FLIP_LEFT_RIGHT, Image.Transpose.FLIP_TOP_BOTTOM):
        if random.random() < 0.5:
            image, mask = image.transpose(flip), mask.transpose(flip)
    if random.random() < 0.5:
        rotation = random.choice(
            (
                Image.Transpose.ROTATE_90,
                Image.Transpose.ROTATE_180,
                Image.Transpose.ROTATE_270,
            )
        )
        image, mask = image.transpose(rotation), mask.transpose(rotation)

    max_x = max(0, image.width - size)
    max_y = max(0, image.height - size)
    ys, xs = np.nonzero(np.asarray(mask))
    if len(xs) and random.random() < 0.35:
        # Jitter the crop around a foreground pixel to retain tiny targets.
        i = random.randrange(len(xs))
        q = size // 4
        cx = int(xs[i]) + random.randint(-q, q)
        cy = int(ys[i]) + random.randint(-q, q)
        x = min(max_x, max(0, cx - random.randint(q, 3 * size // 4)))
        y = min(max_y, max(0, cy - random.randint(q, 3 * size // 4)))
    else:
        x, y = random.randint(0, max_x), random.randint(0, max_y)
    # PIL fills out-of-bounds pixels with zeros for images smaller than the crop.
    box = (x, y, x + size, y + size)
    return image.crop(box), mask.crop(box)


class ISTDDataset(Dataset):
    """Read split/img and split/gt pairs, or select a flat dataset by split.txt."""

    def __init__(self, root, split="trainval", crop_size=256):
        root = Path(root)
        folder = root / split if (root / split).is_dir() else root
        images = folder / ("img" if (folder / "img").is_dir() else "images")
        masks = folder / ("gt" if (folder / "gt").is_dir() else "masks")
        manifest = root / f"{split}.txt"
        names = sorted(p.name for p in images.glob("*.png"))
        if manifest.is_file():
            lines = manifest.read_text(encoding="utf-8-sig").splitlines()
            ids = [Path(line.strip()).stem + ".png" for line in lines if line.strip()]
            if folder == root:
                names = ids
            elif sorted(ids) != names:
                warnings.warn(
                    f"{manifest} differs from {images}. Using {len(names)} PNG files in {images}."
                )
        elif folder == root:
            raise FileNotFoundError(f"Expected {root / split} or {manifest}")
        if not names or len(names) != len(set(names)):
            raise ValueError(f"Empty or duplicate image list for {split} in {root}")
        self.pairs = [(images / name, masks / name) for name in names]
        for pair in self.pairs:
            for path in pair:
                if not path.is_file():
                    raise FileNotFoundError(path)
        self.training = split in ("train", "trainval")
        self.crop_size = crop_size

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, index):
        image_path, mask_path = self.pairs[index]
        image, mask = _gray(image_path), _gray(mask_path)
        if mask.size != image.size:
            warnings.warn(
                f"Resizing {mask_path} from {mask.size} to {image.size} with nearest neighbor."
            )
            mask = mask.resize(image.size, Image.Resampling.NEAREST)
        threshold = 0 if mask.getextrema()[1] <= 1 else 127
        mask = mask.point(lambda x: 255 if x > threshold else 0)
        if self.training:
            image, mask = _augment(image, mask, self.crop_size)
        return _tensor(image), _tensor(mask)
