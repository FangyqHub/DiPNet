"""Train the DiPNet projector (Stage 1) or detector (Stage 2)."""

import argparse
import math
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from dipnet import BackgroundProjector, DiPNet
from dipnet.data import ISTDDataset, projection_targets
from dipnet.losses import detection_loss, projection_loss
from dipnet.metrics import evaluate
from dipnet.projector import RETENTIONS, condition, training_candidates


def learning_rate(epoch, epochs, peak):
    """Linear warmup followed by cosine decay, with one-based epochs."""
    warmup = max(1, round(0.05 * epochs))
    if epoch <= warmup:
        return peak * epoch / warmup
    progress = (epoch - warmup) / (epochs - warmup)
    return 1e-6 + 0.5 * (peak - 1e-6) * (1 + math.cos(math.pi * progress))


def build_model(stage, projector_path):
    if stage == 1:
        return BackgroundProjector()
    if not projector_path.is_file():
        raise FileNotFoundError(
            f"Train Stage 1 first or pass --projector. Missing {projector_path}"
        )
    checkpoint = torch.load(projector_path, map_location="cpu", weights_only=True)
    if checkpoint.get("stage1_protocol") != "deployment_aligned_v2":
        raise ValueError("Expected a Stage 1 checkpoint trained with image-derived conditioning")
    model = DiPNet()
    model.projector.load_state_dict(checkpoint["state_dict"], strict=True)
    return model


def train_epoch(model, loader, optimizer, device, stage):
    model.train()
    total = 0.0
    for images, masks in loader:
        optimizer.zero_grad(set_to_none=True)
        x = images.to(device)
        if stage == 1:
            pseudo, supervision = projection_targets(images, masks)
            candidate = training_candidates(x)
            indices = torch.randint(len(RETENTIONS), (len(x),), device=device)
            t = x.new_tensor(RETENTIONS)[indices]
            z = condition(x, candidate, t, training=True)
            loss = projection_loss(
                model(z, t), x, pseudo.to(device), supervision.to(device), candidate
            )
        else:
            loss = detection_loss(model(x, return_aux=True), masks.to(device))

        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite loss. Check the images and masks.")
        loss.backward()
        optimizer.step()
        total += loss.item() * len(x)
    return total / len(loader.dataset)


def save_weights(path, model, epoch, stage):
    state = {"state_dict": model.state_dict(), "epoch": epoch, "stage": stage}
    if stage == 1:
        state["stage1_protocol"] = "deployment_aligned_v2"
    temporary = path.with_suffix(".tmp")
    torch.save(state, temporary)
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", required=True, type=int, choices=(1, 2))
    parser.add_argument("--data", type=Path, required=True, help="Dataset root")
    parser.add_argument("--out", type=Path, default=Path("runs"))
    parser.add_argument(
        "--projector", type=Path, help="Stage 1 weights (default OUT/projector.pth)"
    )
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--crop", type=int, default=256)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument(
        "--validate", action="store_true", help="Use a separate val split in Stage 2"
    )
    args = parser.parse_args()
    if args.epochs < 1 or args.batch_size < 1 or args.workers < 0:
        parser.error("Use positive epochs and batch size, and non-negative workers")
    if args.crop < 16 or args.crop % 8:
        parser.error("--crop must be a multiple of 8 and at least 16")
    if args.stage == 1 and (args.projector or args.validate):
        parser.error("--projector and --validate apply only to Stage 2")

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    args.out.mkdir(parents=True, exist_ok=True)
    model = build_model(args.stage, args.projector or args.out / "projector.pth").to(device)
    train_set = ISTDDataset(args.data, crop_size=args.crop)
    loader = DataLoader(
        train_set,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        persistent_workers=args.workers > 0,
        pin_memory=device.type == "cuda",
    )
    validation = ISTDDataset(args.data, split="val") if args.validate else None
    if validation is not None:
        train_names = {path.name for path, _ in train_set.pairs}
        if any(path.name in train_names for path, _ in validation.pairs):
            parser.error("Validation image IDs overlap with trainval. Use disjoint splits.")
    if args.stage == 1:
        name, peak, decay = "projector.pth", 2e-4, 1e-4
    else:
        name, peak, decay = "dipnet.pth", 5e-4, 1e-3
    optimizer = torch.optim.AdamW(
        (p for p in model.parameters() if p.requires_grad), lr=peak, weight_decay=decay
    )
    best = -1.0
    print(f"Stage {args.stage} | {len(train_set)} images | {device} | {args.out / name}")
    for epoch in range(1, args.epochs + 1):
        lr = learning_rate(epoch, args.epochs, peak)
        for group in optimizer.param_groups:
            group["lr"] = lr
        loss = train_epoch(model, loader, optimizer, device, args.stage)
        save_weights(args.out / name, model, epoch, args.stage)
        message = f"Epoch {epoch}/{args.epochs} | lr {lr:.3g} | loss {loss:.6f}"
        if validation is not None:
            score = evaluate(model, validation, device)["mIoU"]
            message += f" | val mIoU {score:.2%}"
            if score > best:
                best = score
                save_weights(args.out / "best.pth", model, epoch, args.stage)
        print(message, flush=True)


if __name__ == "__main__":
    main()
