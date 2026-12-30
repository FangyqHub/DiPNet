"""Predict one infrared mask or evaluate DiPNet on a labeled split."""

import argparse
from pathlib import Path

import torch
from PIL import Image

from dipnet import DiPNet
from dipnet.data import ISTDDataset, load_image
from dipnet.metrics import evaluate, predict


def load_model(weights, device, gain=1.0):
    checkpoint = torch.load(weights, map_location="cpu", weights_only=True)
    if checkpoint.get("stage") == 1:
        raise ValueError("Inference requires the full Stage 2 checkpoint")
    model = DiPNet(gain=gain)
    model.load_state_dict(checkpoint.get("state_dict", checkpoint), strict=True)
    return model.to(device).eval()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--image", type=Path, help="Path to a single image")
    source.add_argument("--data", type=Path, help="Root directory of a labeled dataset")
    parser.add_argument("--weights", type=Path, required=True, help="Stage 2 checkpoint")
    parser.add_argument("--output", type=Path, default=Path("prediction.png"))
    parser.add_argument("--split", choices=("val", "test"), default="test")
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--gain", type=float, default=1.0, help="Correction coefficient g")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()
    if not 0 <= args.threshold <= 1:
        parser.error("--threshold must lie in [0, 1]")
    model = load_model(args.weights, args.device, args.gain)
    if args.image is not None:
        if args.output.suffix.lower() != ".png" or args.output.resolve() == args.image.resolve():
            parser.error("Choose a PNG output path different from the input")
        image = load_image(args.image).unsqueeze(0).to(args.device)
        probability = predict(model, image)[0, 0]
        mask = (probability > args.threshold).byte().cpu().numpy() * 255
        args.output.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(mask).save(args.output)
        print(f"Saved {args.output} ({mask.shape[1]} x {mask.shape[0]})")
    else:
        dataset = ISTDDataset(args.data, args.split)
        scores = evaluate(model, dataset, args.device, args.threshold)
        print(f"{args.split} | {len(dataset)} images | threshold {args.threshold} | g {args.gain}")
        for name, value in scores.items():
            print(f"Fa {value * 1e6:.3f} x 1e-6" if name == "Fa" else f"{name} {value:.2%}")


if __name__ == "__main__":
    main()
