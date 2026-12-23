"""Predict one X-ray from the command line: python predict.py path/to/xray.png"""
import argparse
import json

import numpy as np
import torch
from PIL import Image

from dataset_loader import LABELS
from gradcam import GradCAM, overlay_heatmap
from model import get_model
from transforms import val_transform


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("image")
    parser.add_argument("--weights", default="../best_model.pth")
    parser.add_argument("--thresholds", default="../best_thresholds.json")
    parser.add_argument("--out", default="gradcam.png")
    args = parser.parse_args()

    with open(args.thresholds) as f:
        thresholds = json.load(f)

    model = get_model(pretrained=False)
    model.load_state_dict(torch.load(args.weights, map_location="cpu", weights_only=True))
    model.eval()

    image = Image.open(args.image).convert("RGB")
    tensor = val_transform(image).unsqueeze(0)
    with torch.no_grad():
        probs = torch.sigmoid(model(tensor))[0].numpy()

    for name, p in zip(LABELS, probs):
        print(f"{name:<20}{p:.3f}{'  above threshold' if p >= thresholds[name] else ''}")

    top = int(np.argmax(probs))
    with GradCAM(model, model.features[-1]) as gradcam:
        cam = gradcam.generate(tensor, top)
    Image.fromarray(overlay_heatmap(np.array(image.resize((224, 224))), cam)).save(args.out)
    print(f"\nGrad-CAM for {LABELS[top]} saved to {args.out}")


if __name__ == "__main__":
    main()
