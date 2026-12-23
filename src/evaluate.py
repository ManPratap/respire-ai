"""Score the model on patients it has never seen.

1. Choose one threshold per disease on the VALIDATION patients.
2. Apply those fixed thresholds to the TEST patients and report the scores.
"""
import argparse
import json
import os

import numpy as np
import torch
from sklearn.metrics import (
    f1_score, precision_recall_curve, precision_score, recall_score, roc_auc_score
)
from torch.utils.data import DataLoader

from dataset_loader import LABELS, ChestXrayDataset, find_images
from model import get_model
from splits import SEED, splits_from_data_dir
from transforms import val_transform


def predict(model, dataset, device, batch_size, workers):
    loader = DataLoader(dataset, batch_size=batch_size, num_workers=workers)
    probs, labels = [], []
    model.eval()
    with torch.no_grad():
        for images, y in loader:
            probs.append(torch.sigmoid(model(images.to(device))).cpu().numpy())
            labels.append(y.numpy())
    return np.vstack(probs), np.vstack(labels).astype(int)


def tune_thresholds(labels, probs):
    """The threshold with the best F1 for each disease."""
    thresholds = []
    for i, name in enumerate(LABELS):
        if labels[:, i].sum() == 0:
            print(f"No validation cases of {name}; using 0.5")
            thresholds.append(0.5)
            continue
        precision, recall, cuts = precision_recall_curve(labels[:, i], probs[:, i])
        # The last precision/recall point has no threshold attached to it.
        f1 = 2 * precision[:-1] * recall[:-1] / (precision[:-1] + recall[:-1] + 1e-8)
        thresholds.append(float(cuts[np.argmax(f1)]))
    return np.array(thresholds)


def macro_auc(labels, probs):
    """Mean AUC over the diseases that have both positive and negative cases."""
    aucs = [roc_auc_score(labels[:, i], probs[:, i])
            for i in range(labels.shape[1]) if 0 < labels[:, i].sum() < len(labels)]
    return float(np.mean(aucs)) if aucs else None


def auc_interval(labels, probs, patients, repeats=200):
    """95% interval for macro AUC. Resamples patients, not images, because
    images of one patient are not independent."""
    rng = np.random.default_rng(SEED)
    groups = [np.flatnonzero(patients == p) for p in np.unique(patients)]
    scores = []
    for _ in range(repeats):
        chosen = rng.integers(len(groups), size=len(groups))
        idx = np.concatenate([groups[g] for g in chosen])
        score = macro_auc(labels[idx], probs[idx])
        if score is not None:
            scores.append(score)
    return [float(x) for x in np.percentile(scores, [2.5, 97.5])] if scores else None


def score(labels, probs, thresholds, patients):
    predicted = (probs >= thresholds).astype(int)
    per_disease = {}
    for i, name in enumerate(LABELS):
        y, p = labels[:, i], predicted[:, i]
        has_both = 0 < y.sum() < len(y)
        per_disease[name] = {
            "auc": float(roc_auc_score(y, probs[:, i])) if has_both else None,
            "f1": float(f1_score(y, p, zero_division=0)),
            "precision": float(precision_score(y, p, zero_division=0)),
            "recall": float(recall_score(y, p, zero_division=0)),
            "positives": int(y.sum()),
            "threshold": float(thresholds[i]),
        }
    healthy = labels.sum(axis=1) == 0
    return {
        "test_images": len(labels),
        "test_patients": len(np.unique(patients)),
        "macro_auc": macro_auc(labels, probs),
        "macro_auc_95_interval": auc_interval(labels, probs, patients),
        "macro_f1": float(np.mean([d["f1"] for d in per_disease.values()])),
        "macro_precision": float(np.mean([d["precision"] for d in per_disease.values()])),
        "macro_recall": float(np.mean([d["recall"] for d in per_disease.values()])),
        # Of X-rays labelled "No Finding", how many get at least one alarm?
        "healthy_flagged": float(predicted[healthy].any(axis=1).mean()) if healthy.any() else None,
        "per_disease": per_disease,
    }


def to_markdown(r):
    def show(x):
        return "n/a" if x is None else f"{x:.3f}"

    interval = r["macro_auc_95_interval"]
    interval = f" (95% interval {interval[0]:.3f} to {interval[1]:.3f})" if interval else ""
    lines = [
        f"Test set: {r['test_images']:,} images from {r['test_patients']:,} patients "
        "not used for training or for choosing thresholds.",
        "",
        "| Metric (macro, 14 classes) | Value |",
        "| --- | --- |",
        f"| ROC-AUC | {show(r['macro_auc'])}{interval} |",
        f"| F1 | {show(r['macro_f1'])} |",
        f"| Precision | {show(r['macro_precision'])} |",
        f"| Recall | {show(r['macro_recall'])} |",
        f"| \"No Finding\" X-rays with at least one false alarm | {show(r['healthy_flagged'])} |",
        "",
        "| Disease | Test cases | ROC-AUC | F1 | Precision | Recall |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for name, d in r["per_disease"].items():
        lines.append(f"| {name.replace('_', ' ')} | {d['positives']} | {show(d['auc'])} | "
                     f"{show(d['f1'])} | {show(d['precision'])} | {show(d['recall'])} |")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="../archive")
    parser.add_argument("--images", default=None, help="image folder, if not inside --data")
    parser.add_argument("--weights", default="../best_model.pth")
    parser.add_argument("--out", default="..", help="where to write thresholds and results")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    splits = splits_from_data_dir(args.data)
    image_paths = find_images(args.images or args.data)

    model = get_model(pretrained=False)
    model.load_state_dict(torch.load(args.weights, map_location=device, weights_only=True))
    model.to(device)

    def run(name):
        dataset = ChestXrayDataset(splits[name], image_paths, val_transform)
        print(f"Predicting {name}: {len(dataset)} images", flush=True)
        return predict(model, dataset, device, args.batch_size, args.workers)

    val_probs, val_labels = run("val")
    thresholds = tune_thresholds(val_labels, val_probs)
    test_probs, test_labels = run("test")
    results = score(test_labels, test_probs, thresholds, splits["test"]["Patient ID"].to_numpy())

    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "best_thresholds.json"), "w") as f:
        json.dump(dict(zip(LABELS, thresholds.tolist())), f, indent=2)
    with open(os.path.join(args.out, "results.json"), "w") as f:
        json.dump(results, f, indent=2)
    table = to_markdown(results)
    with open(os.path.join(args.out, "results.md"), "w") as f:
        f.write(table)
    print("\n" + table)


if __name__ == "__main__":
    main()
