import argparse
import random

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from dataset_loader import ChestXrayDataset, find_images, label_vector
from model import get_model
from splits import SEED, splits_from_data_dir
from transforms import train_transform, val_transform

PATIENCE = 5

# The learning rates below were chosen for batches of 8. Bigger batches take
# fewer steps, so we scale the rates by batch_size / 8 (linear scaling rule).
BASE_BATCH = 8


def get_pos_weight(rows):
    """How much more a missed disease costs than a false alarm, per disease.

    Uses training rows only. Clamped to 1-10 so Hernia does not dominate.
    """
    labels = torch.stack([label_vector(f) for f in rows["Finding Labels"]])
    positives = labels.sum(dim=0).clamp(min=1)
    return ((len(labels) - positives) / positives).clamp(1.0, 10.0)


def set_phase(model, phase, scale):
    """Unfreeze more of the network in each phase and return a new optimizer."""
    if phase == 1:
        backbone, backbone_lr, head_lr = [], 0.0, 3e-4
    elif phase == 2:
        backbone = [p for n, p in model.features.named_parameters()
                    if "denseblock4" in n or "norm5" in n]
        backbone_lr, head_lr = 1e-5, 1e-4
    else:
        backbone, backbone_lr, head_lr = list(model.features.parameters()), 2e-6, 2e-5

    for p in model.features.parameters():
        p.requires_grad = False
    for p in backbone:
        p.requires_grad = True

    groups = [{"params": model.classifier.parameters(), "lr": head_lr * scale}]
    if backbone:
        groups.append({"params": backbone, "lr": backbone_lr * scale})
    optimizer = torch.optim.Adam(groups, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", patience=2, factor=0.5)
    return optimizer, scheduler


def phase_for(epoch):
    """Epochs 1-4: classifier. 5-9: plus last dense block. 10+: everything."""
    return 1 if epoch <= 4 else 2 if epoch <= 9 else 3


def validation_loss(model, loader, criterion, device):
    model.eval()
    total, count = 0.0, 0
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            total += criterion(model(images), labels).item() * len(images)
            count += len(images)
    return total / count


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="../archive",
                        help="folder with Data_Entry_2017.csv and the two official list files")
    parser.add_argument("--images", default=None, help="image folder, if not inside --data")
    parser.add_argument("--out", default="../best_model.pth")
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--max-train-images", type=int, default=None)
    parser.add_argument("--no-pretrained", action="store_true",
                        help="start from random weights (only useful for a quick check)")
    args = parser.parse_args()

    random.seed(SEED)
    torch.manual_seed(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda"
    print("Device:", device, flush=True)

    splits = splits_from_data_dir(args.data, args.max_train_images)
    for name, rows in splits.items():
        print(f"{name:<6}{len(rows):>7} images {rows['Patient ID'].nunique():>7} patients")

    image_paths = find_images(args.images or args.data)
    train_ds = ChestXrayDataset(splits["train"], image_paths, train_transform)
    val_ds = ChestXrayDataset(splits["val"], image_paths, val_transform)

    # Plain shuffling: healthy X-rays are seen as often as they occur, and
    # pos_weight alone handles rare diseases.
    loader_args = dict(batch_size=args.batch_size, num_workers=args.workers, pin_memory=use_amp)
    train_loader = DataLoader(train_ds, shuffle=True, **loader_args)
    val_loader = DataLoader(val_ds, shuffle=False, **loader_args)

    model = get_model(pretrained=not args.no_pretrained).to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=get_pos_weight(splits["train"]).to(device))
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    best_val, no_improve, phase = float("inf"), 0, 0
    for epoch in range(1, args.epochs + 1):
        if phase_for(epoch) != phase:
            phase = phase_for(epoch)
            optimizer, scheduler = set_phase(model, phase, args.batch_size / BASE_BATCH)
            no_improve = 0  # give each phase its own chance to improve
        print(f"\nEpoch {epoch}/{args.epochs}  [Phase {phase}]", flush=True)

        model.train()
        total = 0.0
        for images, labels in tqdm(train_loader, desc="train", mininterval=10):
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            with torch.autocast(device.type, enabled=use_amp):
                loss = criterion(model(images), labels)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
            total += loss.item() * len(images)

        val_loss = validation_loss(model, val_loader, criterion, device)
        scheduler.step(val_loss)
        print(f"train loss {total / len(train_ds):.4f}   val loss {val_loss:.4f}", flush=True)

        if val_loss < best_val:
            best_val, no_improve = val_loss, 0
            torch.save(model.state_dict(), args.out)
            print("Saved", args.out, flush=True)
        else:
            no_improve += 1
            if no_improve >= PATIENCE:
                print("Early stopping", flush=True)
                break

    print(f"\nBest val loss: {best_val:.4f}")


if __name__ == "__main__":
    main()
