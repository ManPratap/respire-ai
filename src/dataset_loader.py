import os

import torch
from PIL import Image
from torch.utils.data import Dataset

LABELS = [
    'Atelectasis', 'Cardiomegaly', 'Effusion', 'Infiltration',
    'Mass', 'Nodule', 'Pneumonia', 'Pneumothorax',
    'Consolidation', 'Edema', 'Emphysema', 'Fibrosis',
    'Pleural_Thickening', 'Hernia'
]


def find_images(image_root):
    """Map every PNG file name under image_root to its full path."""
    paths = {}
    for root, _, files in os.walk(image_root):
        for name in files:
            if name.endswith(".png"):
                paths[name] = os.path.join(root, name)
    return paths


def label_vector(finding_labels):
    """'Mass|Nodule' -> 14 zeros and ones. 'No Finding' -> all zeros."""
    present = set(finding_labels.split("|"))
    return torch.tensor([float(name in present) for name in LABELS])


class ChestXrayDataset(Dataset):
    """One row of the NIH CSV per item: (image, 14 labels)."""

    def __init__(self, rows, image_paths, transform):
        missing = [n for n in rows["Image Index"] if n not in image_paths]
        if missing:
            # Swapping in another image would silently change the split, so stop.
            raise FileNotFoundError(
                f"{len(missing)} images are listed but not on disk, e.g. {missing[0]}"
            )
        self.names = rows["Image Index"].tolist()
        self.findings = rows["Finding Labels"].tolist()
        self.image_paths = image_paths
        self.transform = transform

    def __len__(self):
        return len(self.names)

    def __getitem__(self, idx):
        with Image.open(self.image_paths[self.names[idx]]) as f:
            image = f.convert("RGB")
        return self.transform(image), label_vector(self.findings[idx])
