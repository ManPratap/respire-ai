import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch
from PIL import Image

from check_old_split import old_split_overlap
from dataset_loader import LABELS, ChestXrayDataset, find_images, label_vector
from evaluate import tune_thresholds
from gradcam import GradCAM
from model import get_model
from resize_images import resize_one
from splits import check_no_shared_patients, splits_from_data_dir
from train import get_pos_weight
from transforms import val_transform

SRC = Path(__file__).parent.parent / "src"


def test_no_patient_is_in_two_splits(data_dir):
    splits = splits_from_data_dir(data_dir)
    patients = [set(s["Patient ID"]) for s in splits.values()]
    assert not (patients[0] & patients[1] or patients[0] & patients[2] or patients[1] & patients[2])
    assert sum(len(s) for s in splits.values()) == len(pd.read_csv(data_dir / "Data_Entry_2017.csv"))


def test_smaller_training_set_keeps_the_same_val_and_test(data_dir):
    full = splits_from_data_dir(data_dir)
    small = splits_from_data_dir(data_dir, max_train_images=10)
    assert len(small["train"]) < len(full["train"])
    for name in ("val", "test"):
        assert small[name].equals(full[name])


def test_shared_patient_is_refused():
    one = pd.DataFrame({"Patient ID": [1, 2]})
    with pytest.raises(ValueError, match="1 patients are in both"):
        check_no_shared_patients({"train": one, "test": one[one["Patient ID"] == 2]})


def test_labels():
    assert label_vector("No Finding").sum() == 0
    assert [LABELS[i] for i in label_vector("Mass|Nodule").nonzero()] == ["Mass", "Nodule"]


def test_missing_image_is_an_error(data_dir):
    rows = splits_from_data_dir(data_dir)["train"]
    paths = find_images(data_dir)
    paths.pop(rows["Image Index"][0])
    with pytest.raises(FileNotFoundError):
        ChestXrayDataset(rows, paths, val_transform)


def test_pos_weight_is_clamped():
    weights = get_pos_weight(pd.DataFrame({"Finding Labels": ["Mass"] * 3 + ["Hernia"] + ["No Finding"] * 16}))
    assert weights[LABELS.index("Mass")].item() == pytest.approx(17 / 3)
    assert weights[LABELS.index("Hernia")] == 10


def test_threshold_separates_a_perfect_model():
    labels = np.zeros((6, 14), dtype=int)
    labels[3:, 0] = 1
    probs = np.tile(np.array([[.1], [.2], [.3], [.7], [.8], [.9]]), (1, 14))
    thresholds = tune_thresholds(labels, probs)
    assert ((probs[:, 0] >= thresholds[0]) == labels[:, 0]).all()
    assert thresholds[1] == 0.5  # no positive cases to tune on


def test_resized_copy_gives_the_model_the_same_pixels(data_dir, tmp_path):
    source = data_dir / "00000001_000.png"
    target = tmp_path / "small.png"
    resize_one((str(source), str(target)))
    a, b = (val_transform(Image.open(p).convert("RGB")) for p in (source, target))
    assert torch.equal(a, b)


def test_gradcam_heatmap_and_hook_cleanup():
    model = get_model(pretrained=False).eval()
    layer = model.features[-1]
    with GradCAM(model, layer) as cam:
        heatmap = cam.generate(torch.randn(1, 3, 224, 224), 0)
    assert heatmap.shape == (224, 224)
    assert 0 <= heatmap.min() and heatmap.max() <= 1
    assert len(layer._forward_hooks) == 0


def test_old_split_check_counts_overlap():
    rows = pd.DataFrame({"Image Index": [f"{i}.png" for i in range(100)],
                         "Finding Labels": ["No Finding"] * 100, "Patient ID": [1] * 100})
    result = old_split_overlap(rows, subset=100, n_train=100, n_test=10)
    assert result["test_images_also_in_training"] == 10
    assert result["healthy_training_images_never_shown"] == 100


def test_train_then_evaluate(data_dir, tmp_path):
    out = tmp_path / "out"
    common = ["--data", str(data_dir), "--batch-size", "8", "--workers", "0"]
    subprocess.run([sys.executable, "train.py", *common, "--epochs", "1", "--no-pretrained",
                    "--out", str(tmp_path / "m.pth")], cwd=SRC, check=True)
    subprocess.run([sys.executable, "evaluate.py", *common, "--weights", str(tmp_path / "m.pth"),
                    "--out", str(out)], cwd=SRC, check=True)
    results = json.loads((out / "results.json").read_text())
    assert results["test_images"] == len(splits_from_data_dir(data_dir)["test"])
    assert 0 <= results["macro_auc"] <= 1
    assert set(json.loads((out / "best_thresholds.json").read_text())) == set(LABELS)
    assert "ROC-AUC" in (out / "results.md").read_text()
