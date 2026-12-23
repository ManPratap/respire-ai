"""Patient-level train / validation / test split.

One patient can have many X-rays. If some are in training and others in test,
the model can score well by recognising the patient. So we split patients, and
every image follows its patient.

The test set is the official NIH test_list.txt, which is already separated by
patient, so results can be compared with published work.
"""
import os
import random

import pandas as pd

SEED = 42
VAL_FRACTION = 0.1


def read_list(path):
    with open(path) as f:
        return {line.strip() for line in f if line.strip()}


def make_splits(csv_path, train_val_list, test_list, max_train_images=None, seed=SEED):
    """Return {'train': rows, 'val': rows, 'test': rows}."""
    rows = pd.read_csv(csv_path)
    train_val = rows[rows["Image Index"].isin(read_list(train_val_list))]
    test = rows[rows["Image Index"].isin(read_list(test_list))]

    patients = sorted(train_val["Patient ID"].unique())
    random.Random(seed).shuffle(patients)
    n_val = max(1, round(len(patients) * VAL_FRACTION))
    val_patients, train_patients = patients[:n_val], patients[n_val:]

    if max_train_images:
        # Add whole patients until we have enough images.
        counts = train_val["Patient ID"].value_counts()
        kept, total = [], 0
        for p in train_patients:
            if total >= max_train_images:
                break
            kept.append(p)
            total += counts[p]
        train_patients = kept

    splits = {
        "train": train_val[train_val["Patient ID"].isin(train_patients)],
        "val": train_val[train_val["Patient ID"].isin(val_patients)],
        "test": test,
    }
    splits = {name: part.reset_index(drop=True) for name, part in splits.items()}
    check_no_shared_patients(splits)
    return splits


def check_no_shared_patients(splits):
    names = list(splits)
    for i, a in enumerate(names):
        if len(splits[a]) == 0:
            raise ValueError(f"The {a} split is empty")
        for b in names[i + 1:]:
            shared = set(splits[a]["Patient ID"]) & set(splits[b]["Patient ID"])
            if shared:
                raise ValueError(f"{len(shared)} patients are in both {a} and {b}")


def splits_from_data_dir(data_dir, max_train_images=None):
    return make_splits(
        os.path.join(data_dir, "Data_Entry_2017.csv"),
        os.path.join(data_dir, "train_val_list.txt"),
        os.path.join(data_dir, "test_list.txt"),
        max_train_images=max_train_images,
    )
