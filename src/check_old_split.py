"""Measure how much the FIRST version's test set overlapped its training set.

It repeats the old random choices (seed 42) on the NIH CSV and counts shared
images and shared patients. Needs only the CSV, not the images.
"""
import argparse
import random

import pandas as pd
import torch
from torch.utils.data import random_split


def old_split_overlap(rows, subset=15000, n_train=12750, n_test=10000):
    random.seed(42)
    torch.manual_seed(42)
    chosen = random.sample(range(len(rows)), subset)
    train, _ = random_split(range(subset), [n_train, subset - n_train])
    train = rows.iloc[[chosen[i] for i in train.indices]]
    test = rows.iloc[-n_test:]
    return {
        "test_images": len(test),
        "test_images_also_in_training": int(test["Image Index"].isin(train["Image Index"]).sum()),
        "test_images_of_a_training_patient": int(test["Patient ID"].isin(train["Patient ID"]).sum()),
        "training_images": len(train),
        # The old sampler gave these a weight of zero, so they were never shown.
        "healthy_training_images_never_shown": int((train["Finding Labels"] == "No Finding").sum()),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default="../archive/Data_Entry_2017.csv")
    for name, value in old_split_overlap(pd.read_csv(parser.parse_args().csv)).items():
        print(f"{name:<40}{value:>7}")
