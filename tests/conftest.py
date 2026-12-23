import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

FINDINGS = ["No Finding", "Mass", "Mass|Nodule", "Effusion", "No Finding"]


@pytest.fixture
def data_dir(tmp_path):
    """A tiny made-up dataset laid out like the NIH download."""
    rng = np.random.default_rng(0)
    rows = []
    for patient in range(1, 41):
        for visit in range(patient % 3 + 1):
            name = f"{patient:08d}_{visit:03d}.png"
            rows.append((name, FINDINGS[(patient + visit) % 5], patient))
            Image.fromarray(rng.integers(0, 255, (300, 260), dtype=np.uint8)).save(tmp_path / name)
    df = pd.DataFrame(rows, columns=["Image Index", "Finding Labels", "Patient ID"])
    df.to_csv(tmp_path / "Data_Entry_2017.csv", index=False)
    is_test = df["Patient ID"] > 30
    (tmp_path / "train_val_list.txt").write_text("\n".join(df[~is_test]["Image Index"]))
    (tmp_path / "test_list.txt").write_text("\n".join(df[is_test]["Image Index"]))
    return tmp_path
