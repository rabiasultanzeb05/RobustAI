import csv
import hashlib
import random
from dataclasses import dataclass
from pathlib import Path
from typing import List

import torch

from robustai.data.imagenet_labels import resolve_label
from robustai.data.preprocessing import load_image_tensor
from robustai.data.validation import validate_image_file


@dataclass
class LabelledDataset:
    images: torch.Tensor   # (N, 3, H, W) in [0, 1]
    labels: torch.Tensor   # (N,) ImageNet class indices
    filenames: List[str]
    fingerprint: str       # hash of filenames + labels, stored with experiments


def load_labelled_dataset(folder, transform, categories, max_samples=None, seed=42) -> LabelledDataset:
    folder = Path(folder)
    csv_path = folder / "labels.csv"
    if not csv_path.is_file():
        raise ValueError(f"labels.csv not found in {folder}")
    if max_samples is not None and max_samples <= 0:
        raise ValueError("max_samples must be positive")

    with open(csv_path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        if not reader.fieldnames or not {"filename", "label"} <= set(reader.fieldnames):
            raise ValueError("labels.csv needs columns: filename,label")
        rows = sorted((r["filename"].strip(), r["label"].strip()) for r in reader)
    if not rows:
        raise ValueError("labels.csv is empty")

    if max_samples is not None and max_samples < len(rows):
        rows = sorted(random.Random(seed).sample(rows, max_samples))

    tensors, labels, names = [], [], []
    for fname, label in rows:
        if Path(fname).name != fname:
            raise ValueError(f"Invalid filename in labels.csv: {fname}")
        path = folder / fname
        validate_image_file(path)
        labels.append(resolve_label(label, categories))
        tensors.append(load_image_tensor(path, transform))
        names.append(fname)

    digest = hashlib.sha256("\n".join(f"{n}:{l}" for n, l in zip(names, labels)).encode()).hexdigest()
    return LabelledDataset(torch.cat(tensors), torch.tensor(labels, dtype=torch.long), names, digest)


if __name__ == "__main__":  # quick real-data check
    import sys
    from robustai.data.preprocessing import build_transform
    from robustai.models.loader import load_model

    lm = load_model("resnet50")
    tf = build_transform(lm.resize_size, lm.crop_size, lm.interpolation)
    ds = load_labelled_dataset(sys.argv[1], tf, lm.categories)
    print(f"Loaded {len(ds.labels)} images, tensor shape {tuple(ds.images.shape)}, fingerprint {ds.fingerprint[:12]}")