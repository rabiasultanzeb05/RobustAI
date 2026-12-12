"""Builds a small labelled subset (images + labels.csv) from Imagenette."""
import argparse
import csv
import random
import shutil
from pathlib import Path

from robustai.data.imagenet_labels import IMAGENETTE_WNID_TO_INDEX


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--src", required=True, help="Imagenette 'val' folder")
    p.add_argument("--out", required=True)
    p.add_argument("--per-class", type=int, default=5)
    p.add_argument("--seed", type=int, default=42)
    a = p.parse_args()

    src, out = Path(a.src), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for wnid, idx in sorted(IMAGENETTE_WNID_TO_INDEX.items()):
        cdir = src / wnid
        if not cdir.is_dir():
            raise SystemExit(f"Class folder not found: {cdir}")
        files = sorted(f for f in cdir.iterdir() if f.suffix.lower() in {".jpg", ".jpeg", ".png"})
        for f in sorted(random.Random(a.seed).sample(files, min(a.per_class, len(files)))):
            shutil.copy2(f, out / f.name)
            rows.append((f.name, idx))

    with open(out / "labels.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["filename", "label"])
        w.writerows(rows)
    print(f"Wrote {len(rows)} images + labels.csv to {out}")


if __name__ == "__main__":
    main()