import argparse
import csv

import numpy as np

from robustai.attacks.factory import ATTACKS, generate_adversarial
from robustai.config import OUTPUTS_DIR
from robustai.data.dataset import load_labelled_dataset
from robustai.data.preprocessing import build_transform
from robustai.models.art_wrapper import make_art_classifier
from robustai.models.loader import load_model
from robustai.models.registry import MODEL_REGISTRY


def main() -> None:
    p = argparse.ArgumentParser(description="Compare models under one attack")
    p.add_argument("--data", default="data/imagenette_subset")
    p.add_argument("--attack", default="fgsm", choices=sorted(ATTACKS))
    p.add_argument("--eps", type=float, default=8, help="in /255 units")
    p.add_argument("--max-iter", type=int, default=10)
    p.add_argument("--max-samples", type=int, default=20)
    a = p.parse_args()

    e = a.eps / 255
    if a.attack == "fgsm":
        params = {"eps": e}
    elif a.attack == "pgd":
        params = {"eps": e, "eps_step": e / 4, "max_iter": a.max_iter}
    else:
        params = {}

    rows = []
    for key in sorted(MODEL_REGISTRY):
        lm = load_model(key)
        tf = build_transform(lm.resize_size, lm.crop_size, lm.interpolation)
        ds = load_labelled_dataset(a.data, tf, lm.categories, max_samples=a.max_samples)
        x, y = ds.images.numpy(), ds.labels.numpy()
        clf = make_art_classifier(lm.model, input_size=lm.crop_size, device=lm.device)

        pred0 = clf.predict(x, batch_size=8).argmax(1)
        x_adv = generate_adversarial(clf, x, a.attack, params)
        pred1 = clf.predict(x_adv, batch_size=8).argmax(1)

        correct = pred0 == y
        clean_acc = correct.mean()
        robust_acc = (pred1 == y).mean()
        asr = (pred1[correct] != y[correct]).mean() if correct.any() else float("nan")
        rows.append([lm.display_name, len(y), clean_acc, robust_acc, asr])
        print(f"done: {lm.display_name}")

    print(f"\nAttack: {a.attack} | params: {params} | images: {rows[0][1]}")
    print(f"{'Model':<16}{'Clean acc':>11}{'Robust acc':>12}{'Attack success':>16}")
    for name, n, c, r, s in rows:
        print(f"{name:<16}{c:>11.1%}{r:>12.1%}{s:>16.1%}")

    OUTPUTS_DIR.mkdir(exist_ok=True)
    out = OUTPUTS_DIR / f"compare_{a.attack}.csv"
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["model", "n_images", "clean_accuracy", "robust_accuracy", "attack_success_rate"])
        w.writerows(rows)
    print(f"Saved: {out}")


if __name__ == "__main__":
    main()