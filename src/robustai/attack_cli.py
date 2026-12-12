import argparse

import numpy as np
from PIL import Image

from robustai.attacks.factory import ATTACKS, generate_adversarial, perturbation_stats
from robustai.config import OUTPUTS_DIR
from robustai.data.preprocessing import build_transform, load_image_tensor
from robustai.models.art_wrapper import make_art_classifier
from robustai.models.loader import load_model
from robustai.models.registry import MODEL_REGISTRY


def softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def to_pil(a):
    return Image.fromarray((np.clip(a.transpose(1, 2, 0), 0, 1) * 255).round().astype(np.uint8))


def main() -> None:
    p = argparse.ArgumentParser(description="Attack one image")
    p.add_argument("--image", required=True)
    p.add_argument("--model", default="resnet50", choices=sorted(MODEL_REGISTRY))
    p.add_argument("--attack", default="fgsm", choices=sorted(ATTACKS))
    p.add_argument("--eps", type=float, default=8, help="epsilon in /255 units (8 means 8/255)")
    p.add_argument("--max-iter", type=int, default=10)
    a = p.parse_args()

    e = a.eps / 255
    if a.attack == "fgsm":
        params = {"eps": e}
    elif a.attack == "pgd":
        params = {"eps": e, "eps_step": e / 4, "max_iter": a.max_iter}
    else:
        params = {}

    lm = load_model(a.model)
    tf = build_transform(lm.resize_size, lm.crop_size, lm.interpolation)
    x = load_image_tensor(a.image, tf).numpy().astype(np.float32)
    clf = make_art_classifier(lm.model, input_size=lm.crop_size, device=lm.device)

    p0 = softmax(clf.predict(x))
    x_adv = generate_adversarial(clf, x, a.attack, params)
    p1 = softmax(clf.predict(x_adv))
    c0, c1 = int(p0.argmax()), int(p1.argmax())
    s = perturbation_stats(x, x_adv)

    print(f"Model: {lm.display_name} | attack: {ATTACKS[a.attack]['label']} | params: {params}")
    print(f"Original   : {lm.categories[c0]} ({p0[0, c0]:.2%})")
    print(f"Adversarial: {lm.categories[c1]} ({p1[0, c1]:.2%})")
    print(f"Prediction changed: {c0 != c1}")
    print(f"L-inf: {s['linf'][0] * 255:.2f}/255 | L2: {s['l2'][0]:.4f} | pixels changed: {s['l0'][0]:.1%}")

    d = x_adv[0] - x[0]
    m = float(np.abs(d).max())
    diff = np.clip(0.5 + d / (2 * m), 0, 1) if m > 0 else np.full_like(d, 0.5)
    panel = Image.new("RGB", (lm.crop_size * 3, lm.crop_size))
    for i, arr in enumerate([x[0], x_adv[0], diff]):
        panel.paste(to_pil(arr), (i * lm.crop_size, 0))
    OUTPUTS_DIR.mkdir(exist_ok=True)
    out = OUTPUTS_DIR / f"{a.attack}_result.png"
    panel.save(out)
    print(f"Saved side-by-side image (original | adversarial | amplified difference): {out}")


if __name__ == "__main__":
    main()