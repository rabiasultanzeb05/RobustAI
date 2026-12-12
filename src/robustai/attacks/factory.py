import numpy as np
import torch
from art.attacks.evasion import DeepFool, FastGradientMethod, ProjectedGradientDescent

ATTACKS = {
    "fgsm": {"label": "FGSM", "defaults": {"eps": 8 / 255}},
    "pgd": {"label": "PGD", "defaults": {"eps": 8 / 255, "eps_step": 2 / 255,
                                          "max_iter": 10, "random_start": True}},
    "deepfool": {"label": "DeepFool", "defaults": {"max_iter": 50, "overshoot": 0.02}},
}


def resolve_params(name: str, params=None) -> dict:
    """Merge user params with defaults and validate them."""
    if name not in ATTACKS:
        raise ValueError(f"Unknown attack '{name}'. Available: {sorted(ATTACKS)}")
    merged = dict(ATTACKS[name]["defaults"])
    for key, value in (params or {}).items():
        if key not in merged:
            raise ValueError(f"Unknown parameter '{key}' for {name}. Allowed: {sorted(merged)}")
        merged[key] = value
    for key in ("eps", "eps_step", "overshoot"):
        if key in merged and not (0 < merged[key] <= 1):
            raise ValueError(f"{key} must be in (0, 1], got {merged[key]}")
    if "max_iter" in merged and not (1 <= int(merged["max_iter"]) <= 500):
        raise ValueError("max_iter must be between 1 and 500")
    if name == "pgd" and merged["eps_step"] > merged["eps"]:
        raise ValueError("eps_step must not be larger than eps")
    return merged


def build_attack(name: str, classifier, params=None, batch_size: int = 8):
    p = resolve_params(name, params)
    if name == "fgsm":
        return FastGradientMethod(classifier, norm=np.inf, eps=p["eps"], targeted=False,
                                  batch_size=batch_size)
    if name == "pgd":
        return ProjectedGradientDescent(classifier, norm=np.inf, eps=p["eps"],
                                        eps_step=p["eps_step"], max_iter=int(p["max_iter"]),
                                        targeted=False,
                                        num_random_init=1 if p["random_start"] else 0,
                                        batch_size=batch_size, verbose=False)
    return DeepFool(classifier, max_iter=int(p["max_iter"]), epsilon=p["overshoot"],
                    nb_grads=min(10, classifier.nb_classes), batch_size=batch_size, verbose=False)


def generate_adversarial(classifier, x: np.ndarray, name: str, params=None,
                         batch_size: int = 8, seed: int = 42) -> np.ndarray:
    """x: float32 array (N, 3, H, W) with values in [0, 1]. Returns adversarial images."""
    if not isinstance(x, np.ndarray) or x.ndim != 4:
        raise ValueError("x must be a numpy array of shape (N, 3, H, W)")
    if x.min() < 0.0 or x.max() > 1.0:
        raise ValueError("x must have pixel values in [0, 1]")
    np.random.seed(seed)
    torch.manual_seed(seed)
    attack = build_attack(name, classifier, params, batch_size)
    return attack.generate(x=x.astype(np.float32))


def perturbation_stats(x: np.ndarray, x_adv: np.ndarray) -> dict:
    """Per-image size of the change: L-inf (largest pixel change), L2, L0 (fraction changed)."""
    d = (x_adv - x).reshape(len(x), -1)
    return {"linf": np.abs(d).max(axis=1),
            "l2": np.linalg.norm(d, axis=1),
            "l0": (np.abs(d) > 1e-8).mean(axis=1)}