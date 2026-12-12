import numpy as np
import pytest
import torch
from torch import nn

from robustai.attacks.factory import generate_adversarial, perturbation_stats, resolve_params
from robustai.models.art_wrapper import make_art_classifier


def make_clf():
    torch.manual_seed(0)
    net = nn.Sequential(nn.Flatten(), nn.Linear(3 * 8 * 8, 10)).eval()
    return make_art_classifier(net, input_size=8, nb_classes=10)


def make_x(n=4):
    return np.random.RandomState(0).rand(n, 3, 8, 8).astype(np.float32)


def test_unknown_attack():
    with pytest.raises(ValueError):
        resolve_params("cw")


def test_invalid_eps():
    for bad in (0, -0.1, 2):
        with pytest.raises(ValueError):
            resolve_params("fgsm", {"eps": bad})


def test_unknown_param():
    with pytest.raises(ValueError):
        resolve_params("fgsm", {"banana": 1})


def test_fgsm_respects_eps_and_valid_pixels():
    x = make_x()
    adv = generate_adversarial(make_clf(), x, "fgsm", {"eps": 0.1})
    s = perturbation_stats(x, adv)
    assert adv.shape == x.shape
    assert s["linf"].max() <= 0.1 + 1e-5
    assert s["linf"].max() > 0
    assert adv.min() >= 0.0 and adv.max() <= 1.0


def test_pgd_respects_eps_and_valid_pixels():
    x = make_x()
    adv = generate_adversarial(make_clf(), x, "pgd", {"eps": 0.1, "eps_step": 0.05, "max_iter": 5})
    s = perturbation_stats(x, adv)
    assert s["linf"].max() <= 0.1 + 1e-5
    assert adv.min() >= 0.0 and adv.max() <= 1.0


def test_deepfool_valid_output():
    x = make_x(2)
    adv = generate_adversarial(make_clf(), x, "deepfool", {"max_iter": 20})
    assert adv.shape == x.shape
    assert adv.min() >= 0.0 and adv.max() <= 1.0
    assert perturbation_stats(x, adv)["l2"].max() > 0


def test_perturbation_stats_hand_computed():
    x = np.zeros((1, 3, 2, 2), dtype=np.float32)
    adv = x.copy()
    adv[0, 0, 0, 0] = 0.3
    adv[0, 1, 1, 1] = -0.4
    s = perturbation_stats(x, adv)
    assert s["linf"][0] == pytest.approx(0.4)
    assert s["l2"][0] == pytest.approx(0.5)
    assert s["l0"][0] == pytest.approx(2 / 12)


def test_rejects_out_of_range_input():
    with pytest.raises(ValueError):
        generate_adversarial(make_clf(), make_x() * 5, "fgsm")