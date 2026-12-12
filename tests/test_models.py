import numpy as np
import pytest
import torch
from torch import nn
from robustai.models.art_wrapper import make_art_classifier
from robustai.models.loader import NormalizedModel
from robustai.models.registry import MODEL_REGISTRY, get_spec
from robustai.services.inference_service import predict_top_k


def tiny_net(n=10):
    return nn.Sequential(nn.Flatten(), nn.Linear(3 * 8 * 8, n))


def test_registry_has_required_models():
    assert set(MODEL_REGISTRY) == {"resnet50", "mobilenet_v2", "efficientnet_b0"}


def test_unknown_model_raises():
    with pytest.raises(ValueError):
        get_spec("vgg16")


def test_normalization_inside_model():
    torch.manual_seed(0)
    base = tiny_net()
    mean, std = [0.5, 0.4, 0.3], [0.2, 0.3, 0.4]
    wrapped = NormalizedModel(base, mean, std)
    x = torch.rand(2, 3, 8, 8)
    expected = base((x - torch.tensor(mean).view(1, 3, 1, 1)) / torch.tensor(std).view(1, 3, 1, 1))
    assert torch.allclose(wrapped(x), expected, atol=1e-6)


def test_art_classifier_shape_and_clip():
    clf = make_art_classifier(tiny_net(), input_size=8, nb_classes=10)
    out = clf.predict(np.random.rand(4, 3, 8, 8).astype(np.float32))
    assert out.shape == (4, 10)
    assert clf.clip_values[0] == 0.0 and clf.clip_values[1] == 1.0


def test_predict_top_k_sorted():
    cats = [f"c{i}" for i in range(10)]
    preds = predict_top_k(tiny_net().eval(), torch.rand(1, 3, 8, 8), cats, k=3)
    confs = [p.confidence for p in preds]
    assert len(preds) == 3 and confs == sorted(confs, reverse=True)


def test_predict_rejects_batches():
    with pytest.raises(ValueError):
        predict_top_k(tiny_net(), torch.rand(2, 3, 8, 8), ["a"] * 10)