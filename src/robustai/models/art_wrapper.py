import torch
from torch import nn
from art.estimators.classification import PyTorchClassifier


def make_art_classifier(model: nn.Module, input_size: int = 224,
                        nb_classes: int = 1000, device: torch.device | None = None):
    use_gpu = device is not None and device.type == "cuda"
    return PyTorchClassifier(
        model=model,
        loss=nn.CrossEntropyLoss(),
        input_shape=(3, input_size, input_size),
        nb_classes=nb_classes,
        clip_values=(0.0, 1.0),
        device_type="gpu" if use_gpu else "cpu",
    )