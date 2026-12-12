from dataclasses import dataclass
from typing import List
import torch
from torch import nn
from robustai.config import get_device
from robustai.models.registry import get_spec


class NormalizedModel(nn.Module):
    """Mean/std normalisation INSIDE the model, so attacks work in [0,1] pixel space."""

    def __init__(self, model: nn.Module, mean, std):
        super().__init__()
        self.model = model
        self.register_buffer("mean", torch.tensor(mean, dtype=torch.float32).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(std, dtype=torch.float32).view(1, 3, 1, 1))

    def forward(self, x):
        return self.model((x - self.mean) / self.std)


@dataclass
class LoadedModel:
    key: str
    display_name: str
    model: NormalizedModel
    categories: List[str]
    resize_size: int
    crop_size: int
    interpolation: object
    device: torch.device


def load_model(key: str, device: torch.device | None = None) -> LoadedModel:
    spec = get_spec(key)
    device = device or get_device()
    base = spec.builder(weights=spec.weights)
    tf = spec.weights.transforms()
    model = NormalizedModel(base, tf.mean, tf.std).to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return LoadedModel(spec.key, spec.display_name, model,
                       list(spec.weights.meta["categories"]),
                       tf.resize_size[0], tf.crop_size[0], tf.interpolation, device)