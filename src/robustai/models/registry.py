from dataclasses import dataclass
from typing import Any, Callable
from torchvision import models


@dataclass(frozen=True)
class ModelSpec:
    key: str
    display_name: str
    builder: Callable[..., Any]
    weights: Any


MODEL_REGISTRY = {
    "resnet50": ModelSpec("resnet50", "ResNet-50", models.resnet50,
                          models.ResNet50_Weights.IMAGENET1K_V1),
    "mobilenet_v2": ModelSpec("mobilenet_v2", "MobileNetV2", models.mobilenet_v2,
                              models.MobileNet_V2_Weights.IMAGENET1K_V1),
    "efficientnet_b0": ModelSpec("efficientnet_b0", "EfficientNet-B0", models.efficientnet_b0,
                                 models.EfficientNet_B0_Weights.IMAGENET1K_V1),
}


def get_spec(key: str) -> ModelSpec:
    if key not in MODEL_REGISTRY:
        raise ValueError(f"Unknown model '{key}'. Available: {sorted(MODEL_REGISTRY)}")
    return MODEL_REGISTRY[key]
