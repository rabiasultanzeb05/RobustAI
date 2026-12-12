from dataclasses import dataclass
from typing import List
import torch


@dataclass
class Prediction:
    class_index: int
    label: str
    confidence: float


@torch.no_grad()
def predict_top_k(model, x, categories: List[str], k: int = 5, device=None) -> List[Prediction]:
    if x.ndim != 4 or x.shape[0] != 1:
        raise ValueError(f"Expected shape (1, 3, H, W), got {tuple(x.shape)}")
    if device is not None:
        x = x.to(device)
    probs = torch.softmax(model(x), dim=1)[0]
    conf, idx = probs.topk(min(k, probs.numel()))
    return [Prediction(int(i), categories[int(i)] if int(i) < len(categories) else str(int(i)), float(c))
            for c, i in zip(conf, idx)]