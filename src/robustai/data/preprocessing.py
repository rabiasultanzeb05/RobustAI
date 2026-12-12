from pathlib import Path
import torch
from PIL import Image, UnidentifiedImageError
from torchvision import transforms


def build_transform(resize_size, crop_size, interpolation):
    return transforms.Compose([
        transforms.Resize(resize_size, interpolation=interpolation),
        transforms.CenterCrop(crop_size),
        transforms.ToTensor(),
    ])


def load_image_tensor(path, transform) -> torch.Tensor:
    path = Path(path)
    if not path.is_file():
        raise ValueError(f"File not found: {path}")
    try:
        with Image.open(path) as img:
            img = img.convert("RGB")
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError(f"Not a valid image: {path}") from exc
    return transform(img).unsqueeze(0)