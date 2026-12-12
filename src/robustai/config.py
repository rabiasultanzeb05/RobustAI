from pathlib import Path
import torch

PROJECT_ROOT = Path(__file__).resolve().parents[2]
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
DEFAULT_SEED = 42


def get_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")