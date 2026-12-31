"""Load the YAML config and resolve paths relative to the project folder."""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = PROJECT_ROOT / "configs" / "default.yaml"
# The model the app, the API and predict use: trained and tuned for ID cards as well as photos.
CARD_CHECKPOINT = "checkpoints/cards_v2/calibrated/new_ep3.pt"


def _merge(base: dict, extra: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (extra or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = v
    return out


def load_config(path: str | Path | None = None, overrides: dict | None = None) -> dict[str, Any]:
    """Read configs/default.yaml, then merge an optional second YAML and overrides on top."""
    with open(DEFAULT_CONFIG, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    if path and Path(path).resolve() != DEFAULT_CONFIG:
        with open(path, encoding="utf-8") as f:
            cfg = _merge(cfg, yaml.safe_load(f) or {})
    if overrides:
        cfg = _merge(cfg, overrides)
    return cfg


def resolve(p: str | Path) -> Path:
    """Paths in the config are relative to the project folder unless absolute."""
    p = Path(p)
    return p if p.is_absolute() else PROJECT_ROOT / p


def default_checkpoint(checkpoints_dir: str | Path = "checkpoints") -> Path:
    """The ID card model when it is there, else best.pt. A run with its own checkpoints folder
    (e.g. smoke mode) always gets that folder's best.pt."""
    folder, card = resolve(checkpoints_dir), resolve(CARD_CHECKPOINT)
    if folder == resolve("checkpoints") and card.exists():
        return card
    return folder / "best.pt"


def set_by_dots(cfg: dict, key: str, value: Any) -> None:
    """set_by_dots(cfg, 'train.epochs', 3) - used for --set key=value on the command line."""
    node = cfg
    parts = key.split(".")
    for part in parts[:-1]:
        node = node.setdefault(part, {})
    node[parts[-1]] = yaml.safe_load(str(value))


def amp_dtype_for(device: str):
    """Mixed precision type: bfloat16 on GPUs with native support (RTX 30xx and newer),
    float16 on Volta/Turing (tensor cores), and None = float32 on CPU and on older GPUs such as
    Pascal (e.g. Quadro P2000), which have no fast float16 maths and where float16 led to NaN."""
    import torch
    if not device.startswith("cuda") or not torch.cuda.is_available():
        return None
    major, _ = torch.cuda.get_device_capability()
    if major >= 8:
        return torch.bfloat16
    return torch.float16 if major >= 7 else None


def gpu_memory_gb() -> float | None:
    try:
        import torch
        if torch.cuda.is_available():
            return torch.cuda.get_device_properties(0).total_memory / 2**30
    except Exception:  # pragma: no cover
        pass
    return None
