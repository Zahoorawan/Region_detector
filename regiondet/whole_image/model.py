"""The detector: a pretrained CLIP vision encoder plus a small real/fake head."""

from __future__ import annotations

import json
from pathlib import Path

import torch
import torch.nn as nn

from .config import DEFAULT_BACKBONE


def load_clip_vision(backbone: str = DEFAULT_BACKBONE, config=None):
    """Load CLIP's vision tower. Pass a CLIPVisionConfig to build a random tiny model
    (used by the offline tests)."""
    from transformers import CLIPVisionConfig, CLIPVisionModel
    from transformers.utils import logging as hf_logging
    hf_logging.set_verbosity_error()  # hides the harmless "text_model weights unused" table
    if config is None and backbone == "tiny-random":
        # Small random encoder for tests: no download needed.
        config = CLIPVisionConfig(hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                                  num_attention_heads=2, image_size=224, patch_size=32)
    if config is not None:
        return CLIPVisionModel(config)
    return CLIPVisionModel.from_pretrained(backbone)


class Detector(nn.Module):
    """CLIP vision encoder -> pooled CLS feature -> linear layer -> one logit.

    A positive logit means "AI-generated". `train_blocks` sets how many of the last
    transformer blocks are trainable (0 = frozen encoder, linear probe only).
    """

    def __init__(self, encoder: nn.Module, train_blocks: int = 0, dropout: float = 0.0):
        super().__init__()
        self.encoder = encoder
        dim = encoder.config.hidden_size
        self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(dim, 1))
        self.set_trainable(train_blocks)

    @property
    def feature_dim(self) -> int:
        return self.encoder.config.hidden_size

    @property
    def vision(self) -> nn.Module:
        # transformers 4.x nests the tower under `.vision_model`; 5.x does not.
        return getattr(self.encoder, "vision_model", self.encoder)

    def set_trainable(self, train_blocks: int) -> None:
        self.train_blocks = train_blocks
        for p in self.encoder.parameters():
            p.requires_grad = False
        if train_blocks > 0:
            layers = self.vision.encoder.layers
            for layer in layers[-train_blocks:]:
                for p in layer.parameters():
                    p.requires_grad = True
            for p in self.vision.post_layernorm.parameters():
                p.requires_grad = True

    def features(self, pixel_values: torch.Tensor) -> torch.Tensor:
        return self.encoder(pixel_values=pixel_values).pooler_output

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(pixel_values)).squeeze(-1)

    # ------------------------------------------------------------------ saving / loading

    def trainable_state_dict(self) -> dict:
        """Only the head and the fine-tuned blocks, so checkpoints stay small. The rest
        is the public CLIP weights, downloaded again when loading."""
        names = {n for n, p in self.named_parameters() if p.requires_grad}
        names |= {n for n, _ in self.head.named_parameters(prefix="head")}
        head_names = {n for n, _ in self.head.named_parameters(prefix="head")}
        # Encoder blocks in half precision to halve the file; the head stays float32.
        return {k: (v.detach().cpu().half() if k not in head_names and v.is_floating_point()
                    else v.detach().cpu())
                for k, v in self.state_dict().items() if k in names}

    def save(self, out_dir: str | Path, backbone: str, metrics: dict | None = None,
             extra: dict | None = None) -> None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        torch.save(self.trainable_state_dict(), out_dir / "detector.pt")
        info = {"backbone": backbone, "train_blocks": self.train_blocks,
                "feature_dim": self.feature_dim, "threshold": 0.5}
        info.update(extra or {})
        if metrics:
            info["metrics"] = metrics
        (out_dir / "detector.json").write_text(json.dumps(info, indent=2))


def load_detector(ckpt_dir: str | Path, device: str = "cpu", encoder: nn.Module | None = None):
    """Load a saved detector. Returns (model, info)."""
    ckpt_dir = Path(ckpt_dir)
    info = json.loads((ckpt_dir / "detector.json").read_text())
    if encoder is None:
        encoder = load_clip_vision(info["backbone"])
    model = Detector(encoder, train_blocks=info.get("train_blocks", 0))
    state = torch.load(ckpt_dir / "detector.pt", map_location="cpu", weights_only=True)
    state = {k: v.float() if v.is_floating_point() else v for k, v in state.items()}
    state = _match_key_layout(state, set(model.state_dict()))
    missing, unexpected = model.load_state_dict(state, strict=False)
    if unexpected:
        raise ValueError(f"Unexpected keys in checkpoint: {unexpected[:5]}")
    model.to(device).eval()
    return model, info


def _match_key_layout(state: dict, model_keys: set) -> dict:
    """Make checkpoints portable between transformers 4.x (`encoder.vision_model.*`)
    and 5.x (`encoder.*`)."""
    out = {}
    for k, v in state.items():
        if k not in model_keys:
            if k.startswith("encoder.vision_model."):
                alt = "encoder." + k[len("encoder.vision_model."):]
            elif k.startswith("encoder."):
                alt = "encoder.vision_model." + k[len("encoder."):]
            else:
                alt = k
            k = alt if alt in model_keys else k
        out[k] = v
    return out


def autocast(device: str):
    """Mixed precision: float16 on CUDA, bfloat16 on CPU (about 3x faster for CLIP)."""
    if device == "cuda":
        return torch.autocast("cuda", dtype=torch.float16)
    if device == "cpu":
        return torch.autocast("cpu", dtype=torch.bfloat16)
    return torch.autocast("cpu", enabled=False)


def pick_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"
