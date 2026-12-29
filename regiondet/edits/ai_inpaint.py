"""Pluggable AI inpainting backends.

LICENCE WARNING (checked Dec 29, 2026; this is not legal advice):
  * sdxl_inpaint  - diffusers/stable-diffusion-xl-1.0-inpainting-0.1, CreativeML Open RAIL++-M.
                    Its model card says it is intended for research purposes only.
  * flux_fill     - black-forest-labs/FLUX.1-Fill-dev, FLUX.1 [dev] Non-Commercial License.
  Neither is cleared here for a product you sell. Before selling, choose an editor whose
  terms you (and a lawyer) have checked allow commercial use and training on its outputs,
  add it as a new backend below, and set ai_inpaint.commercial_use_cleared: true only then.

Every backend is composited back into the original photo through the (dilated) mask,
because diffusion pipelines re-encode the whole picture and would otherwise change pixels
outside the region, which would make the label wrong.
"""
from __future__ import annotations

import random
from typing import Callable

import numpy as np
from PIL import Image

from .base import Edit, EditResult, composite, true_change_mask
from .regions import dilate, feather, random_region

DEFAULT_PROMPTS = [
    "a natural continuation of the background", "a person", "a car", "a dog", "a plant in a pot",
    "a building", "a bag", "a bottle on a table", "a bicycle", "grass", "a wooden fence",
    "a road sign", "a smiling face", "a laptop", "clouds", "a chair",
]

BACKEND_LICENCES = {
    "sdxl_inpaint": "CreativeML Open RAIL++-M; model card: research purposes only",
    "flux_fill": "FLUX.1 [dev] Non-Commercial License",
    "opencv": "Apache 2.0 (OpenCV), our own code",
}


class _Diffusers:
    """Lazy-loads a diffusers inpainting pipeline on the GPU (needs `pip install diffusers accelerate`)."""

    def __init__(self, model_id: str, kind: str, device: str | None, steps: int, guidance: float, size: int,
                 cpu_offload: bool = False):
        import torch
        try:
            import diffusers
        except ImportError as e:  # pragma: no cover
            raise ImportError("AI inpainting needs: pip install diffusers accelerate") from e
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        dtype = torch.float16 if self.device == "cuda" else torch.float32
        if kind == "flux_fill":
            self.pipe = diffusers.FluxFillPipeline.from_pretrained(model_id, torch_dtype=dtype)
        else:
            self.pipe = diffusers.AutoPipelineForInpainting.from_pretrained(model_id, torch_dtype=dtype)
        if cpu_offload and self.device == "cuda":
            self.pipe.enable_model_cpu_offload()  # less GPU memory, a bit slower
        else:
            self.pipe = self.pipe.to(self.device)
        self.pipe.set_progress_bar_config(disable=True)
        self.steps, self.guidance, self.size = steps, guidance, size

    def __call__(self, image: np.ndarray, mask: np.ndarray, prompt: str, seed: int) -> np.ndarray:
        import torch
        h, w = image.shape[:2]
        s = self.size
        img = Image.fromarray(image).resize((s, s), Image.BICUBIC)
        msk = Image.fromarray((mask * 255).astype(np.uint8)).resize((s, s), Image.NEAREST)
        g = torch.Generator(device=self.device).manual_seed(seed)
        out = self.pipe(prompt=prompt, image=img, mask_image=msk, num_inference_steps=self.steps,
                        guidance_scale=self.guidance, generator=g, height=s, width=s).images[0]
        return np.array(out.convert("RGB").resize((w, h), Image.BICUBIC))


def _opencv_backend(image, mask, prompt, seed):
    """Stand-in 'AI' backend for tests and machines without a GPU: OpenCV inpainting."""
    import cv2
    bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    out = cv2.inpaint(bgr, (mask * 255).astype(np.uint8), 5, cv2.INPAINT_TELEA)
    return cv2.cvtColor(out, cv2.COLOR_BGR2RGB)


def build_backend(cfg: dict) -> Callable | None:
    name = cfg.get("backend", "none")
    if name in (None, "none"):
        return None
    if name == "opencv":
        return _opencv_backend
    if name in ("sdxl_inpaint", "flux_fill"):
        return _Diffusers(cfg["model_id"], name, cfg.get("device"), int(cfg.get("steps", 25)),
                          float(cfg.get("guidance", 7.0)), int(cfg.get("size", 1024)), bool(cfg.get("cpu_offload", False)))
    raise ValueError(f"unknown ai_inpaint backend: {name}")


class AIInpaint(Edit):
    name = "ai_inpaint"
    license_free = False

    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.backend_name = cfg.get("backend", "none")
        self._backend = None
        self.prompts = cfg.get("prompts") or DEFAULT_PROMPTS

    @property
    def backend(self):
        if self._backend is None:
            self._backend = build_backend(self.cfg)
        return self._backend

    def run_on_region(self, image: np.ndarray, region: np.ndarray, rng: random.Random,
                      prompt: str | None = None) -> EditResult:
        if self.backend is None:
            raise RuntimeError("ai_inpaint backend is 'none'")
        prompt = prompt or rng.choice(self.prompts)
        grow = dilate(region, int(self.cfg.get("mask_dilate", 4)))
        gen = self.backend(image, grow, prompt, rng.randrange(2**31))
        soft = feather(grow, 2)
        out = composite(image, gen, soft)
        return EditResult(out, true_change_mask(image, out, soft > 0), self.name,
                          {"backend": self.backend_name, "prompt": prompt,
                           "backend_licence": BACKEND_LICENCES.get(self.backend_name, "unknown")})

    def __call__(self, image, rng, **ctx):
        h, w = image.shape[:2]
        return self.run_on_region(image, random_region(h, w, rng, 0.01, 0.2), rng)
