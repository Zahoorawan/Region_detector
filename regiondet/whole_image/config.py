"""Shared settings: data sources, default backbone and held-out generators."""

from __future__ import annotations

from dataclasses import dataclass, field

# Pretrained backbone. ViT-L/14 is the encoder used by UnivFD (Ojha et al., CVPR 2023),
# which showed that frozen CLIP features generalize well to unseen generators.
DEFAULT_BACKBONE = "openai/clip-vit-large-patch14"

# CLIP's own normalization values.
CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)

IMAGE_SIZE = 224

# Generators kept OUT of training, so the evaluation can report how the detector does
# on generators it has never seen. Names are matched case-insensitively against the
# dataset's generator column.
# OpenFake's own test split already uses newer generators than its train split
# (e.g. GPT-image-1.5/2, Midjourney 7, Nano Banana Pro, Sora 2, Veo 3), so every OpenFake
# test generator is unseen anyway. From Tiny-GenImage we also hold out:
DEFAULT_HOLDOUT = [
    "Midjourney",  # Midjourney v5
    "BigGAN",      # a GAN, very different from diffusion models
]


@dataclass
class Source:
    """How to read one Hugging Face dataset."""

    repo: str
    config: str | None
    image_col: str
    label_col: str
    generator_col: str
    # Value(s) in label_col that mean "real". Everything else is "fake".
    real_values: tuple = ("real", 0)
    # Folder inside the repo that holds this config's parquet shards, if known.
    shard_dir: str | None = None
    # Stream (for huge datasets) or download fully (for small ones).
    streaming: bool = True
    license: str = ""
    notes: str = ""
    extra: dict = field(default_factory=dict)


SOURCES: dict[str, Source] = {
    # Modern, large and diverse: GPT-image, Midjourney 6/7, Imagen 3/4, Flux 1/2,
    # SD 1.x-3.5, Ideogram, Recraft, Qwen-Image, HiDream, video-model frames and more.
    # Real images come from LAION, Pexels, DOCCI and ImageNet.
    "openfake": Source(
        repo="ComplexDataLab/OpenFake",
        config="core",
        image_col="image",
        label_col="label",
        generator_col="model",
        real_values=("real",),
        shard_dir="core",
        streaming=True,
        license="CC-BY-NC-4.0 (non-commercial)",
        notes="About 3.4 TB, so we stream and sample a slice of it.",
    ),
    # Social-media images from Reddit: a hard, in-the-wild test set (test split only).
    "openfake-reddit": Source(
        repo="ComplexDataLab/OpenFake",
        config="reddit",
        image_col="image",
        label_col="label",
        generator_col="model",
        real_values=("real",),
        shard_dir="reddit",
        streaming=True,
        license="CC-BY-NC-4.0; images remain subject to Reddit terms",
    ),
    # A 35k-image slice of the GenImage benchmark: ADM, BigGAN, GLIDE, Midjourney (v5),
    # SD 1.4/1.5, VQDM and Wukong, with ImageNet real images.
    "tiny-genimage": Source(
        repo="TheKernel01/Tiny-GenImage",
        config=None,
        image_col="image",
        label_col="label",
        generator_col="generator",
        real_values=(0,),
        streaming=False,
        license="CC-BY-NC-SA-4.0 (non-commercial)",
        notes="Splits: train (28k) and validation (7k). About 8 GB.",
    ),
}

LABEL_REAL = 0
LABEL_FAKE = 1
CLASS_NAMES = {LABEL_REAL: "Real", LABEL_FAKE: "AI-generated"}
