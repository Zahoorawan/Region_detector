"""Image transforms.

Real photos online are almost always JPEG-compressed and resized, while many fake
images in research datasets are clean PNGs. A detector can "cheat" by learning
"JPEG = real". These augmentations apply the same compression, resizing and blur to
both classes so the model has to learn the generator's traces instead, and so it
keeps working on images shared through social media.
"""

from __future__ import annotations

import io
import random

from PIL import Image, ImageFilter
from torchvision import transforms as T

from .config import CLIP_MEAN, CLIP_STD, IMAGE_SIZE


def jpeg_compress(img: Image.Image, quality: int) -> Image.Image:
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="JPEG", quality=int(quality))
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def resize_short_side(img: Image.Image, size: int) -> Image.Image:
    w, h = img.size
    if min(w, h) == size:
        return img
    scale = size / min(w, h)
    return img.resize((max(1, round(w * scale)), max(1, round(h * scale))), Image.BICUBIC)


class RandomDegrade:
    """Randomly blur, rescale and JPEG-compress an image, like a social-media upload."""

    def __init__(self, p_jpeg=0.5, jpeg_range=(60, 100), p_blur=0.1,
                 blur_range=(0.1, 1.5), p_rescale=0.3, rescale_range=(0.5, 1.5)):
        self.p_jpeg, self.jpeg_range = p_jpeg, jpeg_range
        self.p_blur, self.blur_range = p_blur, blur_range
        self.p_rescale, self.rescale_range = p_rescale, rescale_range

    def __call__(self, img: Image.Image) -> Image.Image:
        img = img.convert("RGB")
        if random.random() < self.p_blur:
            img = img.filter(ImageFilter.GaussianBlur(random.uniform(*self.blur_range)))
        if random.random() < self.p_rescale:
            s = random.uniform(*self.rescale_range)
            w, h = img.size
            img = img.resize((max(IMAGE_SIZE, int(w * s)), max(IMAGE_SIZE, int(h * s))),
                             Image.BICUBIC)
        if random.random() < self.p_jpeg:
            img = jpeg_compress(img, random.randint(*self.jpeg_range))
        return img


class ToRGB:
    """Picklable (unlike a lambda), so data loading works with worker processes on
    Windows and macOS."""

    def __call__(self, img):
        return img.convert("RGB")


class JpegCompress:
    def __init__(self, quality: int):
        self.quality = quality

    def __call__(self, img):
        return jpeg_compress(img, self.quality)


class HalfSize:
    def __call__(self, img):
        img = img.convert("RGB")
        return img.resize((max(1, img.width // 2), max(1, img.height // 2)), Image.BICUBIC)


class ResizeShortSide:
    def __init__(self, size: int):
        self.size = size

    def __call__(self, img):
        return resize_short_side(img, self.size)


class RandomResizeShortSide:
    """Resize the short side to a random length, so crops cover different scales."""

    def __init__(self, low: int, high: int):
        self.low, self.high = low, high

    def __call__(self, img):
        return resize_short_side(img, random.randint(self.low, self.high))


def _normalize():
    return T.Compose([T.ToTensor(), T.Normalize(CLIP_MEAN, CLIP_STD)])


def train_transform(degrade: bool = True):
    steps = [ToRGB()]
    if degrade:
        steps.append(RandomDegrade())
    steps += [
        RandomResizeShortSide(IMAGE_SIZE, 2 * IMAGE_SIZE),
        T.RandomCrop(IMAGE_SIZE),
        T.RandomHorizontalFlip(),
        _normalize(),
    ]
    return T.Compose(steps)


def eval_transform():
    return T.Compose([
        ToRGB(),
        ResizeShortSide(256),
        T.CenterCrop(IMAGE_SIZE),
        _normalize(),
    ])


def multi_crop_tensors(img: Image.Image):
    """Five crops (corners and centre) for a steadier prediction on one image."""
    img = resize_short_side(img.convert("RGB"), 256)
    crops = T.FiveCrop(IMAGE_SIZE)(img)
    norm = _normalize()
    import torch
    return torch.stack([norm(c) for c in crops])
