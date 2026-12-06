"""Bounding-box-safe image augmentation for Faster R-CNN training.

Input boxes use 0-based xyxy coordinates with exclusive right/bottom edges.
The returned image keeps its original canvas size. Scale is implemented as a
random resize followed by center crop/pad; boxes receive the same transform.
"""
from __future__ import annotations

import random
from typing import Sequence

import numpy as np
from PIL import Image, ImageEnhance


def augment_detector_sample(
    image: Image.Image,
    boxes: Sequence[Sequence[float]],
    *,
    rng: random.Random | None = None,
    flip_probability: float = 0.5,
    brightness_range: tuple[float, float] = (0.75, 1.25),
    contrast_range: tuple[float, float] = (0.75, 1.25),
    scale_range: tuple[float, float] = (0.8, 1.2),
) -> tuple[Image.Image, np.ndarray]:
    """Apply horizontal flip, brightness/contrast, and scale consistently.

    Empty boxes are supported. Degenerate boxes created by cropping are
    removed; the same boolean mask can be used for any per-box labels if the
    caller also requests indices (see ``augment_detector_sample_with_mask``).
    """
    out, transformed, _ = augment_detector_sample_with_mask(
        image, boxes, rng=rng, flip_probability=flip_probability,
        brightness_range=brightness_range, contrast_range=contrast_range,
        scale_range=scale_range,
    )
    return out, transformed


def augment_detector_sample_with_mask(
    image: Image.Image,
    boxes: Sequence[Sequence[float]],
    *,
    rng: random.Random | None = None,
    flip_probability: float = 0.5,
    brightness_range: tuple[float, float] = (0.75, 1.25),
    contrast_range: tuple[float, float] = (0.75, 1.25),
    scale_range: tuple[float, float] = (0.8, 1.2),
) -> tuple[Image.Image, np.ndarray, np.ndarray]:
    """Return augmented RGB image, clipped xyxy boxes, and retained row mask."""
    rng = rng or random.Random()
    image = image.convert("RGB")
    width, height = image.size
    b = np.asarray(boxes, dtype=np.float32).reshape((-1, 4)).copy()
    if not np.isfinite(b).all():
        raise ValueError("boxes must contain finite coordinates")
    if len(b) and ((b[:, 2] <= b[:, 0]).any() or (b[:, 3] <= b[:, 1]).any()):
        raise ValueError("boxes must have positive area")

    if rng.random() < flip_probability:
        image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        if len(b):
            old_left = b[:, 0].copy()
            b[:, 0] = width - b[:, 2]
            b[:, 2] = width - old_left

    image = ImageEnhance.Brightness(image).enhance(rng.uniform(*brightness_range))
    image = ImageEnhance.Contrast(image).enhance(rng.uniform(*contrast_range))

    scale = rng.uniform(*scale_range)
    scaled_w = max(1, int(round(width * scale)))
    scaled_h = max(1, int(round(height * scale)))
    resized = image.resize((scaled_w, scaled_h), Image.Resampling.BILINEAR)
    canvas = Image.new("RGB", (width, height), (114, 114, 114))
    # Center crop when enlarged and center pad when reduced.
    src_left = max(0, (scaled_w - width) // 2)
    src_top = max(0, (scaled_h - height) // 2)
    dst_left = max(0, (width - scaled_w) // 2)
    dst_top = max(0, (height - scaled_h) // 2)
    copy_w = min(width, scaled_w)
    copy_h = min(height, scaled_h)
    canvas.paste(resized.crop((src_left, src_top, src_left + copy_w, src_top + copy_h)),
                 (dst_left, dst_top))
    if len(b):
        b *= scale
        b[:, [0, 2]] += dst_left - src_left
        b[:, [1, 3]] += dst_top - src_top
        b[:, [0, 2]] = np.clip(b[:, [0, 2]], 0, width)
        b[:, [1, 3]] = np.clip(b[:, [1, 3]], 0, height)
        keep = (b[:, 2] > b[:, 0]) & (b[:, 3] > b[:, 1])
        return canvas, b[keep], keep
    return canvas, b, np.ones((0,), dtype=bool)
