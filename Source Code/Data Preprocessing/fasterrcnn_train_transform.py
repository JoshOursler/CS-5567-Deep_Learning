"""Torchvision Faster R-CNN Dataset transform adapter.

Usage in a Dataset __getitem__:
    if self.transform is not None:
        image, target = self.transform(image, target)

The image may be a PIL image or a CPU CHW tensor. ``target`` follows the
torchvision detection convention and must contain ``boxes`` in xyxy format.
Torch and torchvision are imported only when this callable is invoked.
"""
from __future__ import annotations

import copy
import random

import numpy as np

from detector_augmentation import augment_detector_sample_with_mask


class FasterRCNNTrainTransform:
    def __init__(self, *, seed: int | None = None, flip_probability: float = 0.5,
                 brightness_range=(0.75, 1.25), contrast_range=(0.75, 1.25),
                 scale_range=(0.8, 1.2)):
        self.rng = random.Random(seed)
        self.flip_probability = flip_probability
        self.brightness_range = brightness_range
        self.contrast_range = contrast_range
        self.scale_range = scale_range

    def __call__(self, image, target):
        import torch
        from torchvision.transforms.functional import to_pil_image, to_tensor

        was_tensor = isinstance(image, torch.Tensor)
        original_device = image.device if was_tensor else torch.device("cpu")
        pil = to_pil_image(image.detach().cpu()) if was_tensor else image
        if "boxes" not in target:
            raise KeyError("torchvision target must include target['boxes']")
        old_boxes = target["boxes"]
        box_np = old_boxes.detach().cpu().numpy().reshape((-1, 4))
        out, new_boxes, keep = augment_detector_sample_with_mask(
            pil, box_np, rng=self.rng,
            flip_probability=self.flip_probability,
            brightness_range=self.brightness_range,
            contrast_range=self.contrast_range,
            scale_range=self.scale_range,
        )

        updated = copy.copy(target)
        n = len(box_np)
        keep_t = torch.as_tensor(keep, dtype=torch.bool, device=old_boxes.device)
        for key, value in target.items():
            if key in {"boxes", "area"}:
                continue
            if isinstance(value, torch.Tensor) and value.ndim > 0 and len(value) == n:
                updated[key] = value[keep_t]
        updated["boxes"] = torch.as_tensor(new_boxes, dtype=old_boxes.dtype,
                                           device=old_boxes.device).reshape((-1, 4))
        b = updated["boxes"]
        updated["area"] = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
        out_tensor = to_tensor(out).to(original_device)
        return out_tensor, updated
