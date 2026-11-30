"""Deterministic single-pass image preprocessing matching Stage 8 & Stage 9 training/eval."""

from typing import Sequence
import torch
from PIL import Image
from torchvision import transforms


def build_eval_transform(
    resize_short_side: int = 256,
    center_crop_size: int = 224,
    mean: Sequence[float] = (0.485, 0.456, 0.406),
    std: Sequence[float] = (0.229, 0.224, 0.225),
) -> transforms.Compose:
    return transforms.Compose([
        transforms.Resize(resize_short_side),
        transforms.CenterCrop(center_crop_size),
        transforms.ToTensor(),
        transforms.Normalize(mean=list(mean), std=list(std)),
    ])


def preprocess_single_image(image_rgb: Image.Image, eval_transform: transforms.Compose) -> torch.Tensor:
    """Returns a contiguous batch tensor of shape (1, 3, 224, 224)."""
    tensor_chw = eval_transform(image_rgb)
    return tensor_chw.unsqueeze(0).contiguous()
