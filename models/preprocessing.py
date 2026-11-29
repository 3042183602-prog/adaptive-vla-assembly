"""Observation preprocessing shared by real-data training and Isaac Lab deployment.

The single source of truth for image and proprioception preprocessing is
ObservationPreprocessor. Training and deployment must call the same methods on
the same checkpointed statistics; this avoids the common train/deploy mismatch
where one path resizes images with PIL and the other with torch, or where
proprioception is standardized at train time but not at deployment time.

Contract:
- images are RGB, CHW. uint8 inputs are divided by 255. Floating inputs must
  already be in [0, 1], except that a float tensor with max <= 255 is treated
  as 0..255 and divided by 255.
- resizing is bilinear with align_corners=False and antialias=True.
- after resizing, images are normalized as (image - image_mean) / image_std.
- proprioception is standardized using train-split-only mean/std.
- the image size must match the policy CNN (positive multiple of 16).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Mapping, Sequence

import torch
import torch.nn.functional as F
from torch import Tensor

IMAGE_RANGE = "RGB float32 [0, 1]"
IMAGE_RESIZE = "bilinear, align_corners=False, antialias=True"
DEFAULT_IMAGE_MEAN = (0.0, 0.0, 0.0)
DEFAULT_IMAGE_STD = (1.0, 1.0, 1.0)


def _as_vector(value: Sequence[float] | Tensor | float, length: int, name: str) -> Tensor:
    tensor = torch.as_tensor(value, dtype=torch.float32)
    if tensor.numel() == 1:
        tensor = tensor.expand(length)
    tensor = tensor.reshape(-1)
    if tensor.shape != (length,):
        raise ValueError(f"{name} must contain {length} values, got {tuple(tensor.shape)}")
    if not torch.isfinite(tensor).all():
        raise ValueError(f"{name} must be finite")
    return tensor


@dataclass
class ObservationPreprocessor:
    """Checkpointable preprocessing for RGB and proprioceptive observations.

    image_mean/image_std are per-channel values. The default (0, 1) means the
    model consumes [0, 1] RGB; no ImageNet statistics are applied implicitly.
    """

    image_size: int
    proprio_mean: Tensor
    proprio_std: Tensor
    image_mean: Tensor = field(default_factory=lambda: torch.tensor(DEFAULT_IMAGE_MEAN))
    image_std: Tensor = field(default_factory=lambda: torch.tensor(DEFAULT_IMAGE_STD))
    image_channels: int = 3

    def __post_init__(self) -> None:
        self.image_size = int(self.image_size)
        self.image_channels = int(self.image_channels)
        if self.image_size < 16 or self.image_size % 16 != 0:
            raise ValueError("image_size must be a positive multiple of 16")
        if self.image_channels != 3:
            raise ValueError("this pipeline expects 3-channel RGB images")
        proprio_mean_t = torch.as_tensor(self.proprio_mean, dtype=torch.float32)
        proprio_std_t = torch.as_tensor(self.proprio_std, dtype=torch.float32)
        self.proprio_mean = _as_vector(proprio_mean_t, proprio_mean_t.numel(), "proprio_mean")
        self.proprio_std = _as_vector(proprio_std_t, proprio_std_t.numel(), "proprio_std")
        if self.proprio_mean.numel() != self.proprio_std.numel():
            raise ValueError("proprio_mean and proprio_std must have the same length")
        if (self.proprio_std <= 0).any():
            raise ValueError("proprio_std must be strictly positive")
        self.image_mean = _as_vector(self.image_mean, self.image_channels, "image_mean")
        self.image_std = _as_vector(self.image_std, self.image_channels, "image_std")
        if (self.image_std <= 0).any():
            raise ValueError("image_std must be strictly positive")

    @property
    def proprio_dim(self) -> int:
        return int(self.proprio_mean.numel())

    def process_images(self, images: Tensor) -> Tensor:
        """Convert uint8/float RGB and resize to the configured policy size."""
        if images.ndim != 4:
            raise ValueError(f"images must be [B, C, H, W], got {tuple(images.shape)}")
        if images.shape[1] != self.image_channels:
            raise ValueError(f"images must have {self.image_channels} channels")
        if images.dtype == torch.uint8:
            images = images.float().div(255.0)
        elif torch.is_floating_point(images):
            max_value = float(images.detach().max().item())
            min_value = float(images.detach().min().item())
            if max_value > 1.0001:
                if max_value <= 255.0001:
                    images = images.float().div(255.0)
                else:
                    raise ValueError("floating images must be in [0, 1] or [0, 255]")
            if min_value < -1e-4:
                raise ValueError("images must be non-negative")
        else:
            raise TypeError(f"unsupported image dtype {images.dtype}")
        if images.shape[-2:] != (self.image_size, self.image_size):
            images = F.interpolate(
                images,
                size=(self.image_size, self.image_size),
                mode="bilinear",
                align_corners=False,
                antialias=True,
            )
        if not torch.isfinite(images).all():
            raise ValueError("images contain non-finite values")
        mean = self.image_mean.to(device=images.device, dtype=images.dtype).view(1, -1, 1, 1)
        std = self.image_std.to(device=images.device, dtype=images.dtype).view(1, -1, 1, 1)
        return (images - mean) / std

    def process_proprio(self, proprio: Tensor) -> Tensor:
        """Standardize proprioception with train-split statistics."""
        if proprio.ndim != 2:
            raise ValueError(f"proprio must be [B, P], got {tuple(proprio.shape)}")
        if proprio.shape[1] != self.proprio_dim:
            raise ValueError(
                f"proprio must have {self.proprio_dim} dimensions, got {proprio.shape[1]}"
            )
        if not torch.isfinite(proprio).all():
            raise ValueError("proprio contains non-finite values")
        mean = self.proprio_mean.to(device=proprio.device, dtype=proprio.dtype)
        std = self.proprio_std.to(device=proprio.device, dtype=proprio.dtype)
        return (proprio - mean) / std

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe metadata stored inside every real-data checkpoint."""
        return {
            "image_size": self.image_size,
            "image_channels": self.image_channels,
            "image_range": IMAGE_RANGE,
            "image_resize": IMAGE_RESIZE,
            "image_mean": self.image_mean.tolist(),
            "image_std": self.image_std.tolist(),
            "proprio_mean": self.proprio_mean.tolist(),
            "proprio_std": self.proprio_std.tolist(),
            "proprio_dim": self.proprio_dim,
        }

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> "ObservationPreprocessor":
        required = ("image_size", "proprio_mean", "proprio_std")
        missing = [key for key in required if key not in payload]
        if missing:
            raise KeyError(f"preprocessing metadata missing keys: {missing}")
        return cls(
            image_size=int(payload["image_size"]),
            image_channels=int(payload.get("image_channels", 3)),
            image_mean=payload.get("image_mean", DEFAULT_IMAGE_MEAN),
            image_std=payload.get("image_std", DEFAULT_IMAGE_STD),
            proprio_mean=payload["proprio_mean"],
            proprio_std=payload["proprio_std"],
        )

    @classmethod
    def from_train_stats(
        cls,
        *,
        image_size: int,
        proprio_mean: Sequence[float] | Tensor,
        proprio_std: Sequence[float] | Tensor,
        image_mean: Sequence[float] | Tensor = DEFAULT_IMAGE_MEAN,
        image_std: Sequence[float] | Tensor = DEFAULT_IMAGE_STD,
    ) -> "ObservationPreprocessor":
        """Build from statistics computed exclusively on the training split."""
        mean = _as_vector(proprio_mean, torch.as_tensor(proprio_mean).numel(), "proprio_mean")
        std = _as_vector(proprio_std, torch.as_tensor(proprio_std).numel(), "proprio_std")
        return cls(
            image_size=image_size,
            image_mean=torch.as_tensor(image_mean, dtype=torch.float32),
            image_std=torch.as_tensor(image_std, dtype=torch.float32),
            proprio_mean=mean,
            proprio_std=std,
        )

    def assert_same_contract(self, other: "ObservationPreprocessor", *, atol: float = 0.0) -> None:
        """Raise if two preprocessors do not represent the same deploy contract."""
        if self.image_size != other.image_size:
            raise ValueError(f"image_size mismatch: {self.image_size} vs {other.image_size}")
        if self.image_channels != other.image_channels:
            raise ValueError("image channel count mismatch")
        for name in ("image_mean", "image_std", "proprio_mean", "proprio_std"):
            left = getattr(self, name)
            right = getattr(other, name)
            if left.shape != right.shape or not torch.allclose(left, right, atol=atol, rtol=0.0):
                raise ValueError(f"{name} mismatch between preprocessing contracts")


__all__ = [
    "ObservationPreprocessor",
    "IMAGE_RANGE",
    "IMAGE_RESIZE",
    "DEFAULT_IMAGE_MEAN",
    "DEFAULT_IMAGE_STD",
]
