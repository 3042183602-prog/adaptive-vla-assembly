"""Small vision-proprio-instruction policy used by the IL and real-data pipelines.

The model is intentionally compact and dependency-free beyond PyTorch:

    image (3 x S x S) --> CNN --------+
    proprio (P)       --> MLP --------+--> fusion MLP --> 6-D action head
    instruction id    --> fixed emb --+

The action head predicts normalized actions. Raw actions are recovered with
VisionProprioPolicy.denormalize(); normalize() maps raw actions into the
training space. The action statistics live in persistent buffers, so they
travel with the checkpoint.

Image size is a constructor/configuration parameter. The CNN uses four
stride-2 convolutions, so S must be a positive multiple of 16 (64, 128, 256
are the intended sizes). The projection layer is sized from S, preserving the
same architecture for the original 64x64 smoke checkpoint at S=64.

The instruction embedding is a frozen buffer rather than a trainable parameter.
This keeps the smoke experiment reproducible while preserving the interface a
future language-conditioned VLA encoder can replace.
"""

from __future__ import annotations

from typing import Any, Sequence

import torch
from torch import Tensor, nn


class VisionEncoder(nn.Module):
    """A small strided CNN for RGB observations of configurable square size.

    Four stride-2 convolutions reduce an image by a factor of 16. The final
    feature map is flattened and projected to vision_dim. No batch
    normalization is used, which makes the encoder deterministic and well
    behaved for batch size 1 and for deployment.
    """

    def __init__(
        self,
        image_channels: int = 3,
        image_size: int = 64,
        vision_dim: int = 128,
    ) -> None:
        super().__init__()
        if image_channels <= 0 or vision_dim <= 0:
            raise ValueError("image_channels and vision_dim must be positive")
        if image_size < 16 or image_size % 16 != 0:
            raise ValueError("image_size must be a positive multiple of 16 for this CNN")
        self.image_channels = int(image_channels)
        self.image_size = int(image_size)
        self.vision_dim = int(vision_dim)
        self.feature_size = self.image_size // 16
        self.features = nn.Sequential(
            nn.Conv2d(self.image_channels, 32, kernel_size=5, stride=2, padding=2),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 128, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
        )
        self.project = nn.Linear(128 * self.feature_size * self.feature_size, self.vision_dim)

    def forward(self, images: Tensor) -> Tensor:
        if images.ndim != 4:
            raise ValueError(f"images must be [B, C, H, W], got shape {tuple(images.shape)}")
        expected = (self.image_size, self.image_size)
        if images.shape[1] != self.image_channels or images.shape[2:] != expected:
            raise ValueError(
                "images must have shape [B, "
                f"{self.image_channels}, {self.image_size}, {self.image_size}], "
                f"got {tuple(images.shape)}"
            )
        features = self.features(images)
        return self.project(torch.flatten(features, start_dim=1))


class ProprioEncoder(nn.Module):
    """Two-layer MLP that maps robot state to a compact feature vector."""

    def __init__(self, proprio_dim: int = 8, hidden_dim: int = 64, out_dim: int = 64) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(proprio_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, out_dim),
            nn.GELU(),
        )

    def forward(self, proprio: Tensor) -> Tensor:
        return self.net(proprio)


class VisionProprioPolicy(nn.Module):
    """Fuse frozen instructions with vision and proprioception, then predict actions.

    Parameters
    ----------
    image_channels:
        Number of input image channels (must be 3 for the intended RGB setup).
    image_size:
        Square input size. Must be a positive multiple of 16. The module rejects
        observations at any other spatial size instead of silently resampling.
    proprio_dim:
        Width of the proprioceptive vector.
    action_dim:
        Width of the predicted action (6 for the assembly task).
    num_instructions:
        Size of the fixed instruction-id embedding table.
    instruction_dim:
        Width of each fixed instruction embedding.
    vision_dim, hidden_dim:
        Encoder and fusion widths.
    instruction_seed:
        Seed for the fixed embedding table. A dedicated generator is used so
        the table does not depend on the surrounding global RNG state.
    use_vision, use_proprio:
        Modality flags for controlled ablations. Disabled encoders are not
        instantiated; their fused slots are zeros. At least one must be True.
        Full-model checkpoints retain the historical all-True defaults.
    """

    def __init__(
        self,
        image_channels: int = 3,
        image_size: int = 64,
        proprio_dim: int = 8,
        action_dim: int = 6,
        num_instructions: int = 4,
        instruction_dim: int = 64,
        vision_dim: int = 128,
        hidden_dim: int = 256,
        instruction_seed: int = 7,
        use_vision: bool = True,
        use_proprio: bool = True,
    ) -> None:
        super().__init__()
        if image_channels != 3:
            raise ValueError("VisionProprioPolicy expects 3-channel RGB images")
        if not (use_vision or use_proprio):
            raise ValueError("at least one of use_vision or use_proprio must be True")
        if min(proprio_dim, action_dim, num_instructions, instruction_dim, vision_dim, hidden_dim) <= 0:
            raise ValueError("all dimensions must be positive")
        if hidden_dim < 2:
            raise ValueError("hidden_dim must be at least 2")

        self.image_channels = int(image_channels)
        self.image_size = int(image_size)
        self.proprio_dim = int(proprio_dim)
        self.action_dim = int(action_dim)
        self.num_instructions = int(num_instructions)
        self.instruction_dim = int(instruction_dim)
        self.vision_dim = int(vision_dim)
        self.hidden_dim = int(hidden_dim)
        self.instruction_seed = int(instruction_seed)
        self.use_vision = bool(use_vision)
        self.use_proprio = bool(use_proprio)

        self.vision_encoder = (
            VisionEncoder(
                image_channels=self.image_channels,
                image_size=self.image_size,
                vision_dim=self.vision_dim,
            )
            if self.use_vision
            else None
        )
        self.proprio_encoder = (
            ProprioEncoder(
                proprio_dim=self.proprio_dim,
                hidden_dim=64,
                out_dim=64,
            )
            if self.use_proprio
            else None
        )

        # Frozen, deterministic instruction lookup table. It is a buffer (not a
        # Parameter), so no optimizer update can change it and checkpoints keep
        # the exact embedding used at training time.
        generator = torch.Generator(device="cpu").manual_seed(self.instruction_seed)
        table = torch.randn(
            self.num_instructions,
            self.instruction_dim,
            generator=generator,
            dtype=torch.float32,
        ) * 0.02
        self.register_buffer("instruction_table", table, persistent=True)

        fused_dim = self.vision_dim + 64 + self.instruction_dim
        self.fusion = nn.Sequential(
            nn.Linear(fused_dim, self.hidden_dim),
            nn.GELU(),
            nn.Linear(self.hidden_dim, self.hidden_dim // 2),
            nn.GELU(),
        )
        self.action_head = nn.Linear(self.hidden_dim // 2, self.action_dim)

        # Persistent buffers: part of state_dict, not part of optimizer params.
        self.register_buffer("action_mean", torch.zeros(self.action_dim), persistent=True)
        self.register_buffer("action_std", torch.ones(self.action_dim), persistent=True)

        self._reset_action_head()

    def _reset_action_head(self) -> None:
        nn.init.zeros_(self.action_head.bias)
        nn.init.normal_(self.action_head.weight, mean=0.0, std=0.01)

    @property
    def model_config(self) -> dict[str, Any]:
        """Keyword arguments needed to rebuild this architecture."""
        return {
            "image_channels": self.image_channels,
            "image_size": self.image_size,
            "proprio_dim": self.proprio_dim,
            "action_dim": self.action_dim,
            "num_instructions": self.num_instructions,
            "instruction_dim": self.instruction_dim,
            "vision_dim": self.vision_dim,
            "hidden_dim": self.hidden_dim,
            "instruction_seed": self.instruction_seed,
            "use_vision": self.use_vision,
            "use_proprio": self.use_proprio,
        }

    def _instruction_features(self, instruction_ids: Tensor, batch_size: int) -> Tensor:
        ids = instruction_ids
        if ids.ndim == 2 and ids.shape[1] == 1:
            ids = ids[:, 0]
        if ids.ndim != 1:
            raise ValueError(f"instruction_ids must be [B] or [B, 1], got {tuple(ids.shape)}")
        if ids.shape[0] != batch_size:
            raise ValueError(
                f"instruction_ids batch {ids.shape[0]} does not match batch {batch_size}"
            )
        ids = ids.to(device=self.instruction_table.device, dtype=torch.long)
        if ((ids < 0) | (ids >= self.num_instructions)).any():
            raise ValueError(f"instruction ids must be in [0, {self.num_instructions})")
        return self.instruction_table[ids]

    def encode(
        self,
        images: Tensor | None,
        proprio: Tensor | None,
        instruction_ids: Tensor,
    ) -> Tensor:
        """Return the fused representation before the action head.

        images may be None only when use_vision is False; proprio may be None
        only when use_proprio is False. Disabled slots are zeros with the same
        width as the enabled architecture.
        """
        if self.use_vision:
            if images is None:
                raise ValueError("images are required when use_vision=True")
            vision_features = self.vision_encoder(images)
            batch_size = images.shape[0]
        else:
            reference = proprio if proprio is not None else images
            if reference is None:
                raise ValueError("images or proprio is required to infer the batch size")
            vision_features = reference.new_zeros((reference.shape[0], self.vision_dim))
            batch_size = reference.shape[0]

        if self.use_proprio:
            if proprio is None:
                raise ValueError("proprio is required when use_proprio=True")
            if proprio.ndim != 2 or proprio.shape[1] != self.proprio_dim:
                raise ValueError(
                    f"proprio must be [B, {self.proprio_dim}], got {tuple(proprio.shape)}"
                )
            if proprio.shape[0] != batch_size:
                raise ValueError("proprio batch size must match images")
            proprio_features = self.proprio_encoder(proprio)
        else:
            reference = images if images is not None else proprio
            if reference is None:
                raise ValueError("images or proprio is required to infer the batch size")
            proprio_features = reference.new_zeros((batch_size, 64))

        instruction_features = self._instruction_features(instruction_ids, batch_size)
        return self.fusion(
            torch.cat((vision_features, proprio_features, instruction_features), dim=-1)
        )

    def forward(
        self,
        images: Tensor | None,
        proprio: Tensor | None,
        instruction_ids: Tensor,
    ) -> Tensor:
        """Predict a 6-D normalized action for each batch element.

        The action is in normalized units. Use predict_raw_actions() or
        denormalize() before passing it to an environment.
        """
        return self.action_head(self.encode(images, proprio, instruction_ids))

    @torch.no_grad()
    def predict_raw_actions(
        self,
        images: Tensor | None,
        proprio: Tensor | None,
        instruction_ids: Tensor,
    ) -> Tensor:
        """Convenience inference helper returning actions in raw units."""
        return self.denormalize(self(images, proprio, instruction_ids))

    def set_action_stats(self, mean: Sequence[float] | Tensor, std: Sequence[float] | Tensor) -> None:
        """Install per-dimension action normalization statistics.

        std must be finite and strictly positive. The values are copied into
        persistent buffers in-place so existing references remain valid.
        """
        mean_t = torch.as_tensor(mean, dtype=self.action_mean.dtype, device=self.action_mean.device)
        std_t = torch.as_tensor(std, dtype=self.action_std.dtype, device=self.action_std.device)
        if mean_t.numel() == 1:
            mean_t = mean_t.expand(self.action_dim)
        if std_t.numel() == 1:
            std_t = std_t.expand(self.action_dim)
        if mean_t.shape != (self.action_dim,) or std_t.shape != (self.action_dim,):
            raise ValueError(f"mean and std must each contain {self.action_dim} values")
        if not torch.isfinite(mean_t).all() or not torch.isfinite(std_t).all():
            raise ValueError("action mean and std must be finite")
        if (std_t <= 0).any():
            raise ValueError("action std must be strictly positive")
        with torch.no_grad():
            self.action_mean.copy_(mean_t)
            self.action_std.copy_(std_t)

    def normalize(self, actions: Tensor) -> Tensor:
        """Map raw actions to the normalized space used by the action head."""
        if actions.shape[-1] != self.action_dim:
            raise ValueError(f"actions last dimension must be {self.action_dim}")
        std = self.action_std.clamp_min(torch.finfo(self.action_std.dtype).eps)
        return (actions - self.action_mean) / std

    def denormalize(self, normalized_actions: Tensor) -> Tensor:
        """Map normalized action-head outputs back to raw action units."""
        if normalized_actions.shape[-1] != self.action_dim:
            raise ValueError(f"normalized actions last dimension must be {self.action_dim}")
        std = self.action_std.clamp_min(torch.finfo(self.action_std.dtype).eps)
        return normalized_actions * std + self.action_mean


# A short alias for callers that do not need the longer descriptive name.
VisionPolicy = VisionProprioPolicy

__all__ = [
    "VisionEncoder",
    "ProprioEncoder",
    "VisionProprioPolicy",
    "VisionPolicy",
]
