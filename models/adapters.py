"""Interface stubs for the later adaptive-VLA stages.

This module contains signatures and documentation only. It intentionally has
no training loop, no optimizer, no loss implementation, and no tensor
computation. The smoke IL policy in vision_policy.py is the current concrete
model; these protocols describe the seams where the larger system will plug in
without forcing a premature implementation.

Design intent
-------------
1. VLAPolicy: a language-conditioned, image/proprioception policy, likely a
   fine-tuned OpenVLA-style backbone with an action-chunk head.
2. ActionConditionedWorldModel: predicts the next latent observation (and
   optionally reward/termination) from the current latent and an action chunk.
3. PredictionResidualAdapter: turns world-model prediction error against the
   observed transition into an adaptation signal for the policy. This is the
   hook for test-time / online adaptation; it is not an optimizer itself.

All methods are contracts. Implementations belong in later modules so that the
data, world-model, and adaptation experiments can evolve independently.
"""

from __future__ import annotations

from typing import Any, Mapping, Protocol, Sequence, runtime_checkable

from torch import Tensor


@runtime_checkable
class VLAPolicy(Protocol):
    """Contract for a future vision-language-action policy.

    Implementations are expected to consume RGB observations, proprioceptive
    state, and a natural-language instruction. The action layout should match
    the 6-D end-effector action convention used by the assembly environment.
    """

    def reset(self, *, batch_size: int | None = None) -> None:
        """Clear recurrent state or action-chunk history before a rollout."""
        ...

    def encode(
        self,
        images: Tensor,
        proprio: Tensor,
        instructions: Sequence[str],
    ) -> Tensor:
        """Return a fused policy representation for each batch element.

        Expected shapes: images [B, 3, H, W], proprio [B, D], instructions
        length B. The returned tensor is implementation-defined.
        """
        ...

    def act(
        self,
        images: Tensor,
        proprio: Tensor,
        instructions: Sequence[str],
        *,
        deterministic: bool = True,
    ) -> Tensor:
        """Predict an action chunk in raw environment units.

        Expected return shape: [B, H, 6], where H is the action-chunk horizon.
        The caller is responsible for executing or smoothing the chunk.
        """
        ...

    def observe_transition(
        self,
        *,
        images: Tensor,
        proprio: Tensor,
        action: Tensor,
        next_images: Tensor,
        next_proprio: Tensor,
    ) -> None:
        """Optional online hook for storing a transition without training."""
        ...


@runtime_checkable
class ActionConditionedWorldModel(Protocol):
    """Contract for a future action-conditioned latent world model."""

    def encode_observation(
        self,
        images: Tensor,
        proprio: Tensor | None = None,
    ) -> Tensor:
        """Encode an observation into the latent state used for prediction."""
        ...

    def predict_next(
        self,
        latent: Tensor,
        action: Tensor,
        *,
        proprio: Tensor | None = None,
    ) -> Tensor:
        """Predict the next latent state conditioned on an action.

        Expected shapes: latent [B, D_z], action [B, 6] or [B, H, 6]. When an
        action chunk is provided, implementations may return one latent per
        chunk step.
        """
        ...

    def rollout(
        self,
        initial_latent: Tensor,
        actions: Tensor,
        *,
        proprio: Tensor | None = None,
        keep_history: bool = False,
    ) -> Tensor:
        """Roll the latent dynamics forward over an action sequence.

        Expected actions shape: [B, H, 6]. Returns predicted latents
        [B, H, D_z] (or [B, H + 1, D_z] when the initial state is included).
        No gradients are required by this interface, but callers may enable
        them when a future training module needs a differentiable rollout.
        """
        ...

    def decode(self, latent: Tensor) -> Mapping[str, Tensor]:
        """Decode a latent into predicted observation quantities.

        The returned mapping is intentionally implementation-defined; a future
        implementation might expose RGB, depth, object pose, or success logits.
        """
        ...


@runtime_checkable
class PredictionResidualAdapter(Protocol):
    """Contract for prediction-residual-driven policy adaptation.

    The adapter compares a world-model prediction with the observed transition,
    reduces the residual to a bounded adaptation signal, and exposes a hook for
    applying that signal to a policy. It deliberately does not define an
    optimizer, a learning rate, or an update rule: those belong to the later
    adaptation experiment and must be explicit there.
    """

    def compute_residual(
        self,
        predicted: Tensor,
        observed: Tensor,
        *,
        mask: Tensor | None = None,
        reduction: str = "none",
    ) -> Tensor:
        """Return the elementwise (or reduced) prediction residual.

        The residual convention (predicted minus observed, or the reverse) must
        be documented by the implementation and kept consistent with any
        downstream calibration.
        """
        ...

    def adaptation_signal(
        self,
        residual: Tensor,
        *,
        state: Tensor | None = None,
        step: int | None = None,
    ) -> Tensor:
        """Map a residual to a bounded policy-conditioning signal.

        Implementations may use a learned encoder, a fixed gain, or a
        normalization scheme. The output layout is implementation-defined but
        should be consumable by apply_to_policy.
        """
        ...

    def apply_to_policy(
        self,
        policy: VLAPolicy,
        signal: Tensor,
        *,
        context: Mapping[str, Any] | None = None,
    ) -> Mapping[str, Tensor]:
        """Apply an adaptation signal to a policy without running training.

        A contemporary implementation may write into prompt tokens, FiLM
        parameters, or an external residual head. The returned mapping should
        report any diagnostics or injected tensors for logging.
        """
        ...


__all__ = [
    "VLAPolicy",
    "ActionConditionedWorldModel",
    "PredictionResidualAdapter",
]
