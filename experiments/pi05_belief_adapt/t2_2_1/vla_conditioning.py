"""T2.2.1 / Task 2 - connecting belief to pi0.5 action generation without touching A1.

What the A1 model actually looks like (read from the pinned checkout, openpi 215abfb2)
--------------------------------------------------------------------------------------
  Pi0Config(pi05=True): paligemma gemma_2b  width 2048 depth 18 mlp 16384
                        action expert gemma_300m_lora width 1024 depth 18 mlp 4096
                        action_dim 32, action_horizon 15
  Pi0.embed_prefix(obs)      -> prefix_tokens (B, S, 2048), mask, ar_mask
  Pi0.embed_suffix(obs, x_t, timestep), pi05 branch
                             -> suffix_tokens (B, 15, 1024), suffix_mask, ar_mask,
                                adarms_cond = time_emb (B, 1024)     [one vector, broadcast to all 18 layers]
  Pi0.sample_actions(rng, observation, *, num_steps=10, noise=None) -> actions (B, 15, 32)

So there are exactly two places a belief vector could enter the network:
  (I)  a prefix token: append (B, 1, 2048) to prefix_tokens and extend mask/positions
  (II) the adaRMS conditioning vector: adarms_cond = time_emb + W z_belief, shape (B, 1024)

Both require editing openpi/models/pi0.py. The constraints for this milestone forbid upstream edits and
forbid retraining, and A1 must stay bit-identical. Therefore this module implements route (III):

  (III) an ACTION-LEVEL RESIDUAL GATE, entirely outside the checkpoint
            a = a_A1 + g(b_t) * delta_a(b_t),      g initialised to 0  =>  a == a_A1 bit-for-bit

and it exposes routes (I)/(II) as an explicit, shape-checked interface spec (INJECTION_SPEC) that can be
enabled later by a three-line shim, marked BLOCKED today.
"""
from __future__ import annotations

import numpy as np

ACTION_DIM = 32          # official padded action width; only the first 6 are ZERITH channels
ZERITH_ACTION_DIM = 6
ACTION_HORIZON = 15
PALIGEMMA_WIDTH = 2048
ACTION_EXPERT_WIDTH = 1024
ACTION_EXPERT_DEPTH = 18

# The two in-model insertion points, with their exact tensors. Kept as data so a future shim can be
# checked against it instead of re-deriving shapes from memory.
INJECTION_SPEC = {
    "I_prefix_token": {"insert_at": "Pi0.embed_prefix -> prefix_tokens",
                       "tensor": "append (B, 1, 2048)", "also_update": ["prefix_mask", "positions",
                                                                        "prefix_ar_mask"],
                       "requires_upstream_edit": True, "status": "BLOCKED"},
    "II_adarms_cond": {"insert_at": "Pi0.embed_suffix (pi05 branch) -> adarms_cond",
                       "tensor": "adarms_cond = time_emb (B, 1024) + W z_belief (B, 1024)",
                       "broadcast": "same vector used by all %d action-expert layers" % ACTION_EXPERT_DEPTH,
                       "requires_upstream_edit": True, "status": "BLOCKED"},
    "III_action_residual_gate": {"insert_at": "wrapper around Pi0.sample_actions output",
                                 "tensor": "a = a_A1 (B, 15, 32) + g * delta_a (B, 15, 32), "
                                           "only the first 6 channels are touched",
                                 "requires_upstream_edit": False, "status": "IMPLEMENTED"},
}


class ConditioningError(RuntimeError):
    pass


class ActionResidualAdapter:
    """Route (III): belief -> (gate, residual) -> corrected action chunk.

    g(b) = sigmoid(w . c(b) + b_w) with the weight initialised to 0 so g = 0.5 at init times a residual
    that is itself initialised to 0, hence a == a_A1 exactly.  The gate is a separate control handle:
    setting gate_enabled=False makes the adapter an identity map, which is what arm B of the A/B/C design
    needs (belief computed, never applied).
    """

    name = "action_residual_gate_v0"

    def __init__(self, belief_repr_dim: int, action_dim: int = ZERITH_ACTION_DIM,
                 horizon: int = ACTION_HORIZON, hidden: int = 32, seed: int = 0,
                 max_step: float = 0.05, gate_enabled: bool = True):
        rng = np.random.default_rng(seed)
        self.belief_repr_dim = int(belief_repr_dim)
        self.action_dim = int(action_dim)
        self.horizon = int(horizon)
        self.hidden = int(hidden)
        self.max_step = float(max_step)
        self.gate_enabled = bool(gate_enabled)
        self.W1 = rng.normal(0, 0.1, (self.belief_repr_dim, self.hidden)).astype(np.float32)
        self.b1 = np.zeros(self.hidden, dtype=np.float32)
        # residual head: zero-initialised, so the adapter starts as an exact identity
        self.W2 = np.zeros((self.hidden, self.horizon * self.action_dim), dtype=np.float32)
        self.b2 = np.zeros(self.horizon * self.action_dim, dtype=np.float32)
        self.w_gate = np.zeros(self.hidden, dtype=np.float32)
        self.b_gate = 0.0

    def belief_representation(self, z_history: np.ndarray, belief: dict) -> np.ndarray:
        """z_history (B, Dz) + belief mean/std -> a single flat conditioning vector.

        The belief enters as (mean, std) per attribute, which is what preserves uncertainty: collapsing it
        to the mean would throw away exactly the quantity the A/B/C design needs.
        """
        z = np.asarray(z_history, dtype=np.float32)
        if z.ndim == 1:
            z = z[None, :]
        parts = [z]
        names = []
        for a, d in belief.get("attributes", {}).items():
            parts.append(np.asarray(d["mean"], dtype=np.float32).reshape(len(z), -1))
            parts.append(np.asarray(d["std"], dtype=np.float32).reshape(len(z), -1))
            names += [a + ".mean", a + ".std"]
        c = np.concatenate(parts, 1)
        self.repr_names = ["z_history"] * z.shape[1] + names
        return c

    def __call__(self, actions_a1: np.ndarray, belief_repr: np.ndarray) -> dict:
        a = np.asarray(actions_a1, dtype=np.float32)
        if a.ndim != 3 or a.shape[1] != self.horizon or a.shape[2] < self.action_dim:
            raise ConditioningError("A1 actions must be (B, %d, >=%d), got %s"
                                    % (self.horizon, self.action_dim, a.shape))
        c = np.asarray(belief_repr, dtype=np.float32)
        if c.ndim != 2 or c.shape[0] != a.shape[0]:
            raise ConditioningError("belief repr must be (B, D) with B matching the actions")
        h = np.tanh(c @ self.W1 + self.b1)
        delta = (h @ self.W2 + self.b2).reshape(-1, self.horizon, self.action_dim)
        delta = self.max_step * np.tanh(delta / max(self.max_step, 1e-9))     # bounded correction
        gate = 1.0 / (1.0 + np.exp(-(h @ self.w_gate + self.b_gate)))
        if not self.gate_enabled:
            gate = np.zeros_like(gate)
        out = a.copy()
        applied = out[:, :, :self.action_dim] + gate[:, None, None] * delta
        out[:, :, :self.action_dim] = applied
        return {"actions": out, "gate": gate, "delta": delta,
                "a1_actions": a, "gate_enabled": self.gate_enabled,
                "max_abs_change": float(np.abs(applied - a[:, :, :self.action_dim]).max()),
                "identity": bool(np.array_equal(out, a)),
                "adapter": self.name, "injection_status": "IMPLEMENTED (route III)"}

    # ---------------------------------------------------------------- future in-model route
    def check_injection_spec(self, prefix_shape=None, adarms_shape=None) -> dict:
        """Validate the two BLOCKED in-model routes against real tensors when a model is available."""
        rep = {"spec": INJECTION_SPEC, "checked": {}}
        if prefix_shape is not None:
            rep["checked"]["I_prefix_token"] = {
                "given": list(prefix_shape),
                "ok": len(prefix_shape) == 3 and prefix_shape[2] == PALIGEMMA_WIDTH}
        if adarms_shape is not None:
            rep["checked"]["II_adarms_cond"] = {
                "given": list(adarms_shape),
                "ok": len(adarms_shape) == 2 and adarms_shape[1] == ACTION_EXPERT_WIDTH}
        return rep


class BeliefConditionedPolicy:
    """Observation + history -> belief -> A1 -> conditioned action, in one place.

    The A1 call is passed in as a callable so this class never imports or mutates the checkpoint; arm A
    is this class with the adapter disabled, arm B is this class with belief computed but gate disabled
    (which is the same as arm A on the action path), arm C enables the gate.
    """

    def __init__(self, history_encoder, belief_head, adapter: ActionResidualAdapter):
        self.enc = history_encoder
        self.head = belief_head
        self.adapter = adapter
        self.last = {}

    def __call__(self, a1_sample_actions, seq: dict, image_features=None, mode: str = "C") -> dict:
        if mode not in ("A", "B", "C"):
            raise ConditioningError("mode must be A, B or C")
        z = self.enc(seq, image_features=image_features)["z_history"]
        belief = self.head.predict(z)
        self.adapter.gate_enabled = (mode == "C")
        repr_c = self.adapter.belief_representation(z, belief)
        a1 = np.asarray(a1_sample_actions(seq), dtype=np.float32)
        out = self.adapter(a1, repr_c)
        out.update({"mode": mode, "z_history": z, "belief": belief,
                    "belief_repr_dim": int(repr_c.shape[1]),
                    "belief_used_in_action_path": bool(mode == "C")})
        self.last = out
        return out
