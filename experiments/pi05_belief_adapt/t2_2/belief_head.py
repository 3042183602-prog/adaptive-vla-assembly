"""T2.2-PREP - Belief Head (independent interface, not frozen).

Output, for each supervised physical attribute:
    mean, std (>= 0), and a confidence derived from std.
Multiple attributes are supported by construction; radial clearance is the first supervised target.

Two hard rules, enforced in code:
  * privileged physical labels are TRAINING TARGETS ONLY. fit() takes them in a separate argument, and
    predict() never returns anything but estimates; there is no path that copies a label into an output.
  * an estimate is not a measurement. Every prediction is tagged predicted=true and carries the
    measurement_status the caller supplied ('MEASURED' / 'BLOCKED' / 'NOMINAL_ONLY'), so a downstream
    consumer can never mistake it for a physical reading.
"""
from __future__ import annotations

import numpy as np


class PrivilegedLeakError(RuntimeError):
    pass


class BeliefHead:
    name = "linear_gaussian_belief_v0"

    def __init__(self, input_dim: int, attributes: tuple[str, ...] = ("clearance_m",), seed: int = 0,
                 measurement_status: str = "NOMINAL_ONLY"):
        self.input_dim = int(input_dim)
        self.attributes = tuple(attributes)
        rng = np.random.default_rng(seed)
        self.W = {a: rng.normal(0, 0.1, (self.input_dim, 1)).astype(np.float32) for a in self.attributes}
        self.b = {a: np.zeros(1, dtype=np.float32) for a in self.attributes}
        self.log_s = {a: np.zeros(1, dtype=np.float32) for a in self.attributes}
        self.measurement_status = measurement_status
        self.fitted = False

    # ---------------------------------------------------------------- training (supervision only)
    def fit(self, z: np.ndarray, labels: dict, ridge: float = 1e-2) -> dict:
        """labels may contain ONLY the supervised attributes; anything else is a leak."""
        extra = [k for k in labels if k not in self.attributes]
        if extra:
            raise PrivilegedLeakError("labels contain attributes this head is not supervising: %s"
                                      % extra)
        z = np.asarray(z, dtype=np.float32)
        info = {}
        for a in self.attributes:
            y = np.asarray(labels[a], dtype=np.float32).reshape(-1, 1)
            Xb = np.hstack([z, np.ones((z.shape[0], 1), dtype=np.float32)])
            A = Xb.T @ Xb + ridge * np.eye(Xb.shape[1], dtype=np.float32)
            sol = np.linalg.solve(A, Xb.T @ y)
            self.W[a] = sol[:-1]
            self.b[a] = sol[-1]
            resid = y - Xb @ sol
            self.log_s[a] = np.log(np.maximum(resid.std() + 1e-6, 1e-6)) * np.ones(1, dtype=np.float32)
            info[a] = {"residual_std": float(resid.std()), "n": int(y.shape[0])}
        self.fitted = True
        return info

    # ---------------------------------------------------------------- inference
    def predict(self, z: np.ndarray) -> dict:
        z = np.asarray(z, dtype=np.float32)
        out = {"predicted": True, "measurement_status": self.measurement_status,
               "fitted": self.fitted, "head": self.name, "attributes": {}}
        for a in self.attributes:
            mu = (z @ self.W[a] + self.b[a]).reshape(-1)
            sd = np.exp(self.log_s[a]).reshape(-1) * np.ones_like(mu)
            out["attributes"][a] = {"mean": mu, "std": sd,
                                    "confidence": (1.0 / (1.0 + sd)).astype(np.float32)}
        if len(self.attributes) == 1:
            a = self.attributes[0]
            out["mean"] = out["attributes"][a]["mean"]
            out["std"] = out["attributes"][a]["std"]
        return out

    def sample_hypotheses(self, z: np.ndarray, k: int = 3, seed: int = 0) -> dict:
        """K hypotheses per sample (multi-hypothesis belief, before any selection)."""
        rng = np.random.default_rng(seed)
        p = self.predict(z)
        out = {"k": int(k), "attributes": {}}
        for a in self.attributes:
            mu, sd = p["attributes"][a]["mean"], p["attributes"][a]["std"]
            out["attributes"][a] = rng.normal(mu[:, None], sd[:, None], (len(mu), int(k)))
        return out
