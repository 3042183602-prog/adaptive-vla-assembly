"""T2.2-PREP - History Encoder (pluggable, baseline, not frozen).

Input is exactly the sequence tensor produced by HistorySequenceBuilder, i.e. deployable fields only.
Vision is optional and honest: image features are supplied by a caller-provided provider, and when no
provider is given the encoder runs in vision_free mode and says so in its output. Nothing is invented
to fill a visual slot.

The baseline is a masked GRU over the feature vector followed by masked attention pooling:
    h_t = tanh(x_t W_x + h_{t-1} W_h + b)                     (masked: h_t = h_{t-1} where padded)
    a_t = softmax_t( v . h_t  over valid t )
    z   = [ h_last ; sum_t a_t h_t ]            (dim 2 * hidden)
"""
from __future__ import annotations

import numpy as np

from .history_sequence import FEATURE_DIM

DEFAULT_HIDDEN = 32
DEFAULT_OPTIONAL_IMAGE_DIM = 16


class HistoryEncoder:
    name = "masked_gru_attention_v0"

    def __init__(self, feature_dim: int = FEATURE_DIM, hidden: int = DEFAULT_HIDDEN,
                 image_dim: int = 0, seed: int = 0, scale: float = 0.1):
        rng = np.random.default_rng(seed)
        self.feature_dim = int(feature_dim)
        self.hidden = int(hidden)
        self.image_dim = int(image_dim)
        fin = self.feature_dim + self.image_dim
        self.W_x = rng.normal(0, scale, (fin, self.hidden)).astype(np.float32)
        self.W_h = rng.normal(0, scale / np.sqrt(self.hidden), (self.hidden, self.hidden)).astype(np.float32)
        self.b = np.zeros(self.hidden, dtype=np.float32)
        self.v = rng.normal(0, scale, (self.hidden,)).astype(np.float32)
        self.out_dim = 2 * self.hidden

    def __call__(self, seq: dict, image_features: np.ndarray | None = None) -> dict:
        x = np.asarray(seq["features"], dtype=np.float32)          # (N, T, F)
        mask = np.asarray(seq["mask"], dtype=bool)
        N, T, _ = x.shape
        if self.image_dim:
            if image_features is None:
                raise ValueError("this encoder was built with image_dim=%d but no image features were "
                                 "given; pass image_features or build with image_dim=0" % self.image_dim)
            im = np.asarray(image_features, dtype=np.float32)
            if im.shape[:2] != (N, T) or im.shape[2] != self.image_dim:
                raise ValueError("image features must be (N, T, %d), got %s" % (self.image_dim, im.shape))
            x = np.concatenate([x, im], -1)
        elif image_features is not None:
            raise ValueError("image features given but the encoder was built with image_dim=0")
        h = np.zeros((N, self.hidden), dtype=np.float32)
        hs = np.zeros((N, T, self.hidden), dtype=np.float32)
        for t in range(T):
            prop = np.tanh(x[:, t] @ self.W_x + h @ self.W_h + self.b)
            m = mask[:, t][:, None]
            h = np.where(m, prop, h).astype(np.float32)
            hs[:, t] = h
        scores = np.where(mask, hs @ self.v, -1e9)
        scores = scores - scores.max(axis=1, keepdims=True)
        w = np.exp(scores) * mask
        w = w / np.maximum(w.sum(axis=1, keepdims=True), 1e-12)
        pooled = np.einsum("nt,nth->nh", w, hs)
        last_idx = np.clip(mask.sum(1) - 1, 0, T - 1)
        last = hs[np.arange(N), last_idx]
        z = np.concatenate([last, pooled], 1).astype(np.float32)
        return {"z_history": z, "attention": w, "hidden_states": hs,
                "vision_free": self.image_dim == 0, "feature_dim": self.feature_dim,
                "encoder": self.name}
