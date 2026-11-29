#!/usr/bin/env python3
"""M3.2.4 transition dataset for the innovation predictor.

One training sample is a *real* transition read from a frozen episode:

    input   : proprio_t (30), action_t (6), [visual_t (64, 2560) spatial VLM tokens]
    target  : Delta of the physical part of the state between t and t+1

Target layout (23-D), built only from recorded states:

    0:7    d joint_pos        (7)
    7:14   d joint_vel        (7)
    14:17  fingertip rotation  log(q_{t+1} * q_t^-1) as a rotation vector, xyzw quats
    17:20  d ee_linvel        (3)   -> end-effector motion change
    20:23  d ee_angvel        (3)   -> end-effector motion change

The 6-D `prev_actions` block of the frozen 30-D contract is deliberately NOT a
target: the env updates it by an EMA of the issued action, so predicting it is an
algebraic identity rather than a dynamics prediction (see `ema_alpha_report`).
It stays available as an *input*, because at deployment it is observable.

The last recorded step of an episode has no successor and therefore never becomes
a transition: transitions are t -> t+1 for t in [0, T-2].
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

try:  # torch is only needed for the Dataset/model path; the numpy-only audit
    import torch  # noqa: F401  tools (freeze, temporal audit) must still import us
    from torch.utils.data import Dataset
except ImportError:  # pragma: no cover - exercised on torch-less machines
    torch = None

    class Dataset:  # minimal stand-in so imports never fail
        pass

PROPRIO_DIM = 30
ACTION_DIM = 6
PHYS_DIM = 23
EE_SLICE = slice(14, 23)          # rotvec(3) + d_linvel(3) + d_angvel(3)
JP = slice(0, 7)
JV = slice(7, 14)
QUAT = slice(14, 18)
LINVEL = slice(18, 21)
ANGVEL = slice(21, 24)
PREV_ACT = slice(24, 30)

PI_LAYOUT = "joint_pos[7],joint_vel[7],fingertip_quat[4],ee_linvel[3],ee_angvel[3],prev_actions[6]"
TARGET_LAYOUT = ("d_joint_pos[7],d_joint_vel[7],fingertip_rotvec[3],"
                 "d_ee_linvel[3],d_ee_angvel[3]")


# --------------------------------------------------------------------------- math
def normalize_quat_np(q: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(q, axis=-1, keepdims=True)
    return q / np.clip(n, 1e-12, None)


def quat_conj_np(q: np.ndarray) -> np.ndarray:
    """Conjugate of an (x, y, z, w) quaternion."""
    out = q.copy()
    out[..., :3] *= -1.0
    return out


def quat_mul_np(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """Hamilton product of (x, y, z, w) quaternions."""
    x1, y1, z1, w1 = np.moveaxis(q1, -1, 0)
    x2, y2, z2, w2 = np.moveaxis(q2, -1, 0)
    return np.stack([
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
    ], axis=-1)


def quat_to_rotvec_np(q: np.ndarray) -> np.ndarray:
    """Smallest-rotation vector of an (x, y, z, w) quaternion."""
    q = normalize_quat_np(q)
    w = np.clip(q[..., 3:4], -1.0, 1.0)
    # q and -q describe the same rotation: keep w >= 0 for the shorter arc.
    sign = np.where(w < 0.0, -1.0, 1.0)
    q = q * sign
    w = np.clip(q[..., 3:4], -1.0, 1.0)
    v = q[..., :3]
    s = np.linalg.norm(v, axis=-1, keepdims=True)
    angle = 2.0 * np.arctan2(s, w)
    scale = np.where(s > 1e-9, angle / np.clip(s, 1e-12, None), 2.0)
    return v * scale


def rotvec_to_quat_np(rv: np.ndarray) -> np.ndarray:
    """(x, y, z, w) quaternion from a rotation vector."""
    angle = np.linalg.norm(rv, axis=-1, keepdims=True)
    half = 0.5 * angle
    small = angle < 1e-9
    scale = np.where(small, 0.5 - angle ** 2 / 48.0, np.sin(half) / np.clip(angle, 1e-12, None))
    v = rv * scale
    w = np.where(small, 1.0 - angle ** 2 / 8.0, np.cos(half))
    return np.concatenate([v, w], axis=-1)


def relative_rotation_np(q_prev: np.ndarray, q_next: np.ndarray) -> np.ndarray:
    """Rotation vector of q_next * q_prev^-1 in the (x, y, z, w) convention."""
    return quat_to_rotvec_np(quat_mul_np(normalize_quat_np(q_next), quat_conj_np(normalize_quat_np(q_prev))))


def build_delta_targets(proprio: np.ndarray) -> np.ndarray:
    """(T, 30) proprio -> (T-1, 23) deltas for transitions t -> t+1."""
    p = np.asarray(proprio, dtype=np.float64)
    if p.shape[0] < 2:
        return np.zeros((0, PHYS_DIM), dtype=np.float32)
    out = np.empty((p.shape[0] - 1, PHYS_DIM), dtype=np.float64)
    out[:, 0:7] = p[1:, JP] - p[:-1, JP]
    out[:, 7:14] = p[1:, JV] - p[:-1, JV]
    out[:, 14:17] = relative_rotation_np(p[:-1, QUAT], p[1:, QUAT])
    out[:, 17:20] = p[1:, LINVEL] - p[:-1, LINVEL]
    out[:, 20:23] = p[1:, ANGVEL] - p[:-1, ANGVEL]
    return out.astype(np.float32)


def ema_alpha_report(proprio: np.ndarray, action: np.ndarray) -> dict:
    """Check that prev_actions_{t+1} is an EMA of (prev_actions_t, action_t).

    The env smooths the issued action, so this relation is deterministic and must
    not be counted as a dynamics prediction. We fit alpha by least squares and
    also test the value alpha = 0.2 that the Isaac Lab Factory config uses.
    """
    prev = np.asarray(proprio, dtype=np.float64)[:-1, PREV_ACT]
    nxt = np.asarray(proprio, dtype=np.float64)[1:, PREV_ACT]
    act = np.asarray(action, dtype=np.float64)
    act = act[: prev.shape[0]]  # action[T-1] has no recorded successor
    denom = np.sum((act - prev) ** 2)
    alpha_hat = float(np.sum((nxt - prev) * (act - prev)) / denom) if denom > 1e-12 else float("nan")
    resid_hat = float(np.max(np.abs(nxt - (prev + alpha_hat * (act - prev)))))
    for_02 = prev + 0.2 * (act - prev)
    resid_02 = np.abs(nxt - for_02)
    return {
        "alpha_least_squares": round(alpha_hat, 6),
        "max_abs_residual_at_fitted_alpha": resid_hat,
        "max_abs_residual_at_alpha_0.2": float(resid_02.max()),
        "mean_abs_residual_at_alpha_0.2": float(resid_02.mean()),
        "transitions_checked": int(prev.shape[0]),
        "excluded_from_targets": True,
        "reason": "prev_actions is an EMA of the issued action: deterministic, not dynamics",
    }


# --------------------------------------------------------------------------- dataset
class TransitionDataset(Dataset):
    """Episode-aware transitions built from frozen episodes."""

    def __init__(self, data_root, episode_ids, feat_root=None, load_visual=False,
                 include_terminal=True, visual_scramble=None):
        self.data_root = Path(data_root)
        self.feat_root = Path(feat_root) if feat_root else None
        self.load_visual = bool(load_visual) and self.feat_root is not None
        self.visual_scramble = visual_scramble
        self.episodes = []
        self.index = []
        self.terminal_flags = []
        for episode_id in episode_ids:
            ep_dir = self._locate(episode_id)
            with np.load(ep_dir / "arrays.npz") as z:
                proprio = np.asarray(z["proprio"], dtype=np.float32)
                action = np.asarray(z["action"], dtype=np.float32)
                timestamps = np.asarray(z["timestamp"], dtype=np.float64)
                obs_policy = np.asarray(z["obs_policy"], dtype=np.float32) if "obs_policy" in z else None
                terminated = np.asarray(z["terminated"]) if "terminated" in z else None
                truncated = np.asarray(z["truncated"]) if "truncated" in z else None
            meta = json.loads((ep_dir / "meta.json").read_text(encoding="utf-8"))
            states = proprio.shape[0]
            n_trans = states - 1 if include_terminal else max(0, states - 2)
            visual = None
            if self.load_visual:
                npz = self.feat_root / (episode_id + ".npz")
                with np.load(npz) as zf:
                    visual = torch.from_numpy(np.asarray(zf["visual"], dtype=np.float16))
                if visual.shape[0] != states:
                    raise RuntimeError("%s visual T=%d != states=%d" % (episode_id, visual.shape[0], states))
                if self.visual_scramble:
                    visual = torch.roll(visual, shifts=int(self.visual_scramble), dims=0)
            ep_idx = len(self.episodes)
            self.episodes.append({
                "episode_id": episode_id,
                "dir": ep_dir,
                "group": meta.get("group"),
                "success": bool(meta["success"]),
                "proprio": proprio,
                "action": action,
                "targets": build_delta_targets(proprio),
                "timestamps": timestamps,
                "obs_policy": obs_policy,
                "terminated": terminated,
                "truncated": truncated,
                "visual": visual,
                "states": states,
            })
            for t in range(n_trans):
                self.index.append((ep_idx, t))
                self.terminal_flags.append(bool(t == states - 2))

    _ID_MAPS: dict = {}

    def _id_map(self) -> dict:
        """episode_id (flattened relative path) -> episode directory.

        Episode directories are named ep_XXX, while the frozen manifest / splits use
        globally unique ids such as offset_0mm_tilt_0deg_ep_000, so the mapping is
        rebuilt once per data root from each meta.json.
        """
        key = str(self.data_root.resolve())
        cached = TransitionDataset._ID_MAPS.get(key)
        if cached is not None:
            return cached
        mapping = {}
        for ep_dir in sorted(self.data_root.glob("offset_*mm/tilt_*deg/ep_*")):
            meta_path = ep_dir / "meta.json"
            if not meta_path.is_file():
                continue
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            ep_id = meta.get("episode_id") or ep_dir.parent.parent.name + "_" + ep_dir.parent.name + "_" + ep_dir.name
            mapping[ep_id] = ep_dir
        TransitionDataset._ID_MAPS[key] = mapping
        return mapping

    def _locate(self, episode_id: str) -> Path:
        mapping = self._id_map()
        if episode_id in mapping:
            return mapping[episode_id]
        matches = list(self.data_root.glob("offset_*mm/tilt_*deg/" + episode_id))
        if len(matches) == 1:
            return matches[0]
        raise FileNotFoundError("episode %s not found under %s (%d ids indexed)" % (
            episode_id, self.data_root, len(mapping)))

    @property
    def episode_ids(self):
        return [e["episode_id"] for e in self.episodes]

    @property
    def episode_success(self):
        return np.array([e["success"] for e in self.episodes], dtype=bool)

    def transition_episode_index(self) -> np.ndarray:
        return np.array([ep for ep, _t in self.index], dtype=np.int64)

    def transition_step_index(self) -> np.ndarray:
        return np.array([t for _ep, t in self.index], dtype=np.int64)

    def is_terminal(self) -> np.ndarray:
        return np.array(self.terminal_flags, dtype=bool)

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, i: int) -> dict:
        ep_idx, t = self.index[i]
        ep = self.episodes[ep_idx]
        item = {
            "index": torch.tensor(i, dtype=torch.long),
            "episode_index": torch.tensor(ep_idx, dtype=torch.long),
            "step": torch.tensor(t, dtype=torch.long),
            "proprio": torch.from_numpy(ep["proprio"][t].copy()),
            "action": torch.from_numpy(ep["action"][t].copy()),
            "target": torch.from_numpy(ep["targets"][t].copy()),
            "terminal": torch.tensor(bool(t == ep["states"] - 2)),
        }
        if ep["visual"] is not None:
            item["visual"] = ep["visual"][t].to(torch.float32)
        return item


# --------------------------------------------------------------------------- stats
def compute_norm_stats(dataset: TransitionDataset) -> dict:
    """Input/target statistics from the TRAIN split only (never from val/test)."""
    proprio = np.concatenate([e["proprio"][:-1] for e in dataset.episodes], axis=0)
    action = np.concatenate([e["action"] for e in dataset.episodes], axis=0)
    target = np.concatenate([e["targets"] for e in dataset.episodes], axis=0)
    stats = {
        "proprio_mean": proprio.mean(axis=0).tolist(),
        "proprio_std": (proprio.std(axis=0) + 1e-6).tolist(),
        "action_mean": action.mean(axis=0).tolist(),
        "action_std": (action.std(axis=0) + 1e-6).tolist(),
        "target_mean": target.mean(axis=0).tolist(),
        "target_std": (target.std(axis=0) + 1e-6).tolist(),
        "samples": int(target.shape[0]),
        "visual_mean": None,
        "visual_std": None,
    }
    if dataset.load_visual:
        n = 0
        dim = int(dataset.episodes[0]["visual"].shape[-1])
        sum_vec = torch.zeros(dim, dtype=torch.float64)
        sum_sq_vec = torch.zeros(dim, dtype=torch.float64)
        for ep in dataset.episodes:
            # float32 input, float64 accumulation: the visual tensor is 3.4 GB, so a
            # full float64 copy is not affordable
            flat = ep["visual"][:-1].float().reshape(-1, dim)
            sum_vec += flat.sum(dim=0, dtype=torch.float64)
            sum_sq_vec += (flat ** 2).sum(dim=0, dtype=torch.float64)
            n += flat.shape[0]
        mean = sum_vec / n
        var = (sum_sq_vec / n) - mean ** 2
        stats["visual_mean"] = mean.tolist()
        stats["visual_std"] = (torch.sqrt(torch.clamp(var, min=1e-12)) + 1e-6).tolist()
    return stats
