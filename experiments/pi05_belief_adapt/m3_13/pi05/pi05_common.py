#!/usr/bin/env python3
"""M3.13 - shared plumbing for the real A1 (pi05 + LoRA) online inference chain.

Everything that decides *what the model sees* lives here, so that the single-shot inference
(T2), the decode proof (T3) and the closed loop (T4) cannot drift apart.

The observation is built with the OFFICIAL OpenPI transform objects, in the exact order that
openpi.policies.policy_config.create_trained_policy uses, and with the project's own official
ZERITH adapter (pi05_zerith.ZerithInputs / ZerithOutputs) imported - never re-implemented:

    InjectDefaultPrompt(prompt)
    ZerithInputs(model_type=PI05, camera_slots=("cam_a","cam_b"))
    Normalize(norm_stats, use_quantiles=True)          # pi05 -> quantile normalisation
    ResizeImages(224, 224)
    TokenizePrompt(PaligemmaTokenizer(200), discrete_state_input=True)
    PadStatesAndActions(32)

output side:
    Unnormalize(norm_stats, use_quantiles=True)
    ZerithOutputs(action_dim=6)

Contract (verified against the pinned checkout and the recorded data, see the report):
    state  30-D  [joint_pos(7) | joint_vel(7) | fingertip_quat(4) | ee_linvel(3) | ee_angvel(3) | prev_actions(6)]
    action  6-D  environment action units; env multiplies by 0.02 m / 0.097 rad per unit
    images      base_0_rgb <- cam_a, left_wrist_0_rgb <- cam_b, right_wrist_0_rgb masked out
    prompt      "insert the peg into the hole"  (the LeRobot task string of the A1 training set)
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import numpy as np

HOME = Path(os.path.expanduser("~"))
BELIEF = HOME / "experiments/pi05_belief_adapt"
ADAPTER_CFG = HOME / "experiments/pi05_zerith_adapter/configs"
ASSETS_DIR = HOME / "experiments/pi05_zerith_workspace/assets"
NORM_STATS_DIR = ASSETS_DIR / "pi05_belief_zerith/zerith_m3_11_0"
CKPT_DIR = BELIEF / "checkpoints/pi05_belief_zerith/lora_a1_best"

ZERITH_STATE_DIM = 30
ZERITH_ACTION_DIM = 6
MODEL_ACTION_DIM = 32
ACTION_HORIZON = 15
IMAGE_KEYS = ("base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb")
TRAIN_PROMPT = "insert the peg into the hole"

# The A1 training data cameras (m3_11_0/collect_rgbd.py & m3_12_1/collect_active_probe.py).
CAM_AZIMUTH_DEG = (-55.0, 55.0)
CAM_ELEV_DEG = 35.0
CAM_RADIUS = 0.26
CAM_FOV_DEG = 45.2
CAM_FOCAL = 24.0
TARGET_XYZ = (0.6, 0.0, 0.075)
CAM_NAMES = ("cam_a", "cam_b")

STATE_LAYOUT = (
    ("joint_pos", 0, 7),
    ("joint_vel", 7, 14),
    ("fingertip_quat", 14, 18),
    ("ee_linvel", 18, 21),
    ("ee_angvel", 21, 24),
    ("prev_actions", 24, 30),
)


def ensure_paths():
    for p in (str(BELIEF / "scripts"), str(BELIEF / "configs"), str(ADAPTER_CFG)):
        if p not in sys.path:
            sys.path.insert(0, p)


def openpi_imports():
    """Import the pinned official code + the project adapter.  Returns a namespace."""
    ensure_paths()
    import openpi.transforms as T
    import openpi.shared.normalize as N
    import openpi.models.model as M
    import openpi.models.tokenizer as TK
    import pi05_zerith as Z  # the official ZERITH adapter (unchanged)
    return {"T": T, "N": N, "M": M, "TK": TK, "Z": Z}


def load_norm_stats():
    ns = openpi_imports()
    return ns["N"].load(NORM_STATS_DIR)


def build_transforms(model_config=None):
    """The official transform chain, built from the official classes."""
    ns = openpi_imports()
    T, TK, Z = ns["T"], ns["TK"], ns["Z"]
    norm_stats = load_norm_stats()
    tok = TK.PaligemmaTokenizer(getattr(model_config, "max_token_len", 200))
    discrete = bool(getattr(model_config, "discrete_state_input", True))
    action_dim = int(getattr(model_config, "action_dim", MODEL_ACTION_DIM))

    inputs = [
        T.InjectDefaultPrompt(TRAIN_PROMPT),
        Z.ZerithInputs(model_type=ns["M"].ModelType.PI05, camera_slots=("cam_a", "cam_b")),
        T.Normalize(norm_stats, use_quantiles=True),
        T.InjectDefaultPrompt(None),
        T.ResizeImages(224, 224),
        T.TokenizePrompt(tok, discrete_state_input=discrete),
        T.PadStatesAndActions(action_dim),
    ]
    outputs = [
        T.Unnormalize(norm_stats, use_quantiles=True),
        Z.ZerithOutputs(action_dim=ZERITH_ACTION_DIM),
    ]
    return inputs, outputs, norm_stats


def apply(transforms, data):
    for t in transforms:
        data = t(data)
    return data


def build_model_input(state30, rgb_cam_a, rgb_cam_b, prompt=TRAIN_PROMPT,
                      model_config=None, transforms=None):
    """Real observation -> the dict the model's Observation wants (numpy, unbatched)."""
    ns = openpi_imports()
    if transforms is None:
        transforms, _out, _ns = build_transforms(model_config)
    state30 = np.asarray(state30, dtype=np.float32).reshape(-1)
    if state30.shape[-1] != ZERITH_STATE_DIM:
        raise ValueError(f"state must be {ZERITH_STATE_DIM}-D, got {state30.shape}")
    data = {
        "observation/state": state30,
        "observation/images/cam_a": rgb_cam_a,
        "observation/images/cam_b": rgb_cam_b,
        "prompt": prompt,
    }
    out = apply(transforms, data)
    return out


def to_observation(d, ns=None):
    """Dict -> openpi Observation with a leading batch dimension of 1, as jax arrays."""
    import jax.numpy as jnp

    ns = ns or openpi_imports()
    # the training data loader collates the per-sample python bools of image_mask into arrays;
    # for a single real observation we must do it here or Observation's type hint rejects them
    d = dict(d)
    d["image_mask"] = {k: np.asarray(v, dtype=bool) for k, v in d["image_mask"].items()}
    d["state"] = np.asarray(d["state"], dtype=np.float32)
    obs = ns["M"].Observation.from_dict(d)
    obs = ns["M"].Observation(
        images={k: jnp.asarray(v)[None] for k, v in obs.images.items()},
        image_masks={k: jnp.asarray(v)[None] for k, v in obs.image_masks.items()},
        state=jnp.asarray(obs.state)[None],
        tokenized_prompt=jnp.asarray(obs.tokenized_prompt)[None],
        tokenized_prompt_mask=jnp.asarray(obs.tokenized_prompt_mask)[None],
    )
    return obs


def decode_output(model_actions, outputs, state=None):
    """(15, 32) model output -> (15, 6) env action units, via the official Unnormalize + adapter.

    openpi.transforms.Unnormalize is constructed with strict=True and therefore wants EVERY key of
    the norm stats present in the dict.  The official Policy passes the full input dict merged with
    {"actions": ...}, so "state" is always there.  When only the actions are wanted we still have to
    supply a state of the right width; the per-key transform is independent, so the actions are
    bit-identical either way.  A real state is used whenever the caller has one.
    """
    payload = {"actions": np.asarray(model_actions)}
    payload["state"] = (np.zeros(ZERITH_STATE_DIM, dtype=np.float32) if state is None
                        else np.asarray(state, dtype=np.float32))
    return apply(outputs, payload)["actions"]


# ------------------------------------------------------------------ recorded real data
def load_recorded_episode(episode_dir):
    """The real M3.12.1 observation: proprio (T,30), real 384x384 cam_a/cam_b JPEGs."""
    from PIL import Image

    episode_dir = Path(episode_dir)
    z = np.load(episode_dir / "arrays.npz", allow_pickle=True)
    meta = json.loads((episode_dir / "meta.json").read_text(encoding="utf-8"))
    n = int(z["proprio"].shape[0])
    rgb = {}
    for cam in CAM_NAMES:
        files = sorted((episode_dir / "rgb" / cam).glob("*.jpg"))
        if len(files) != n:
            raise ValueError(f"{cam}: {len(files)} frames vs {n} proprio rows")
        rgb[cam] = files
    return {"npz": z, "meta": meta, "n": n, "rgb_files": rgb, "dir": episode_dir}


def read_rgb(path):
    from PIL import Image

    return np.ascontiguousarray(np.asarray(Image.open(path).convert("RGB"), dtype=np.uint8))


def state_of(z, t):
    """proprio row t exactly as recorded (30-D, contract order)."""
    return np.asarray(z["proprio"][int(t)], dtype=np.float32)