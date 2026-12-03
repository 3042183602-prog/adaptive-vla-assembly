"""PI05-ZERITH-ADAPT-0 - pi0.5 data adapter for the ZERITH-H1-PRO peg-in-hole data.

This module ADDS a configuration; it does not modify the official OpenPI package.  Everything it uses
is the official mechanism, imported as-is:

    transforms.RepackTransform      - rename dataset keys to the observation keys of our pipeline
    transforms.Group                - input/output transform groups
    ModelTransformFactory           - the official model transforms (ResizeImages(224,224),
                                      TokenizePrompt(discrete_state_input=True),
                                      PadStatesAndActions(action_dim)) -> the zero padding of state
                                      and action to 32 dims is done by the OFFICIAL transform, not by
                                      us and not by the dataset
    transforms.Normalize/Unnormalize - official normalization (quantile for pi05)
    DataConfigFactory.create_base_config - official base data config

Contract facts encoded here (all verified in results/audit_m3_11.json, see feature_contract.json and
action_contract.json):

  state   30-D  [joint_pos(7) | joint_vel(7) | fingertip_quat(4) | ee_linvel(3) | ee_angvel(3) |
                 prev_actions(6)]   -- prev_actions are the EMA actions at the SAME step index
  action   6-D  world-frame position/rotation TARGET INCREMENT, 0.02 m and 0.097 rad per unit,
                filtered by the environment EMA (alpha=0.2); dims [3] and [4] are overwritten by the
                environment every control step and therefore carry no authority; there is no
                gripper action. This is NOT the 8-D DROID action and is never mapped from it.
  control  15 Hz (step_dt = 1/15 s), physics 120 Hz with decimation 8.
  cameras  cam_a (azimuth -55 deg) and cam_b (+55 deg), both EXTERIOR; neither is a wrist camera.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Sequence

import einops
import numpy as np

import openpi.models.model as _model
import openpi.policies.policy_config as _policy_config
import openpi.transforms as _transforms
from openpi.models import model as _model_mod
from openpi.training import config as _config

# --------------------------------------------------------------------------- ZERITH contract
ZERITH_STATE_DIM = 30
ZERITH_ACTION_DIM = 6
ZERITH_CONTROL_HZ = 15.0
ZERITH_STATE_LAYOUT = (
    ("joint_pos", 0, 7, "rad", "Franka arm joint positions, 7 joints, in the IsaacLab URDF order"),
    ("joint_vel", 7, 14, "rad/s", "arm joint velocities, same joint order, finite-differenced by the env"),
    ("fingertip_quat", 14, 18, "quaternion xyzw, unit norm", "gripper fingertip midpoint orientation in the world frame"),
    ("ee_linvel", 18, 21, "m/s", "fingertip midpoint linear velocity, world frame"),
    ("ee_angvel", 21, 24, "rad/s", "fingertip midpoint angular velocity, world frame"),
    ("prev_actions", 24, 30, "EMA action units", "the 6-D action the environment applied at the PREVIOUS control step (post-EMA)"),
)
ZERITH_ACTION_LAYOUT = (
    ("pos_x", 0, "world x", 0.02, False, "position target increment, live"),
    ("pos_y", 1, "world y", 0.02, False, "position target increment, live but pinned at +-1 for 83% of the seated steps"),
    ("pos_z", 2, "world z", 0.02, False, "position target increment, live but pinned at +-1 for 97% of the steps"),
    ("rot_roll", 3, "-", 0.097, True, "INERT: the environment overwrites roll to pi every control step"),
    ("rot_pitch", 4, "-", 0.097, True, "INERT: the environment overwrites pitch to 0 every control step"),
    ("rot_yaw", 5, "world z", 0.097, False, "yaw increment, the only rotational channel that acts"),
)

# dataset feature names produced by scripts/convert_m3_11_to_lerobot.py
FEATURE_IMAGES = ("observation.images.cam_a", "observation.images.cam_b")
FEATURE_STATE = "observation.state"
FEATURE_ACTION = "action"


def _parse_image(image) -> np.ndarray:
    """Same convention as the official droid/libero policies: accept HWC or CHW, float or uint8."""
    image = np.asarray(image)
    if np.issubdtype(image.dtype, np.floating):
        image = (255 * image).astype(np.uint8)
    if image.shape[0] == 3:
        image = einops.rearrange(image, "c h w -> h w c")
    return image


@dataclasses.dataclass(frozen=True)
class ZerithInputs(_transforms.DataTransformFn):
    """Dataset/observation dict -> the model observation dict.

    The model has three image slots.  ZERITH has two cameras and BOTH are exterior views, so:
      base_0_rgb      <- cam_a  (azimuth -55 deg, 35 deg elevation)
      left_wrist_0_rgb<- cam_b  (azimuth +55 deg)   [slot reused; NOT a wrist camera]
      right_wrist_0_rgb<- zeros, masked out
    The slot is a learned positional role, not a claim about where the camera is mounted.  Set
    camera_slots=("cam_a", None) to feed a single view with the wrist slot masked instead.
    """

    model_type: _model_mod.ModelType
    camera_slots: tuple[str | None, str | None] = ("cam_a", "cam_b")

    def __call__(self, data: dict) -> dict:
        if self.model_type not in (_model_mod.ModelType.PI0, _model_mod.ModelType.PI05):
            raise ValueError(f"ZERITH adapter supports PI0/PI05, got {self.model_type}")

        state = np.asarray(data["observation/state"], dtype=np.float32).reshape(-1)
        if state.shape[-1] != ZERITH_STATE_DIM:
            raise ValueError(f"state must be {ZERITH_STATE_DIM}-D, got {state.shape[-1]}")

        def slot(name):
            if name is None:
                return None
            d = data
            # accept both the nested "observation/images/<cam>" form and the flat repacked form
            key = f"observation/images/{name}"
            if key in d:
                return _parse_image(d[key])
            raise KeyError(f"missing image key {key}")

        a = slot(self.camera_slots[0])
        b = slot(self.camera_slots[1]) if len(self.camera_slots) > 1 else None
        base = np.zeros((224, 224, 3), dtype=np.uint8) if a is None else a
        if b is None:
            left, left_mask = np.zeros_like(base), False
        else:
            left, left_mask = b, True
        right = np.zeros_like(base)

        names = ("base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb")
        images = (base, left, right)
        masks = (a is not None, left_mask, False)

        inputs = {
            "state": state,
            "image": dict(zip(names, images, strict=True)),
            "image_mask": dict(zip(names, masks, strict=True)),
        }
        if "actions" in data:
            inputs["actions"] = np.asarray(data["actions"], dtype=np.float32)
        if "prompt" in data:
            p = data["prompt"]
            inputs["prompt"] = p.decode("utf-8") if isinstance(p, bytes) else p
        return inputs


@dataclasses.dataclass(frozen=True)
class ZerithOutputs(_transforms.DataTransformFn):
    """Model output -> ZERITH action, i.e. exactly the 6 physical channels, no padding.

    The model emits (action_horizon, action_dim=32).  Only the first ZERITH_ACTION_DIM columns are
    real; the rest is the zero padding inserted by PadStatesAndActions.  Truncating here is what
    guarantees that a prediction can be fed straight back to the ZERITH control interface in its
    original units (target increments at 0.02 m / 0.097 rad per unit), with no rescaling.
    """

    action_dim: int = ZERITH_ACTION_DIM

    def __call__(self, data: dict) -> dict:
        actions = np.asarray(data["actions"])
        return {"actions": actions[..., : self.action_dim]}


@dataclasses.dataclass(frozen=True)
class LeRobotZerithDataConfig(_config.DataConfigFactory):
    """LeRobot dataset of the M3.11.0 ZERITH peg-in-hole data -> pi0.5 training tensors."""

    repo_id: str = "zerith/m3_11_0_peg_in_hole_smoke"
    camera_slots: tuple[str | None, str | None] = ("cam_a", "cam_b")
    # Norm stats live under assets/<config name>/<asset_id>/norm_stats.json (official layout).
    # They are computed from the TRAINING split only - see scripts/compute_norm_stats.py.
    asset_id: str = "zerith_m3_11_0"
    # The LeRobot feature that holds the action chunk; the loader builds delta_timestamps on it.
    action_sequence_keys: Sequence[str] = (FEATURE_ACTION,)

    @dataclasses.dataclass(frozen=True)
    class _Repack(_transforms.DataTransformFn):
        def __call__(self, data: dict) -> dict:
            out = {
                "observation/state": np.asarray(data[FEATURE_STATE], dtype=np.float32),
                "observation/images/cam_a": data[FEATURE_IMAGES[0]],
                "observation/images/cam_b": data[FEATURE_IMAGES[1]],
                "prompt": data["prompt"],
            }
            if FEATURE_ACTION in data:
                out["actions"] = np.asarray(data[FEATURE_ACTION], dtype=np.float32)
            return out

    def create(self, assets_dirs, model_config):
        repack = _transforms.Group(inputs=[self._Repack()])
        data_transforms = _transforms.Group(
            inputs=[ZerithInputs(model_type=model_config.model_type,
                                 camera_slots=self.camera_slots)],
            outputs=[ZerithOutputs()],
        )
        model_transforms = _config.ModelTransformFactory()(model_config)
        # The asset_id must be set on the AssetsConfig BEFORE create_base_config runs, because that is
        # where the official code loads assets/<config>/<asset_id>/norm_stats.json.  Setting it
        # afterwards leaves base_config.norm_stats as None and the official loader then refuses to
        # build a batch.
        factory = dataclasses.replace(self, assets=_config.AssetsConfig(asset_id=self.asset_id))
        base = factory.create_base_config(assets_dirs, model_config)
        # prompt_from_task: the official loader injects "prompt" from the LeRobot task index, exactly
        # as it does for DROID/LIBERO.  Without it the repack below has no "prompt" to read.
        base = dataclasses.replace(base, prompt_from_task=True)
        if base.norm_stats is None:
            raise FileNotFoundError(
                "norm stats not found under %s/%s - run scripts/compute_norm_stats.py first"
                % (assets_dirs, self.asset_id))
        return dataclasses.replace(
            base,
            repack_transforms=repack,
            data_transforms=data_transforms,
            model_transforms=model_transforms,
            action_sequence_keys=self.action_sequence_keys,
        )


def build_train_config(name: str = "pi05_zerith", *, repo_id: str, action_horizon: int = 15,
                       camera_slots: tuple[str | None, str | None] = ("cam_a", "cam_b")):
    """A pi0.5 TrainConfig for ZERITH.  The model config is the official Pi0Config(pi05=True)."""
    from openpi.models import pi0_config

    return _config.TrainConfig(
        name=name,
        model=pi0_config.Pi0Config(pi05=True, action_horizon=action_horizon),
        data=LeRobotZerithDataConfig(repo_id=repo_id, camera_slots=camera_slots),
    )
