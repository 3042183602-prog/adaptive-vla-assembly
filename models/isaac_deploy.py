"""Isaac Lab closed-loop inference adapter for the real-data vision policy.

This module is the deployment boundary. It does not create a new policy or
train anything. It loads a checkpoint produced by train_real.py, applies the
same ObservationPreprocessor used in training, builds an observable-only
proprio vector from the official Factory environment, denormalizes the action,
and steps Isaac Lab.

Official contract verified against Isaac Lab release/3.0.0:
- source: source/isaaclab_tasks/isaaclab_tasks/contrib/factory/factory_env.py
- action: Box(6), unbounded. Policy values are normalized end-effector
  displacements: xyz * 0.02 m and axis-angle * 0.097 rad, then env-side EMA
  (0.2) and position-target clipping relative to the fixed asset (+/-0.05 m).
- policy observation: 19 dimensions, ordered as
  fingertip_pos_rel_fixed[3], fingertip_quat[4], ee_linvel[3],
  ee_angvel[3], prev_actions[6].

Privilege boundary: fingertip_pos_rel_fixed (obs[0:3]) is ground-truth
relative pose to the fixed asset and is deliberately NOT fed to the vision
policy. The deployment proprio vector uses joint_pos, joint_vel,
fingertip_quat, ee_linvel, ee_angvel, and prev_actions only. Privileged state
may still be logged for diagnostics, but never passed to model.forward().
"""

from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
from torch import Tensor

from preprocessing import ObservationPreprocessor
from vision_policy import VisionProprioPolicy

OFFICIAL_TASK = "IsaacContrib-Factory-PegInsert-Direct"
OFFICIAL_SOURCE = (
    "https://github.com/isaac-sim/IsaacLab/blob/release/3.0.0/"
    "source/isaaclab_tasks/isaaclab_tasks/contrib/factory/factory_env.py"
)
OFFICIAL_ACTION_CONTRACT: dict[str, Any] = {
    "task": OFFICIAL_TASK,
    "source": OFFICIAL_SOURCE,
    "action_dim": 6,
    "action_space": "gymnasium.spaces.Box(shape=(N, 6), low=-inf, high=inf)",
    "policy_observation_dim": 19,
    "policy_observation_layout": [
        "fingertip_pos_rel_fixed:0:3",
        "fingertip_quat:3:7",
        "ee_linvel:7:10",
        "ee_angvel:10:13",
        "prev_actions:13:19",
    ],
    "position_action_threshold_m": [0.02, 0.02, 0.02],
    "rotation_action_threshold_rad": [0.097, 0.097, 0.097],
    "ema_factor": 0.2,
    "pos_action_bounds_m": [0.05, 0.05, 0.05],
    "semantics": (
        "first 3 values are normalized position displacements: action * 0.02 m; "
        "last 3 values are normalized axis-angle displacements: action * 0.097 rad; "
        "the env applies EMA(0.2) and clips the position target relative to the "
        "fixed asset to +/-0.05 m"
    ),
    "privileged_observation_slices_excluded_from_policy_input": [
        "fingertip_pos_rel_fixed:0:3 (ground-truth pose relative to fixed asset)"
    ],
}

# Observable-only proprio layout, 30 dimensions. This is also the dataset
# contract used by Agent 3; keep it in sync with docs/DATA_CONTRACT.md.
PROPRIO_LAYOUT: tuple[tuple[str, int], ...] = (
    ("joint_pos", 7),
    ("joint_vel", 7),
    ("fingertip_quat", 4),
    ("ee_linvel", 3),
    ("ee_angvel", 3),
    ("prev_actions", 6),
)
PROPRIO_DIM = sum(width for _, width in PROPRIO_LAYOUT)
PROPRIO_NAMES = tuple(name for name, _ in PROPRIO_LAYOUT)


def describe_proprio_layout() -> dict[str, Any]:
    """Return the exact observable proprio order used by data and deployment."""
    offset = 0
    slices = {}
    for name, width in PROPRIO_LAYOUT:
        slices[name] = {"start": offset, "end": offset + width, "width": width}
        offset += width
    return {
        "dim": PROPRIO_DIM,
        "order": PROPRIO_NAMES,
        "slices": slices,
        "excluded_privileged": ["fingertip_pos_rel_fixed"],
    }


def build_proprio_from_isaac(
    policy_obs: Tensor,
    joint_pos: Tensor,
    joint_vel: Tensor,
) -> Tensor:
    """Build the 30-D observable proprio vector from official env tensors.

    policy_obs must be the [N, 19] official actor observation. The first three
    values (fingertip_pos_rel_fixed) are never read. joint_pos/joint_vel are
    measured robot state (7 arm joints; gripper joints are not included).
    """
    if policy_obs.ndim != 2 or policy_obs.shape[1] != 19:
        raise ValueError(f"policy_obs must be [N, 19], got {tuple(policy_obs.shape)}")
    if joint_pos.ndim != 2 or joint_pos.shape[1] < 7:
        raise ValueError(f"joint_pos must be [N, >=7], got {tuple(joint_pos.shape)}")
    if joint_vel.ndim != 2 or joint_vel.shape[1] < 7:
        raise ValueError(f"joint_vel must be [N, >=7], got {tuple(joint_vel.shape)}")
    n = policy_obs.shape[0]
    if joint_pos.shape[0] != n or joint_vel.shape[0] != n:
        raise ValueError("policy_obs, joint_pos, and joint_vel batch sizes must match")
    return torch.cat(
        (
            joint_pos[:, :7],
            joint_vel[:, :7],
            policy_obs[:, 3:7],   # fingertip_quat
            policy_obs[:, 7:10],  # ee_linvel
            policy_obs[:, 10:13], # ee_angvel
            policy_obs[:, 13:19], # prev_actions (EMA-smoothed by env)
        ),
        dim=-1,
    )


def validate_action_space(env: Any, *, num_envs: int) -> None:
    """Assert the official unbounded 6-D Box contract before closing the loop."""
    space = getattr(env, "action_space", None)
    if space is None:
        raise ValueError("environment has no action_space")
    shape = tuple(getattr(space, "shape", ()) or ())
    if shape not in ((6,), (num_envs, 6)):
        raise ValueError(f"expected action space (6,) or ({num_envs}, 6), got {shape}")
    low = torch.as_tensor(space.low, dtype=torch.float32)
    high = torch.as_tensor(space.high, dtype=torch.float32)
    if not torch.isinf(low).all() or not torch.isinf(high).all():
        raise ValueError(
            "official Factory action space is unbounded; refusing a bounded space "
            f"(low={low.tolist()}, high={high.tolist()})"
        )


def validate_raw_actions(actions: Tensor, *, expected_batch: int | None = None) -> None:
    """Validate raw policy actions without clipping or renormalizing them."""
    if actions.ndim != 2 or actions.shape[-1] != 6:
        raise ValueError(f"raw actions must be [B, 6], got {tuple(actions.shape)}")
    if expected_batch is not None and actions.shape[0] != expected_batch:
        raise ValueError(f"expected batch {expected_batch}, got {actions.shape[0]}")
    if not torch.isfinite(actions).all():
        raise ValueError("raw actions contain non-finite values")


def assert_denormalization_contract(
    model: VisionProprioPolicy,
    raw_actions: Tensor,
    *,
    atol: float = 1e-6,
) -> float:
    """Check normalize/denormalize is an inverse and raw values are not clipped.

    Official Factory actions are unbounded. Any tanh/clip to [-1, 1] would be a
    deployment bug, so this deliberately allows values outside that range.
    """
    validate_raw_actions(raw_actions)
    normalized = model.normalize(raw_actions)
    recovered = model.denormalize(normalized)
    max_diff = float((recovered - raw_actions).abs().max().item())
    if not torch.allclose(recovered, raw_actions, atol=atol, rtol=0.0):
        raise ValueError(f"action denormalization is not inverse; max diff={max_diff}")
    if float(raw_actions.abs().max().item()) > 1.0 and float(recovered.abs().max().item()) <= 1.0:
        raise ValueError("action values appear to have been clipped to [-1, 1]")
    return max_diff


def extract_rgb_batch(env: Any, camera_name: str, *, render: bool = True) -> Tensor:
    """Read a TiledCamera RGB batch as uint8 [N, 3, H, W].

    The environment config must include a camera sensor. This adapter does not
    silently invent an RGB observation when the camera is missing.
    """
    if render:
        sim = getattr(env.unwrapped, "sim", None)
        if sim is not None and hasattr(sim, "render"):
            sim.render()
    scene = getattr(env.unwrapped, "scene", None)
    if scene is None:
        raise ValueError("environment has no scene; cannot read camera")
    try:
        camera = scene[camera_name]
    except Exception as exc:
        raise KeyError(
            f"camera sensor {camera_name!r} not found in scene. "
            "Agent 2 must inject a TiledCamera at >=256x256 before deployment."
        ) from exc
    output = getattr(getattr(camera, "data", None), "output", None)
    if not isinstance(output, Mapping) or "rgb" not in output:
        raise ValueError(f"camera {camera_name!r} has no data.output['rgb']")
    rgb = output["rgb"]
    if rgb.ndim != 4:
        raise ValueError(f"camera rgb must be [N, H, W, C], got {tuple(rgb.shape)}")
    if rgb.shape[-1] == 4:
        rgb = rgb[..., :3]
    if rgb.shape[-1] != 3:
        raise ValueError(f"camera rgb must have 3 or 4 channels, got {rgb.shape[-1]}")
    if rgb.dtype != torch.uint8:
        rgb = rgb.clamp(0, 255).to(torch.uint8)
    return rgb.permute(0, 3, 1, 2).contiguous()


def unwrap_policy_obs(obs: Any) -> Tensor:
    """Normalize reset/step outputs to the official [N, 19] actor tensor."""
    if isinstance(obs, tuple) and len(obs) == 2:
        obs = obs[0]
    if isinstance(obs, Mapping) and "policy" in obs:
        obs = obs["policy"]
    if not torch.is_tensor(obs):
        obs = torch.as_tensor(obs)
    if obs.ndim != 2 or obs.shape[1] != 19:
        raise ValueError(f"policy observation must be [N, 19], got {tuple(obs.shape)}")
    return obs


@torch.no_grad()
def policy_action(
    model: VisionProprioPolicy,
    preprocessor: ObservationPreprocessor,
    images: Tensor,
    policy_obs: Tensor,
    joint_pos: Tensor,
    joint_vel: Tensor,
    *,
    instruction_id: int = 0,
    device: torch.device | str = "cpu",
) -> Tensor:
    """One closed-loop inference step: obs -> preprocessing -> raw action.

    Both training and deployment call preprocessor.process_images() and
    preprocessor.process_proprio(); there is no second resize/normalization
    implementation in this file.
    """
    model.eval()
    model.to(device)
    images = images.to(device)
    policy_obs = policy_obs.to(device)
    joint_pos = joint_pos.to(device)
    joint_vel = joint_vel.to(device)
    if images.shape[0] != policy_obs.shape[0]:
        raise ValueError("image and policy observation batch sizes must match")
    proprio = build_proprio_from_isaac(policy_obs, joint_pos, joint_vel)
    if proprio.shape[1] != model.proprio_dim:
        raise ValueError(
            f"deployment proprio dim {proprio.shape[1]} != model proprio_dim {model.proprio_dim}"
        )
    if proprio.shape[1] != preprocessor.proprio_dim:
        raise ValueError(
            f"deployment proprio dim {proprio.shape[1]} != preprocessing dim {preprocessor.proprio_dim}"
        )
    model_images = preprocessor.process_images(images) if model.use_vision else None
    model_proprio = preprocessor.process_proprio(proprio) if model.use_proprio else None
    instruction_ids = torch.full(
        (images.shape[0],), int(instruction_id), dtype=torch.long, device=device
    )
    normalized = model(model_images, model_proprio, instruction_ids)
    raw = model.denormalize(normalized)
    validate_raw_actions(raw, expected_batch=images.shape[0])
    return raw


def load_deployment_checkpoint(
    path: str | Path,
    *,
    device: torch.device | str = "cpu",
) -> tuple[VisionProprioPolicy, ObservationPreprocessor, dict[str, Any]]:
    """Load a train_real.py checkpoint and enforce its preprocessing contract."""
    payload = torch.load(Path(path), map_location=device, weights_only=False)
    if not isinstance(payload, dict):
        raise TypeError("checkpoint must contain a dictionary")
    for key in ("model_config", "model_state_dict", "preprocessing", "action_stats"):
        if key not in payload:
            raise KeyError(f"checkpoint missing {key!r}; use train_real.py, not smoke ckpt")
    model = VisionProprioPolicy(**payload["model_config"])
    model.load_state_dict(payload["model_state_dict"])
    model.to(device)
    model.eval()
    stats = payload["action_stats"]
    model.set_action_stats(stats["mean"], stats["std"])
    preprocessor = ObservationPreprocessor.from_dict(payload["preprocessing"])
    if preprocessor.proprio_dim != model.proprio_dim:
        raise ValueError(
            f"checkpoint preprocessing proprio_dim {preprocessor.proprio_dim} "
            f"does not match model {model.proprio_dim}"
        )
    if preprocessor.image_size != model.image_size:
        raise ValueError(
            f"checkpoint image_size {preprocessor.image_size} "
            f"does not match model {model.image_size}"
        )
    return model, preprocessor, payload


def create_isaac_env(
    *,
    task: str = OFFICIAL_TASK,
    num_envs: int = 1,
    device: str = "cuda:0",
    headless: bool = True,
    enable_cameras: bool = True,
) -> tuple[Any, Any]:
    """Build the official Factory env. Imports Isaac Lab only when called."""
    try:
        from isaaclab.app import AppLauncher
    except ImportError as exc:
        raise RuntimeError(
            "Isaac Lab is not installed on this machine. Run deploy only on the GPU host."
        ) from exc
    launcher = AppLauncher({"headless": bool(headless), "enable_cameras": bool(enable_cameras)})
    app = launcher.app
    try:
        import gymnasium as gym
        import isaaclab_tasks  # noqa: F401
        from isaaclab_tasks.utils import parse_env_cfg

        env_cfg = parse_env_cfg(task, device=device, num_envs=num_envs)
        env = gym.make(task, cfg=env_cfg)
        return env, launcher
    except Exception:
        try:
            app.close()
        finally:
            raise


def _step_success(info: Any) -> bool:
    if not isinstance(info, Mapping):
        return False
    for key in ("logs_rew_curr_success", "success"):
        if key in info:
            try:
                return bool(float(torch.as_tensor(info[key]).reshape(-1)[0]) > 0)
            except Exception:
                pass
    log = info.get("log")
    if isinstance(log, Mapping) and "Metrics/success_rate" in log:
        try:
            return bool(float(torch.as_tensor(log["Metrics/success_rate"]).reshape(-1)[0]) > 0)
        except Exception:
            pass
    return False


def run_isaac_rollout(
    *,
    model: VisionProprioPolicy,
    preprocessor: ObservationPreprocessor,
    env: Any,
    episodes: int,
    max_steps: int,
    camera_name: str = "tiled_camera",
    instruction_id: int = 0,
    device: str = "cuda:0",
) -> dict[str, Any]:
    """Run closed-loop episodes and return measured, non-fabricated metrics."""
    if episodes < 1 or max_steps < 1:
        raise ValueError("episodes and max_steps must be positive")
    validate_action_space(env, num_envs=int(getattr(env.unwrapped, "num_envs", 1)))
    result: dict[str, Any] = {
        "task": OFFICIAL_TASK,
        "camera_name": camera_name,
        "episodes": [],
        "action_contract": OFFICIAL_ACTION_CONTRACT,
        "proprio_layout": describe_proprio_layout(),
    }
    for ep in range(episodes):
        obs, info = env.reset()
        episode_success = False
        reward_sum = 0.0
        steps = 0
        max_abs_action = 0.0
        last_info: Any = info
        for _ in range(max_steps):
            policy_obs = unwrap_policy_obs(obs)
            images = extract_rgb_batch(env, camera_name)
            joint_pos = env.unwrapped.joint_pos
            joint_vel = env.unwrapped.joint_vel
            actions = policy_action(
                model,
                preprocessor,
                images,
                policy_obs,
                joint_pos,
                joint_vel,
                instruction_id=instruction_id,
                device=device,
            )
            max_abs_action = max(max_abs_action, float(actions.abs().max().item()))
            obs, reward, terminated, truncated, info = env.step(actions)
            reward_sum += float(torch.as_tensor(reward).reshape(-1)[0].item())
            steps += 1
            episode_success = episode_success or _step_success(info)
            last_info = info
            done = bool(torch.as_tensor(terminated).reshape(-1)[0].item()) or bool(
                torch.as_tensor(truncated).reshape(-1)[0].item()
            )
            if done:
                break
        result["episodes"].append(
            {
                "episode": ep,
                "steps": steps,
                "reward": reward_sum,
                "success": episode_success,
                "max_abs_raw_action": max_abs_action,
                "last_info": {
                    key: float(torch.as_tensor(value).reshape(-1)[0].item())
                    for key, value in (last_info.items() if isinstance(last_info, Mapping) else [])
                    if torch.is_tensor(value) or isinstance(value, (int, float))
                },
            }
        )
    result["success_rate"] = sum(1 for ep in result["episodes"] if ep["success"]) / episodes
    result["mean_reward"] = sum(ep["reward"] for ep in result["episodes"]) / episodes
    return result


def self_test() -> dict[str, Any]:
    """CPU-only checks for preprocessing, privilege isolation, and action inverse."""
    torch.manual_seed(0)
    preprocessor = ObservationPreprocessor.from_train_stats(
        image_size=64,
        proprio_mean=torch.zeros(PROPRIO_DIM),
        proprio_std=torch.ones(PROPRIO_DIM),
    )
    model = VisionProprioPolicy(image_size=64, proprio_dim=PROPRIO_DIM, num_instructions=4)
    model.set_action_stats(torch.zeros(6), torch.tensor([0.8, 0.8, 0.8, 0.2, 0.2, 0.2]))
    images = torch.randint(0, 256, (2, 3, 256, 256), dtype=torch.uint8)
    policy_obs = torch.randn(2, 19)
    joint_pos = torch.randn(2, 9)
    joint_vel = torch.randn(2, 9)
    action = policy_action(
        model, preprocessor, images, policy_obs, joint_pos, joint_vel, instruction_id=0
    )
    validate_raw_actions(action, expected_batch=2)
    action_roundtrip = assert_denormalization_contract(
        model, torch.tensor([[0.5, -0.7, 1.2, 0.1, -0.3, 2.0]])
    )
    privileged_changed = policy_obs.clone()
    privileged_changed[:, 0:3] += 100.0
    proprio_a = build_proprio_from_isaac(policy_obs, joint_pos, joint_vel)
    proprio_b = build_proprio_from_isaac(privileged_changed, joint_pos, joint_vel)
    privilege_isolated = bool(torch.equal(proprio_a, proprio_b))
    if not privilege_isolated:
        raise AssertionError("privileged fingertip_pos_rel_fixed leaked into proprio")
    processed = preprocessor.process_images(images)
    if tuple(processed.shape) != (2, 3, 64, 64):
        raise AssertionError(f"image preprocessing shape mismatch: {tuple(processed.shape)}")

    class _FakeSpace:
        shape = (1, 6)
        low = torch.full((1, 6), -float("inf"))
        high = torch.full((1, 6), float("inf"))

    class _FakeEnv:
        action_space = _FakeSpace()

    validate_action_space(_FakeEnv(), num_envs=1)
    return {
        "self_test": "PASS",
        "proprio_dim": PROPRIO_DIM,
        "image_input_shape": list(images.shape),
        "image_processed_shape": list(processed.shape),
        "action_shape": list(action.shape),
        "action_roundtrip_max_abs_diff": action_roundtrip,
        "privileged_slice_isolated": privilege_isolated,
        "official_unbounded_action_space_checked": True,
        "action_contract": OFFICIAL_ACTION_CONTRACT,
        "proprio_layout": describe_proprio_layout(),
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Isaac Lab closed-loop deployment for VisionPolicy")
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--task", default=OFFICIAL_TASK)
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--max-steps", type=int, default=300)
    parser.add_argument("--camera-name", default="tiled_camera")
    parser.add_argument("--instruction-id", type=int, default=0)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--output", type=Path, default=Path("deploy_metrics.json"))
    parser.add_argument("--self-test", action="store_true", help="run CPU-only contract checks")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.self_test:
        report = self_test()
        print(json.dumps(report, indent=2))
        return 0
    if args.checkpoint is None:
        raise SystemExit("--checkpoint is required unless --self-test is used")
    model, preprocessor, payload = load_deployment_checkpoint(args.checkpoint, device=args.device)
    env, launcher = create_isaac_env(task=args.task, num_envs=1, device=args.device)
    try:
        report = run_isaac_rollout(
            model=model,
            preprocessor=preprocessor,
            env=env,
            episodes=args.episodes,
            max_steps=args.max_steps,
            camera_name=args.camera_name,
            instruction_id=args.instruction_id,
            device=args.device,
        )
        report["checkpoint"] = str(args.checkpoint)
        report["checkpoint_train_step"] = payload.get("train_step")
    finally:
        try:
            env.close()
        finally:
            launcher.app.close()
    args.output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: report[k] for k in ("success_rate", "mean_reward", "task")}, indent=2))
    print(f"deploy_metrics={args.output}")
    return 0


__all__ = [
    "OFFICIAL_TASK",
    "OFFICIAL_ACTION_CONTRACT",
    "PROPRIO_LAYOUT",
    "PROPRIO_DIM",
    "PROPRIO_NAMES",
    "describe_proprio_layout",
    "build_proprio_from_isaac",
    "validate_action_space",
    "validate_raw_actions",
    "assert_denormalization_contract",
    "extract_rgb_batch",
    "unwrap_policy_obs",
    "policy_action",
    "load_deployment_checkpoint",
    "create_isaac_env",
    "run_isaac_rollout",
    "self_test",
]


if __name__ == "__main__":
    raise SystemExit(main())
