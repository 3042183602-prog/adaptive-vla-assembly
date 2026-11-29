"""Contract tests for models.real_dataset.

All fixtures are created in temporary directories.  These tests do not create,
copy, relabel, or claim the existence of a real training dataset.
"""

from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from models.real_dataset import (  # noqa: E402
    PROPRIO_DIM,
    PROPRIO_LAYOUT,
    PROPRIO_NAMES,
    DatasetValidationError,
    EpisodeSplits,
    RealTrajectoryDataset,
    compute_action_stats,
    compute_proprio_stats,
    describe_proprio_layout,
    load_episode_splits,
    make_episode_splits,
    validate_episode,
)


def _write_rgb(path: Path, height: int, width: int, step: int) -> None:
    array = np.empty((height, width, 3), dtype=np.uint8)
    array[..., 0] = 10 + step * 20
    array[..., 1] = 20 + step * 10
    array[..., 2] = 30 + step
    Image.fromarray(array).save(path)


def _make_episode(
    root: Path,
    episode_id: str,
    *,
    action_base: float,
    num_steps: int = 4,
    image_height: int = 256,
    image_width: int = 256,
    image_steps: int | None = None,
    with_images: bool = True,
    proprio_kind: str = "proprio",
    success: bool = True,
    instruction_id: int = 2,
    include_privileged: bool = True,
) -> None:
    episode_dir = root / episode_id
    episode_dir.mkdir(parents=True)
    action = np.full((num_steps, 6), action_base, dtype=np.float32)
    data: dict[str, np.ndarray] = {
        "action": action,
        "step": np.arange(num_steps, dtype=np.int64),
    }
    if proprio_kind == "proprio":
        data["proprio"] = np.tile(
            action_base + np.arange(5, dtype=np.float32), (num_steps, 1)
        )
    elif proprio_kind == "joint":
        data["joint_pos"] = np.arange(num_steps * 7, dtype=np.float32).reshape(num_steps, 7) + action_base
        data["joint_vel"] = np.full((num_steps, 7), action_base + 1.0, dtype=np.float32)
    else:
        raise ValueError(proprio_kind)
    if include_privileged:
        data["privileged_state"] = np.full((num_steps, 4), 1234.0, dtype=np.float32)
    np.savez_compressed(episode_dir / "arrays.npz", **data)
    (episode_dir / "meta.json").write_text(
        json.dumps(
            {
                "episode_id": episode_id,
                "success": success,
                "instruction_id": instruction_id,
            }
        ),
        encoding="utf-8",
    )
    if with_images:
        rgb_dir = episode_dir / "rgb"
        rgb_dir.mkdir()
        count = num_steps if image_steps is None else image_steps
        for step in range(count):
            _write_rgb(rgb_dir / f"frame_{step:06d}.png", image_height, image_width, step)


def _write_splits(root: Path, train: list[str], val: list[str], test: list[str]) -> None:
    (root / "splits.json").write_text(
        json.dumps({"train": train, "val": val, "test": test}),
        encoding="utf-8",
    )


class RealTrajectoryDatasetContractTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        _make_episode(self.root, "ep0", action_base=0.0, success=True, instruction_id=2)
        _make_episode(self.root, "ep1", action_base=10.0, success=False, instruction_id=3)
        _make_episode(self.root, "ep2", action_base=20.0, success=True, instruction_id=4)
        _write_splits(self.root, ["ep0"], ["ep1"], ["ep2"])

    def test_episode_level_splits_are_deterministic_and_disjoint(self) -> None:
        ids = tuple(f"ep{i}" for i in range(12))
        first = make_episode_splits(ids, seed=3)
        second = make_episode_splits(ids, seed=3)
        self.assertIsInstance(first, EpisodeSplits)
        self.assertEqual(first, second)
        self.assertEqual(set(first.all_ids), set(ids))
        self.assertEqual(len(first.all_ids), len(set(first.all_ids)))
        self.assertFalse(set(first.train) & set(first.val))
        self.assertFalse(set(first.train) & set(first.test))
        self.assertFalse(set(first.val) & set(first.test))
        self.assertTrue(first.train and first.val and first.test)

        loaded = load_episode_splits(self.root)
        self.assertEqual(loaded.train, ("ep0",))
        self.assertEqual(loaded.val, ("ep1",))
        self.assertEqual(loaded.test, ("ep2",))

        with tempfile.TemporaryDirectory() as tmp:
            manifest_only = Path(tmp)
            _write_splits(manifest_only, ["a"], ["b"], ["c"])
            parsed = load_episode_splits(manifest_only)
            self.assertEqual(parsed.train, ("a",))
            self.assertEqual(parsed.val, ("b",))
            self.assertEqual(parsed.test, ("c",))

    def test_public_proprio_contract_is_exactly_30d(self) -> None:
        self.assertEqual(PROPRIO_DIM, 30)
        self.assertEqual(
            PROPRIO_NAMES,
            (
                "joint_pos",
                "joint_vel",
                "fingertip_quat",
                "ee_linvel",
                "ee_angvel",
                "prev_actions",
            ),
        )
        self.assertEqual(
            PROPRIO_LAYOUT,
            (
                ("joint_pos", 7),
                ("joint_vel", 7),
                ("fingertip_quat", 4),
                ("ee_linvel", 3),
                ("ee_angvel", 3),
                ("prev_actions", 6),
            ),
        )
        described = describe_proprio_layout()
        self.assertEqual(described["dim"], 30)
        self.assertEqual(tuple(described["order"]), PROPRIO_NAMES)
        self.assertEqual(
            described["slices"]["prev_actions"],
            {"start": 24, "end": 30, "width": 6},
        )
        self.assertNotIn("fingertip_pos_rel_fixed", PROPRIO_NAMES)
        self.assertIn("fingertip_pos_rel_fixed", described["excluded_privileged"])

    def test_stats_cover_every_timestep_of_multi_step_episode(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            episode_dir = root / "vary"
            episode_dir.mkdir()
            action = np.array(
                [
                    [0.0, 1.0, 2.0, 3.0, 4.0, 5.0],
                    [2.0, 3.0, 4.0, 5.0, 6.0, 7.0],
                    [-1.0, 0.0, 1.0, 2.0, 3.0, 4.0],
                ],
                dtype=np.float32,
            )
            proprio = action[:, :4] + np.array([10.0, 20.0, 30.0, 40.0], dtype=np.float32)
            np.savez_compressed(
                episode_dir / "arrays.npz",
                action=action,
                proprio=proprio,
            )
            (episode_dir / "meta.json").write_text(
                json.dumps({"episode_id": "vary", "success": True}),
                encoding="utf-8",
            )
            _write_splits(root, ["vary"], [], [])
            dataset = RealTrajectoryDataset(root, "train", require_images=False)

            pairs = list(dataset.iter_action_proprio())
            self.assertEqual(len(pairs), 3)
            for step_action, step_proprio in pairs:
                self.assertEqual(step_action.shape, (6,))
                self.assertEqual(step_proprio.shape, (4,))

            action_mean, action_std = compute_action_stats(dataset)
            proprio_mean, proprio_std = compute_proprio_stats(dataset)
            expected_action_mean = action.astype(np.float64).mean(axis=0)
            expected_action_std = action.astype(np.float64).std(axis=0)
            expected_proprio_mean = proprio.astype(np.float64).mean(axis=0)
            expected_proprio_std = proprio.astype(np.float64).std(axis=0)
            self.assertTrue(
                torch.allclose(action_mean, torch.from_numpy(expected_action_mean.astype(np.float32)))
            )
            self.assertTrue(
                torch.allclose(
                    action_std,
                    torch.from_numpy(np.maximum(expected_action_std, 1e-6).astype(np.float32)),
                )
            )
            self.assertTrue(
                torch.allclose(proprio_mean, torch.from_numpy(expected_proprio_mean.astype(np.float32)))
            )
            self.assertTrue(
                torch.allclose(
                    proprio_std,
                    torch.from_numpy(np.maximum(expected_proprio_std, 1e-6).astype(np.float32)),
                )
            )


    def test_stats_use_only_the_selected_split(self) -> None:
        train = RealTrajectoryDataset(self.root, "train")
        val = RealTrajectoryDataset(self.root, "val")

        action_mean, action_std = compute_action_stats(train)
        val_mean, _ = compute_action_stats(val)
        proprio_mean, proprio_std = compute_proprio_stats(train)

        self.assertEqual(tuple(action_mean.shape), (6,))
        self.assertEqual(tuple(action_std.shape), (6,))
        self.assertEqual(tuple(proprio_mean.shape), (5,))
        self.assertEqual(tuple(proprio_std.shape), (5,))
        self.assertTrue(torch.allclose(action_mean, torch.zeros(6)))
        self.assertTrue(torch.allclose(action_std, torch.full((6,), 1e-6)))
        self.assertTrue(torch.allclose(val_mean, torch.full((6,), 10.0)))
        self.assertTrue(torch.allclose(proprio_mean, torch.arange(5, dtype=torch.float32)))
        self.assertTrue(torch.allclose(proprio_std, torch.full((5,), 1e-6)))
        self.assertEqual(train.episode_ids, ("ep0",))
        self.assertEqual(val.episode_ids, ("ep1",))
        self.assertEqual(train.num_episodes, 1)
        self.assertEqual(train.proprio_dim, 5)

    def test_batch_contract_has_no_privileged_state_and_preserves_raw_values(self) -> None:
        dataset = RealTrajectoryDataset(self.root, "train")
        self.assertEqual(len(dataset), 4)
        sample = dataset[0]

        self.assertEqual(
            set(sample),
            {"image", "proprio", "action", "instruction_id", "episode_id", "step", "success"},
        )
        self.assertNotIn("privileged_state", sample)
        self.assertIsInstance(sample["episode_id"], str)
        self.assertEqual(sample["episode_id"], "ep0")

        image = sample["image"]
        self.assertIsInstance(image, torch.Tensor)
        self.assertEqual(image.dtype, torch.uint8)
        self.assertEqual(tuple(image.shape), (3, 256, 256))
        self.assertEqual(int(image[0, 0, 0]), 10)
        self.assertEqual(int(image[1, 0, 0]), 20)
        self.assertEqual(int(image[2, 0, 0]), 30)

        self.assertEqual(tuple(sample["action"].shape), (6,))
        self.assertEqual(sample["action"].dtype, torch.float32)
        self.assertTrue(torch.allclose(sample["action"], torch.zeros(6)))
        self.assertEqual(tuple(sample["proprio"].shape), (5,))
        self.assertEqual(sample["proprio"].dtype, torch.float32)
        self.assertTrue(torch.allclose(sample["proprio"], torch.arange(5, dtype=torch.float32)))
        self.assertEqual(sample["instruction_id"].dtype, torch.long)
        self.assertEqual(int(sample["instruction_id"]), 2)
        self.assertEqual(sample["step"].dtype, torch.long)
        self.assertEqual(int(sample["step"]), 0)
        self.assertEqual(sample["success"].dtype, torch.float32)
        self.assertEqual(float(sample["success"]), 1.0)

    def test_native_resolution_is_not_resized(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _make_episode(
                root,
                "large",
                action_base=1.0,
                num_steps=2,
                image_height=280,
                image_width=320,
            )
            _write_splits(root, ["large"], [], [])
            dataset = RealTrajectoryDataset(root, "train")
            image = dataset[0]["image"]
            self.assertEqual(tuple(image.shape), (3, 280, 320))
            self.assertEqual(image.dtype, torch.uint8)

    def test_small_images_are_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _make_episode(root, "small", action_base=0.0, image_height=64, image_width=64)
            _write_splits(root, ["small"], [], [])
            with self.assertRaisesRegex(ValueError, "256"):
                RealTrajectoryDataset(root, "train")

    def test_mismatched_image_and_action_lengths_are_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _make_episode(root, "bad", action_base=0.0, num_steps=3, image_steps=2)
            _write_splits(root, ["bad"], [], [])
            with self.assertRaisesRegex(ValueError, "rgb frame indices"):
                RealTrajectoryDataset(root, "train")

    def test_missing_images_never_fabricated_for_legacy_arrays(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _make_episode(
                root,
                "legacy",
                action_base=0.0,
                num_steps=3,
                with_images=False,
                proprio_kind="joint",
            )
            _write_splits(root, ["legacy"], [], [])

            with self.assertRaisesRegex(ValueError, "refusing to fabricate images"):
                RealTrajectoryDataset(root, "train")

            dataset = RealTrajectoryDataset(root, "train", require_images=False)
            sample = dataset[0]
            self.assertIsNone(sample["image"])
            self.assertEqual(dataset.proprio_dim, 14)
            expected = np.concatenate(
                (
                    np.arange(7, dtype=np.float32),
                    np.ones(7, dtype=np.float32),
                )
            )
            self.assertTrue(torch.allclose(sample["proprio"], torch.from_numpy(expected)))
            self.assertNotIn("privileged_state", sample)

    def test_split_overlap_is_rejected(self) -> None:
        _write_splits(self.root, ["ep0"], ["ep0"], ["ep2"])
        with self.assertRaisesRegex(DatasetValidationError, "disjoint"):
            load_episode_splits(self.root)

    def test_validate_episode_reports_schema_and_does_not_expose_privileged_values(self) -> None:
        diagnostics = validate_episode(self.root / "ep0")
        self.assertTrue(diagnostics["ok"], diagnostics["errors"])
        self.assertEqual(diagnostics["num_steps"], 4)
        self.assertEqual(diagnostics["proprio_dim"], 5)
        self.assertEqual(diagnostics["image_source"], "files")
        self.assertEqual(set(diagnostics["privileged_state"]), {"present", "shape"})
        self.assertEqual(diagnostics["privileged_state"]["shape"], [4, 4])
        encoded = json.dumps(diagnostics)
        self.assertNotIn("values", encoded)
        self.assertNotIn("1234", encoded)

        bad = validate_episode(self.root / "ep1")
        self.assertTrue(bad["ok"], bad["errors"])

    def test_images_array_source_is_supported(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            episode_dir = root / "arr"
            episode_dir.mkdir()
            images = np.zeros((3, 256, 256, 3), dtype=np.uint8)
            images[..., 1] = 77
            np.savez_compressed(
                episode_dir / "arrays.npz",
                action=np.zeros((3, 6), dtype=np.float32),
                proprio=np.zeros((3, 4), dtype=np.float32),
                images=images,
            )
            (episode_dir / "meta.json").write_text(
                json.dumps({"episode_id": "arr", "success": True}),
                encoding="utf-8",
            )
            _write_splits(root, ["arr"], [], [])
            dataset = RealTrajectoryDataset(root, "train")
            image = dataset[1]["image"]
            self.assertEqual(tuple(image.shape), (3, 256, 256))
            self.assertEqual(int(image[1, 0, 0]), 77)

    def test_single_episode_root_is_supported(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "rgb").mkdir()
            _write_rgb(root / "rgb" / "frame_000000.png", 256, 256, 0)
            np.savez_compressed(
                root / "arrays.npz",
                action=np.zeros((1, 6), dtype=np.float32),
                joint_pos=np.zeros((1, 7), dtype=np.float32),
                joint_vel=np.zeros((1, 7), dtype=np.float32),
            )
            (root / "meta.json").write_text(
                json.dumps({"episode_id": "solo", "success": False}),
                encoding="utf-8",
            )
            _write_splits(root, ["solo"], [], [])
            dataset = RealTrajectoryDataset(root, "train")
            self.assertEqual(dataset.episode_ids, ("solo",))
            self.assertEqual(dataset.proprio_dim, 14)
            self.assertEqual(tuple(dataset[0]["image"].shape), (3, 256, 256))

    def test_full_derived_proprio_matches_deployment_layout(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            episode_dir = root / "full"
            rgb_dir = episode_dir / "rgb"
            rgb_dir.mkdir(parents=True)
            num_steps = 2
            for step in range(num_steps):
                _write_rgb(rgb_dir / f"frame_{step:06d}.png", 256, 256, step)
            joint_pos = np.arange(num_steps * 7, dtype=np.float32).reshape(num_steps, 7)
            joint_vel = joint_pos + 100.0
            fingertip_quat = joint_pos[:, :4] + 200.0
            ee_linvel = joint_pos[:, :3] + 300.0
            ee_angvel = joint_pos[:, :3] + 400.0
            prev_actions = joint_pos[:, :6] + 500.0
            # This must be ignored: it is privileged ground-truth pose, not proprio.
            fingertip_pos_rel_fixed = np.full((num_steps, 3), 9999.0, dtype=np.float32)
            np.savez_compressed(
                episode_dir / "arrays.npz",
                action=np.zeros((num_steps, 6), dtype=np.float32),
                joint_pos=joint_pos,
                joint_vel=joint_vel,
                fingertip_quat=fingertip_quat,
                ee_linvel=ee_linvel,
                ee_angvel=ee_angvel,
                prev_actions=prev_actions,
                fingertip_pos_rel_fixed=fingertip_pos_rel_fixed,
            )
            (episode_dir / "meta.json").write_text(
                json.dumps({"episode_id": "full", "success": True}),
                encoding="utf-8",
            )
            _write_splits(root, ["full"], [], [])
            dataset = RealTrajectoryDataset(root, "train")
            self.assertEqual(dataset.proprio_dim, 30)
            expected = np.concatenate(
                (
                    joint_pos[0],
                    joint_vel[0],
                    fingertip_quat[0],
                    ee_linvel[0],
                    ee_angvel[0],
                    prev_actions[0],
                )
            )
            self.assertEqual(expected.shape, (PROPRIO_DIM,))
            self.assertTrue(torch.allclose(dataset[0]["proprio"], torch.from_numpy(expected)))
            self.assertFalse(torch.any(dataset[0]["proprio"] == 9999.0))

    def test_image_shuffle_seed_is_deterministic_and_keeps_labels_aligned(self) -> None:
        base = RealTrajectoryDataset(self.root, "train")
        first = RealTrajectoryDataset(self.root, "train", image_shuffle_seed=7)
        second = RealTrajectoryDataset(self.root, "train", image_shuffle_seed=7)
        self.assertEqual(len(first), len(base))
        differences = 0
        for index in range(len(base)):
            a = first[index]
            b = second[index]
            self.assertTrue(torch.equal(a["image"], b["image"]))
            for key in ("proprio", "action", "instruction_id", "step", "success"):
                self.assertTrue(torch.equal(a[key], base[index][key]))
            if not torch.equal(a["image"], base[index]["image"]):
                differences += 1
        self.assertGreater(differences, 0)


if __name__ == "__main__":
    unittest.main(verbosity=2)
