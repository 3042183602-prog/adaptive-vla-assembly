"""Real-trajectory dataset interface for adaptive VLA assembly.

This module is the *only* data interface for real robot trajectories.  It does
not train a model, does not synthesize observations, and never exposes
privileged simulation state to a model input.

On-disk layout
--------------
A dataset root contains one directory per episode plus an optional
`splits.json` manifest::

    root/
      splits.json                 # optional but recommended
      ep_000/
        meta.json
        arrays.npz
        rgb/
          frame_000000.png        # or .jpg / .jpeg
          frame_000001.png
          ...
      ep_001/
        ...

Episode directories may alternatively live under `root/episodes/`.  The
episode id is read from `meta.json["episode_id"]` when present and otherwise
falls back to the directory name.  Episode ids must be unique.

``meta.json``
~~~~~~~~~~~~~
Required keys:

* `success`: JSON boolean (or 0/1) episode-level success label.
* `episode_id`: optional string.  When present it is authoritative; it must
  be unique across the dataset.

Optional keys:

* `instruction_id`: non-negative integer.  If absent, the dataset constructor
  fallback is used.

``arrays.npz``
~~~~~~~~~~~~~~
Required:

* `action`: `[T, 6]` numeric array of **raw environment actions**.  Values
  are returned unchanged; this module never normalizes them.

Proprioception -- provide either form, not an implicit mixture:

* `proprio`: `[T, P]` numeric array, already assembled by the producer.
  Its column order is preserved exactly.  Use the canonical order below when
  building it; consumers can inspect `dataset.proprio_dim`.
* or `joint_pos` `[T, 7]` **and** `joint_vel` `[T, 7]`.  Optional
  groups may be appended in this exact order, with no gaps:
  `fingertip_quat` `[T, 4]`, `ee_linvel` `[T, 3]`, `ee_angvel`
  `[T, 3]`, `prev_action` `[T, 6]` (also accepted as the official
  observation key `prev_actions`).  Consequently the derived width is
  14, 18, 21, 24, or 30.  Missing optional groups are omitted, never
  zero-padded.  If a later optional group is present while an earlier one is
  absent, validation fails.

  `prev_action`/`prev_actions` must be the official observation's
  EMA-smoothed previous-action slice.  Do **not** synthesize it by shifting the
  raw action column; a shifted raw action is not equivalent to the deployment
  input.  If the EMA-smoothed slice was not recorded, omit it (which yields a
  shorter fallback vector that is not deployment-compatible) rather than
  fabricating it.

Canonical 30-D proprio order (when all groups are available; matches the
deployment layout in `isaac_deploy.PROPRIO_LAYOUT`)::

    [joint_pos(7), joint_vel(7), fingertip_quat(4), ee_linvel(3),
     ee_angvel(3), prev_actions(6)]

Optional arrays (never model inputs unless explicitly listed above):

* `privileged_state`: `[T, Q]`.  It may be present for validation and
  offline diagnostics, but it is parsed only to verify shape/finiteness and is
  **never** returned by `RealTrajectoryDataset.__getitem__`.  Privileged
  simulation state is prohibited as a model input.
* `step`: `[T]` integer step ids.  Defaults to `0 .. T-1`.
* `success`: scalar or `[T]` boolean/0-1 array.  The episode label returned
  by the dataset always comes from `meta.json["success"]`; this array is
  validated but not used as the label.

Images -- exactly one source:

* `rgb/frame_%06d.(png|jpg|jpeg)` with contiguous indices `0 .. T-1`.
  Files must be 8-bit RGB and at least `image_size` pixels on both sides.
  Mixed frame dimensions, missing/duplicate indices, grayscale, RGBA, and
  non-finite data are rejected.
* or an `images` array in `arrays.npz` with dtype `uint8` and shape
  `[T, H, W, 3]` or `[T, 3, H, W]`.

Images are returned at their native resolution as RGB `uint8` tensors in
`[3, H, W]` layout.  This module never resizes, converts color spaces, or
fabricates missing frames.  For the target task, the original data must be at
least 256x256; images below that minimum are rejected (and configure
`image_size < 256` only for explicit non-target debugging, which emits a
warning).

Splits
------
`splits.json` is either::

    {"train": ["ep_000"], "val": ["ep_001"], "test": ["ep_002"]}

or nests those three keys under `"splits"`.  Splits are episode-level and
must be disjoint; duplicate or overlapping ids are rejected.  When no manifest
is present, the dataset deterministically creates an in-memory episode-level
split with `make_episode_splits` and emits a warning; no file is written.

Data contract prohibitions
--------------------------
1. `privileged_state` must never be used as a model input or training target.
   It exists only for evaluation/diagnostics helpers such as
   :func:`validate_episode`.
2. Raw actions are the target.  No action statistics are applied on read.
3. No padding, frame duplication, resizing, or synthesized images are allowed.
4. Statistics are computed only from the dataset split passed in.  When used
   for normalization, that split must be the training split.

This module is intentionally dependency-light: numpy, Pillow, and PyTorch.
"""

from __future__ import annotations

import hashlib
import json
import math
import random
import re
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterator, Sequence

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset


ACTION_DIM = 6
JOINT_DIM = 7
QUAT_DIM = 4
EE_VEL_DIM = 3
PREV_ACTION_DIM = 6
TARGET_IMAGE_SIZE = 256

# Observable-only 30-D proprio contract shared with the deployment adapter in
# `isaac_deploy.PROPRIO_LAYOUT`.  The names and order here are the public data
# contract; `fingertip_pos_rel_fixed` is deliberately absent because it is
# privileged ground-truth relative pose.
PROPRIO_LAYOUT: tuple[tuple[str, int], ...] = (
    ("joint_pos", JOINT_DIM),
    ("joint_vel", JOINT_DIM),
    ("fingertip_quat", QUAT_DIM),
    ("ee_linvel", EE_VEL_DIM),
    ("ee_angvel", EE_VEL_DIM),
    ("prev_actions", PREV_ACTION_DIM),
)
PROPRIO_DIM = sum(width for _, width in PROPRIO_LAYOUT)
PROPRIO_NAMES = tuple(name for name, _ in PROPRIO_LAYOUT)

if PROPRIO_DIM != 30:  # pragma: no cover - guards accidental layout edits
    raise AssertionError(f"PROPRIO_DIM must be 30, got {PROPRIO_DIM}")


def describe_proprio_layout() -> dict[str, Any]:
    """Return the exact observable proprio order and sliced offsets."""
    offset = 0
    slices: dict[str, dict[str, int]] = {}
    for name, width in PROPRIO_LAYOUT:
        slices[name] = {"start": offset, "end": offset + width, "width": width}
        offset += width
    return {
        "dim": PROPRIO_DIM,
        "order": PROPRIO_NAMES,
        "slices": slices,
        "excluded_privileged": ["fingertip_pos_rel_fixed"],
    }

_NPZ_ACTION = "action"
_NPZ_PROPRIO = "proprio"
_NPZ_JOINT_POS = "joint_pos"
_NPZ_JOINT_VEL = "joint_vel"
_NPZ_OPTIONAL_PROPRIO = (
    ("fingertip_quat", QUAT_DIM),
    ("ee_linvel", EE_VEL_DIM),
    ("ee_angvel", EE_VEL_DIM),
    ("prev_action", PREV_ACTION_DIM),
)
# The official observation names this slice "prev_actions"; the dataset schema
# also accepts the singular spelling.  Both must contain the EMA-smoothed prior
# action observation, never a shifted raw action.
_NPZ_PREV_ACTION_ALIASES = ("prev_action", "prev_actions")
_NPZ_PRIVILEGED = "privileged_state"
_NPZ_STEP = "step"
_NPZ_SUCCESS = "success"
_NPZ_IMAGES = "images"
_SPLIT_NAMES = ("train", "val", "test")
_FRAME_RE = re.compile(r"^frame_(\d{6})\.(png|jpg|jpeg)$", re.IGNORECASE)


class DatasetValidationError(ValueError):
    """Raised when an episode or split manifest violates the data contract."""


@dataclass(frozen=True)
class EpisodeSplits:
    """Episode-level, disjoint train/val/test split."""

    train: tuple[str, ...] = ()
    val: tuple[str, ...] = ()
    test: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        # Accept callers passing lists while keeping the public value immutable.
        object.__setattr__(self, "train", _normalize_id_sequence(self.train, "train"))
        object.__setattr__(self, "val", _normalize_id_sequence(self.val, "val"))
        object.__setattr__(self, "test", _normalize_id_sequence(self.test, "test"))
        _assert_disjoint(self)

    @property
    def all_ids(self) -> tuple[str, ...]:
        return self.train + self.val + self.test

    def as_dict(self) -> dict[str, list[str]]:
        return {
            "train": list(self.train),
            "val": list(self.val),
            "test": list(self.test),
        }


def _normalize_id_sequence(values: Sequence[str] | None, name: str) -> tuple[str, ...]:
    if values is None:
        return ()
    if isinstance(values, (str, bytes)):
        raise DatasetValidationError(f"{name} split must be a sequence of episode ids, not a string")
    ids: list[str] = []
    for value in values:
        if not isinstance(value, str) or not value:
            raise DatasetValidationError(f"{name} split contains a non-string or empty episode id: {value!r}")
        ids.append(value)
    return tuple(ids)


def _assert_disjoint(splits: EpisodeSplits) -> None:
    seen: dict[str, str] = {}
    for name in _SPLIT_NAMES:
        for episode_id in getattr(splits, name):
            previous = seen.get(episode_id)
            if previous is not None:
                where = "the same split" if previous == name else f"both '{previous}' and '{name}'"
                raise DatasetValidationError(
                    f"episode id {episode_id!r} appears in {where}; splits must be episode-level and disjoint"
                )
            seen[episode_id] = name


def _normalize_episode_ids(episode_ids: Sequence[str]) -> tuple[str, ...]:
    ids = _normalize_id_sequence(episode_ids, "input")
    if not ids:
        raise ValueError("episode_ids must contain at least one id")
    if len(set(ids)) != len(ids):
        duplicates = sorted({x for x in ids if ids.count(x) > 1})
        raise DatasetValidationError(f"duplicate episode ids are not allowed: {duplicates}")
    return ids


def _allocate_split_counts(n: int, ratios: Sequence[float]) -> tuple[int, int, int]:
    """Largest-remainder allocation with at least one item per enabled split."""
    if n < 0:
        raise ValueError("n must be non-negative")
    if len(ratios) != 3:
        raise ValueError("ratios must contain exactly three values (train, val, test)")
    values = np.asarray(ratios, dtype=np.float64)
    if not np.isfinite(values).all() or (values < 0).any() or values.sum() <= 0:
        raise ValueError("ratios must be finite, non-negative, and sum to a positive value")
    if n == 0:
        return (0, 0, 0)

    fractions = values / values.sum()
    raw = fractions * n
    counts = [int(math.floor(float(x))) for x in raw]
    remainder = n - sum(counts)
    order = sorted(range(3), key=lambda i: (-(raw[i] - counts[i]), i))
    for j in range(remainder):
        counts[order[j % 3]] += 1

    enabled = [i for i in range(3) if values[i] > 0]
    if n >= len(enabled):
        for i in enabled:
            if counts[i] == 0:
                donors = [j for j in range(3) if counts[j] > 1]
                if not donors:
                    raise ValueError("cannot allocate non-empty splits with the requested ratios")
                donor = max(donors, key=lambda j: (counts[j], -j))
                counts[donor] -= 1
                counts[i] += 1

    if sum(counts) != n:
        raise AssertionError("internal split allocation bug")
    return (counts[0], counts[1], counts[2])


def make_episode_splits(
    episode_ids: Sequence[str],
    *,
    ratios: tuple[float, float, float] = (0.8, 0.1, 0.1),
    seed: int = 0,
) -> EpisodeSplits:
    """Create a deterministic, episode-level, disjoint split.

    The ids are shuffled with `random.Random(seed)` before contiguous
    allocation.  Episode boundaries are never split across sets.  For small
    datasets, one episode is reserved for every split with a positive ratio
    when enough episodes exist (e.g. three episodes and three positive ratios
    produce one episode per split).
    """
    ids = _normalize_episode_ids(episode_ids)
    if len(ratios) != 3:
        raise ValueError("ratios must contain exactly three values (train, val, test)")
    ratios_t = tuple(float(x) for x in ratios)
    # Validate through the allocator even before shuffling.
    _allocate_split_counts(len(ids), ratios_t)
    order = list(ids)
    random.Random(int(seed)).shuffle(order)
    n_train, n_val, _ = _allocate_split_counts(len(order), ratios_t)
    val_start = n_train
    test_start = n_train + n_val
    return EpisodeSplits(
        train=tuple(order[:val_start]),
        val=tuple(order[val_start:test_start]),
        test=tuple(order[test_start:]),
    )


def save_episode_splits(
    splits: EpisodeSplits,
    root: str | Path,
    *,
    split_file: str = "splits.json",
) -> Path:
    """Persist a split manifest (optional convenience helper)."""
    if not isinstance(splits, EpisodeSplits):
        raise TypeError("splits must be an EpisodeSplits instance")
    path = Path(root) / split_file
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {"format_version": 1, **splits.as_dict()}
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return path


def _load_meta(episode_dir: Path) -> dict[str, Any]:
    path = episode_dir / "meta.json"
    if not path.is_file():
        raise DatasetValidationError(f"missing meta.json in {episode_dir}")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise DatasetValidationError(f"cannot read {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise DatasetValidationError(f"{path} must contain a JSON object")
    return payload


def _episode_id_from_meta(meta: dict[str, Any], episode_dir: Path) -> str:
    if "episode_id" in meta:
        value = meta["episode_id"]
        if not isinstance(value, str) or not value:
            raise DatasetValidationError(
                f"meta.json episode_id in {episode_dir} must be a non-empty string"
            )
        return value
    return episode_dir.name


def _episode_dirs_in(parent: Path) -> dict[str, Path]:
    found: dict[str, Path] = {}
    if not parent.is_dir():
        return found
    for child in sorted(parent.iterdir(), key=lambda p: p.name):
        if not child.is_dir():
            continue
        if not (child / "meta.json").is_file() or not (child / "arrays.npz").is_file():
            continue
        meta = _load_meta(child)
        episode_id = _episode_id_from_meta(meta, child)
        if episode_id in found:
            raise DatasetValidationError(
                f"duplicate episode id {episode_id!r}: {found[episode_id]} and {child}"
            )
        found[episode_id] = child
    return found


def _discover_episode_dirs(root: str | Path) -> dict[str, Path]:
    """Discover episode directories directly under root, else under episodes/."""
    path = Path(root)
    if not path.is_dir():
        raise FileNotFoundError(f"dataset root is not a directory: {path}")
    # Also accept a root that is itself one complete episode directory.
    if (path / "meta.json").is_file() and (path / "arrays.npz").is_file():
        meta = _load_meta(path)
        episode_id = _episode_id_from_meta(meta, path)
        return {episode_id: path}
    direct = _episode_dirs_in(path)
    if direct:
        return direct
    nested = _episode_dirs_in(path / "episodes")
    if nested:
        return nested
    raise FileNotFoundError(
        f"no episode directories found under {path} (expected <episode>/meta.json and arrays.npz, "
        "or root/episodes/<episode>/...)"
    )


def load_episode_splits(
    root: str | Path,
    *,
    split_file: str = "splits.json",
) -> EpisodeSplits:
    """Load and validate a disjoint episode split manifest.

    Referenced episode ids must exist under the dataset root.  The manifest may
    use top-level `train`/`val`/`test` keys or nest them under
    `"splits"`.  Missing split keys are treated as empty, but duplicate ids
    across or within splits are a hard error.
    """
    root_path = Path(root)
    path = Path(split_file)
    if not path.is_absolute():
        path = root_path / path
    if not path.is_file():
        raise FileNotFoundError(f"split manifest not found: {path}")
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise DatasetValidationError(f"cannot read split manifest {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise DatasetValidationError(f"{path} must contain a JSON object")

    nested = payload.get("splits")
    if nested is not None:
        if not isinstance(nested, dict):
            raise DatasetValidationError(f"{path}: 'splits' must be a JSON object")
        source = nested
    else:
        source = payload

    split_values: dict[str, tuple[str, ...]] = {}
    for name in _SPLIT_NAMES:
        value = source.get(name, [])
        if not isinstance(value, (list, tuple)):
            raise DatasetValidationError(f"{path}: split '{name}' must be a list of episode ids")
        split_values[name] = _normalize_id_sequence(value, name)

    splits = EpisodeSplits(**split_values)
    try:
        known: set[str] | None = set(_discover_episode_dirs(root_path))
    except FileNotFoundError:
        # A manifest can be inspected before any episode directory exists.
        # RealTrajectoryDataset performs the authoritative existence check.
        known = None
    if known is not None:
        unknown = sorted(set(splits.all_ids) - known)
        if unknown:
            raise DatasetValidationError(
                f"split manifest {path} references episode ids that do not exist: {unknown}"
            )
    return splits


def _is_numeric_array(array: np.ndarray) -> bool:
    return bool(np.issubdtype(array.dtype, np.number) and not np.issubdtype(array.dtype, np.complexfloating))


def _as_bool(value: Any, label: str) -> bool:
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)) and not isinstance(value, (bool, np.bool_)):
        if int(value) in (0, 1):
            return bool(int(value))
    if isinstance(value, (float, np.floating)) and float(value) in (0.0, 1.0):
        return bool(float(value))
    raise DatasetValidationError(f"{label} must be a boolean or 0/1, got {value!r}")


def _as_nonnegative_int(value: Any, label: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)):
        raise DatasetValidationError(f"{label} must be a non-negative integer, got {value!r}")
    result = int(value)
    if result < 0:
        raise DatasetValidationError(f"{label} must be non-negative, got {result}")
    return result


@dataclass
class _Episode:
    episode_id: str
    path: Path
    length: int
    action: np.ndarray
    proprio: np.ndarray
    steps: np.ndarray
    success: bool
    instruction_id: int
    image_paths: tuple[Path, ...]
    image_array: np.ndarray | None
    image_layout: str | None
    image_height: int | None
    image_width: int | None
    image_source: str | None
    diagnostics: dict[str, Any]


def _inspect_episode(
    episode_dir: str | Path,
    *,
    image_size: int,
    instruction_id_fallback: int,
    require_images: bool,
) -> tuple[_Episode | None, dict[str, Any]]:
    """Validate one episode and return its in-memory training view.

    Errors are accumulated in the diagnostics rather than silently repairing
    data.  The caller decides whether to raise.  `privileged_state` is
    checked for shape/finiteness and then discarded.
    """
    episode_path = Path(episode_dir)
    diagnostics: dict[str, Any] = {
        "ok": False,
        "episode_dir": str(episode_path),
        "episode_id": episode_path.name,
        "num_steps": None,
        "success": None,
        "instruction_id": None,
        "proprio_dim": None,
        "arrays": {},
        "image_source": None,
        "images": {},
        "privileged_state": {"present": False},
        "errors": [],
        "warnings": [],
    }
    errors: list[str] = diagnostics["errors"]
    warns: list[str] = diagnostics["warnings"]

    def fail(message: str) -> None:
        errors.append(message)

    if not episode_path.is_dir():
        fail(f"episode directory does not exist: {episode_path}")
        return None, diagnostics

    try:
        meta = _load_meta(episode_path)
    except DatasetValidationError as exc:
        fail(str(exc))
        return None, diagnostics

    try:
        episode_id = _episode_id_from_meta(meta, episode_path)
    except DatasetValidationError as exc:
        fail(str(exc))
        episode_id = episode_path.name
    diagnostics["episode_id"] = episode_id

    success: bool | None = None
    if "success" not in meta:
        fail("meta.json is missing required 'success' episode label")
    else:
        try:
            success = _as_bool(meta["success"], "meta.json success")
        except DatasetValidationError as exc:
            fail(str(exc))
    diagnostics["success"] = success

    if "instruction_id" in meta:
        try:
            instruction_id = _as_nonnegative_int(meta["instruction_id"], "meta.json instruction_id")
        except DatasetValidationError as exc:
            fail(str(exc))
            instruction_id = instruction_id_fallback
    else:
        instruction_id = instruction_id_fallback
    diagnostics["instruction_id"] = instruction_id

    npz_path = episode_path / "arrays.npz"
    if not npz_path.is_file():
        fail(f"missing arrays.npz in {episode_path}")
        return None, diagnostics

    try:
        npz = np.load(npz_path, allow_pickle=False)
    except (OSError, ValueError) as exc:
        fail(f"cannot open {npz_path}: {exc}")
        return None, diagnostics

    arrays: dict[str, np.ndarray] = {}
    try:
        for key in npz.files:
            try:
                array = np.asarray(npz[key])
            except (KeyError, OSError, ValueError) as exc:
                fail(f"cannot read array {key!r} from {npz_path}: {exc}")
                continue
            arrays[key] = array
            diagnostics["arrays"][key] = {
                "shape": list(array.shape),
                "dtype": str(array.dtype),
            }
    finally:
        npz.close()

    length: int | None = None
    action: np.ndarray | None = None
    action_array = arrays.get(_NPZ_ACTION)
    if action_array is None:
        fail("arrays.npz is missing required 'action' [T, 6]")
    else:
        if action_array.ndim != 2:
            fail(f"action must be 2-D [T, 6], got shape {action_array.shape}")
        else:
            if action_array.shape[0] < 1:
                fail("action must contain at least one timestep")
            else:
                length = int(action_array.shape[0])
            if action_array.shape[1] != ACTION_DIM:
                fail(f"action must have 6 columns of raw environment actions, got {action_array.shape[1]}")
            if not _is_numeric_array(action_array):
                fail(f"action must be numeric, got dtype {action_array.dtype}")
            elif not np.isfinite(action_array).all():
                fail("action contains non-finite values")
            else:
                action = action_array.astype(np.float32, copy=True)

    def check_matrix(name: str, array: np.ndarray, *, columns: int | None = None) -> np.ndarray | None:
        if array.ndim != 2:
            fail(f"{name} must be 2-D, got shape {array.shape}")
            return None
        if length is not None and array.shape[0] != length:
            fail(f"{name} length {array.shape[0]} does not match action length {length}")
        if columns is not None and array.shape[1] != columns:
            fail(f"{name} must have {columns} columns, got {array.shape[1]}")
        if not _is_numeric_array(array):
            fail(f"{name} must be numeric, got dtype {array.dtype}")
            return None
        if not np.isfinite(array).all():
            fail(f"{name} contains non-finite values")
            return None
        return array.astype(np.float32, copy=True)

    proprio: np.ndarray | None = None
    if _NPZ_PROPRIO in arrays:
        proprio = check_matrix(_NPZ_PROPRIO, arrays[_NPZ_PROPRIO])
        if proprio is not None and proprio.shape[1] < 1:
            fail("proprio must have at least one column")
            proprio = None
    else:
        missing_joint = [name for name in (_NPZ_JOINT_POS, _NPZ_JOINT_VEL) if name not in arrays]
        if missing_joint:
            fail(
                "arrays.npz must contain either 'proprio' [T, P] or both "
                f"'joint_pos'/'joint_vel' [T, 7]; missing {missing_joint}"
            )
        else:
            joint_pos = check_matrix(_NPZ_JOINT_POS, arrays[_NPZ_JOINT_POS], columns=JOINT_DIM)
            joint_vel = check_matrix(_NPZ_JOINT_VEL, arrays[_NPZ_JOINT_VEL], columns=JOINT_DIM)
            parts = [joint_pos, joint_vel]
            optional_parts: list[np.ndarray] = []
            missing_seen = False
            for name, dim in _NPZ_OPTIONAL_PROPRIO:
                source_name = name
                if name == "prev_action":
                    present_aliases = [alias for alias in _NPZ_PREV_ACTION_ALIASES if alias in arrays]
                    if len(present_aliases) > 1:
                        fail(
                            "provide only one of 'prev_action' or 'prev_actions'; "
                            "they are aliases for the same EMA-smoothed observation"
                        )
                    if present_aliases:
                        source_name = present_aliases[0]
                if source_name in arrays:
                    if missing_seen:
                        fail(
                            f"optional proprio group {name!r} is present after an omitted earlier group; "
                            "the documented proprio prefix must not contain gaps"
                        )
                    value = check_matrix(source_name, arrays[source_name], columns=dim)
                    if value is not None:
                        optional_parts.append(value)
                else:
                    missing_seen = True
            if all(part is not None for part in parts + optional_parts):
                proprio = np.concatenate(parts + optional_parts, axis=1).astype(np.float32, copy=False)

    if proprio is not None and proprio.ndim == 2:
        diagnostics["proprio_dim"] = int(proprio.shape[1])

    if _NPZ_PRIVILEGED in arrays:
        privileged = arrays[_NPZ_PRIVILEGED]
        privileged_shape = list(privileged.shape)
        diagnostics["privileged_state"] = {"present": True, "shape": privileged_shape}
        if privileged.ndim != 2:
            fail(f"privileged_state must be [T, Q], got shape {privileged.shape}")
        else:
            if length is not None and privileged.shape[0] != length:
                fail(
                    f"privileged_state length {privileged.shape[0]} does not match action length {length}"
                )
            if privileged.shape[1] < 1:
                fail("privileged_state must have at least one column")
            if not _is_numeric_array(privileged):
                fail(f"privileged_state must be numeric, got dtype {privileged.dtype}")
            elif not np.isfinite(privileged).all():
                fail("privileged_state contains non-finite values")
        # Deliberately not retained: privileged state must never become a model input.

    steps: np.ndarray
    if _NPZ_STEP in arrays:
        step_array = arrays[_NPZ_STEP]
        step_ok = True
        if step_array.ndim != 1:
            fail(f"step must be 1-D [T], got shape {step_array.shape}")
            step_ok = False
        if length is not None and step_array.size != length:
            fail(f"step length {step_array.size} does not match action length {length}")
            step_ok = False
        if not np.issubdtype(step_array.dtype, np.integer) or np.issubdtype(step_array.dtype, np.bool_):
            fail(f"step must have an integer dtype, got {step_array.dtype}")
            step_ok = False
        if step_ok:
            steps = step_array.astype(np.int64, copy=True)
        else:
            steps = np.arange(length if length is not None else step_array.size, dtype=np.int64)
    else:
        steps = np.arange(length if length is not None else 0, dtype=np.int64)

    if _NPZ_SUCCESS in arrays:
        value = arrays[_NPZ_SUCCESS]
        if value.ndim == 0:
            try:
                _as_bool(value.item(), "arrays.npz success")
            except DatasetValidationError as exc:
                fail(str(exc))
        elif value.ndim == 1:
            if length is not None and value.size != length:
                fail(f"arrays.npz success length {value.size} does not match action length {length}")
            if np.issubdtype(value.dtype, np.bool_):
                pass
            elif _is_numeric_array(value):
                if not np.isfinite(value).all() or not np.isin(value, (0, 1)).all():
                    fail("arrays.npz success values must be boolean or 0/1")
            else:
                fail(f"arrays.npz success has unsupported dtype {value.dtype}")
        else:
            fail(f"arrays.npz success must be scalar or 1-D [T], got shape {value.shape}")

    rgb_dir = episode_path / "rgb"
    file_map: dict[int, Path] = {}
    if rgb_dir.is_dir():
        for file_path in sorted(rgb_dir.iterdir(), key=lambda p: p.name):
            if not file_path.is_file():
                continue
            match = _FRAME_RE.match(file_path.name)
            if match is None:
                warns.append(f"ignoring non-frame file in rgb/: {file_path.name}")
                continue
            frame_index = int(match.group(1))
            if frame_index in file_map:
                fail(f"duplicate rgb frame index {frame_index:06d}: {file_map[frame_index].name} and {file_path.name}")
                continue
            file_map[frame_index] = file_path
        if file_map and length is not None:
            expected = set(range(length))
            actual = set(file_map)
            if actual != expected:
                missing = sorted(expected - actual)[:10]
                extra = sorted(actual - expected)[:10]
                fail(
                    f"rgb frame indices do not match action length T={length}; "
                    f"missing={missing}, extra={extra}, found={len(actual)}"
                )

    file_widths: set[int] = set()
    file_heights: set[int] = set()
    for frame_index in sorted(file_map):
        image_path = file_map[frame_index]
        try:
            with Image.open(image_path) as image:
                width, height = image.size
                mode = image.mode
                image_format = image.format
        except (OSError, ValueError) as exc:
            fail(f"cannot decode rgb frame {image_path.name}: {exc}")
            continue
        if image_format not in (None, "PNG", "JPEG", "MPO"):
            fail(f"rgb frame {image_path.name} has unsupported format {image_format!r}; expected PNG/JPEG")
        if mode != "RGB":
            fail(f"rgb frame {image_path.name} must be 8-bit RGB, got mode {mode!r}")
        if width < image_size or height < image_size:
            fail(
                f"rgb frame {image_path.name} is {width}x{height}, below required minimum "
                f"{image_size}x{image_size}; target requires original >=256x256"
            )
        elif width < TARGET_IMAGE_SIZE or height < TARGET_IMAGE_SIZE:
            warns.append(
                f"rgb frame {image_path.name} is {width}x{height}, below the target 256x256; "
                "this dataset is not target-compliant"
            )
        file_widths.add(width)
        file_heights.add(height)
    if len(file_widths) > 1 or len(file_heights) > 1:
        fail(f"rgb frames have inconsistent sizes: widths={sorted(file_widths)}, heights={sorted(file_heights)}")

    image_array: np.ndarray | None = None
    image_layout: str | None = None
    array_height: int | None = None
    array_width: int | None = None
    if _NPZ_IMAGES in arrays:
        candidate = arrays[_NPZ_IMAGES]
        if candidate.ndim != 4:
            fail(f"images array must be 4-D [T,H,W,3] or [T,3,H,W], got shape {candidate.shape}")
        else:
            if candidate.dtype != np.uint8:
                fail(f"images array must have dtype uint8, got {candidate.dtype}")
            if length is not None and candidate.shape[0] != length:
                fail(f"images array length {candidate.shape[0]} does not match action length {length}")
            if candidate.shape[1] == 3 and candidate.shape[3] != 3:
                image_layout = "CHW"
                array_height, array_width = int(candidate.shape[2]), int(candidate.shape[3])
            elif candidate.shape[3] == 3:
                image_layout = "HWC"
                array_height, array_width = int(candidate.shape[1]), int(candidate.shape[2])
            elif candidate.shape[1] == 3:
                image_layout = "CHW"
                array_height, array_width = int(candidate.shape[2]), int(candidate.shape[3])
            else:
                fail(f"images array must have 3 RGB channels, got shape {candidate.shape}")
            if array_height is not None and array_width is not None:
                if array_height < image_size or array_width < image_size:
                    fail(
                        f"images array frame size is {array_width}x{array_height}, below required minimum "
                        f"{image_size}x{image_size}; target requires original >=256x256"
                    )
                elif array_height < TARGET_IMAGE_SIZE or array_width < TARGET_IMAGE_SIZE:
                    warns.append(
                        f"images array frame size is {array_width}x{array_height}, below target 256x256; "
                        "this dataset is not target-compliant"
                    )
            image_array = candidate

    has_files = bool(file_map)
    has_array = image_array is not None
    if has_files and has_array:
        fail("episode provides both rgb/ files and an images array; exactly one image source is required")
    image_source = "files" if has_files else ("array" if has_array else None)
    if image_source is None and require_images:
        fail(
            "images are required (require_images=True), but no rgb/frame_%06d.* files or images array "
            "were found; refusing to fabricate images"
        )
    elif image_source is None:
        warns.append("no images found; __getitem__ will return image=None because require_images=False")

    diagnostics["image_source"] = image_source
    diagnostics["images"] = {
        "source": image_source,
        "file_count": len(file_map),
        "height": (next(iter(file_heights)) if len(file_heights) == 1 else array_height),
        "width": (next(iter(file_widths)) if len(file_widths) == 1 else array_width),
        "layout": image_layout,
    }

    if length is not None:
        diagnostics["num_steps"] = length

    image_paths: tuple[Path, ...] = ()
    if file_map and length is not None and set(file_map) == set(range(length)):
        image_paths = tuple(file_map[i] for i in range(length))

    if errors:
        return None, diagnostics

    if (
        length is None
        or action is None
        or proprio is None
        or success is None
        or (require_images and not image_paths and image_array is None)
    ):
        # Defensive: every branch above should already have recorded an error.
        fail("episode is incomplete after validation")
        return None, diagnostics

    if image_paths:
        height = next(iter(file_heights))
        width = next(iter(file_widths))
    else:
        height, width = array_height, array_width

    episode = _Episode(
        episode_id=episode_id,
        path=episode_path,
        length=int(length),
        action=action,
        proprio=proprio,
        steps=steps,
        success=bool(success),
        instruction_id=int(instruction_id),
        image_paths=image_paths,
        image_array=image_array,
        image_layout=image_layout,
        image_height=height,
        image_width=width,
        image_source=image_source,
        diagnostics=diagnostics,
    )
    diagnostics["ok"] = True
    return episode, diagnostics


def validate_episode(episode_dir: str | Path) -> dict[str, Any]:
    """Return diagnostics for one episode without silently repairing anything.

    The returned dictionary contains:

    * `ok`: whether the episode satisfies the full target contract
      (including 256x256 RGB images).
    * `errors` / `warnings`: explicit, human-readable lists.
    * `arrays`: key -> shape/dtype only, never full privileged values.
    * `privileged_state`: presence and shape only.
    * `num_steps`, `success`, `instruction_id`, `proprio_dim`, and
      image metadata when they could be determined.

    `privileged_state` is inspected here solely as a validation diagnostic.
    It is never returned by the training dataset.
    """
    _, diagnostics = _inspect_episode(
        episode_dir,
        image_size=TARGET_IMAGE_SIZE,
        instruction_id_fallback=0,
        require_images=True,
    )
    diagnostics["ok"] = bool(not diagnostics["errors"])
    return diagnostics


class RealTrajectoryDataset(Dataset):
    """Episode-aware per-timestep dataset for real trajectories.

    Parameters
    ----------
    root:
        Dataset root containing episode directories and optionally
        `splits.json` or `episodes/` directories.
    split:
        One of `"train"`, `"val"`, `"test"`.  The split is resolved from
        `splits.json`; if that file is absent, a deterministic in-memory
        episode-level split is created and a warning is emitted.
    image_size:
        Minimum accepted native image side length.  Images are never resized.
        Use 256 for the target task.  Values below 256 are allowed only for
        explicit debugging and emit a target-compliance warning.
    instruction_id:
        Fallback instruction id used when an episode's meta.json omits it.
    image_shuffle_seed:
        Optional deterministic image/step misalignment control.  When set,
        images are permuted *within each episode* using an RNG seeded from the
        seed and episode id.  Proprio, action, step, and label remain at their
        true indices.  This is an explicit ablation control, off by default.
    require_images:
        If True, missing images are a hard error.  If False, an episode without
        images is accepted and `__getitem__` returns `image=None`; no image
        is fabricated.
    """

    def __init__(
        self,
        root: str | Path,
        split: str,
        *,
        image_size: int = 256,
        instruction_id: int = 0,
        image_shuffle_seed: int | None = None,
        require_images: bool = True,
        split_file: str = "splits.json",
    ) -> None:
        if split not in _SPLIT_NAMES:
            raise ValueError(f"split must be one of {_SPLIT_NAMES}, got {split!r}")
        if isinstance(image_size, bool) or not isinstance(image_size, int) or image_size < 1:
            raise ValueError(f"image_size must be a positive integer, got {image_size!r}")
        if isinstance(instruction_id, bool) or not isinstance(instruction_id, int) or instruction_id < 0:
            raise ValueError(f"instruction_id must be a non-negative integer, got {instruction_id!r}")
        if image_shuffle_seed is not None and (
            isinstance(image_shuffle_seed, bool) or not isinstance(image_shuffle_seed, int)
        ):
            raise ValueError(f"image_shuffle_seed must be an integer or None, got {image_shuffle_seed!r}")
        if not isinstance(require_images, bool):
            raise ValueError(f"require_images must be a bool, got {require_images!r}")
        if image_size < TARGET_IMAGE_SIZE:
            warnings.warn(
                f"image_size={image_size} is below the target minimum of {TARGET_IMAGE_SIZE}; "
                "this dataset can only be used for explicit non-target debugging",
                UserWarning,
                stacklevel=2,
            )

        self.root = Path(root).expanduser().resolve()
        self.split = split
        self.image_size = int(image_size)
        self.instruction_id = int(instruction_id)
        self.image_shuffle_seed = image_shuffle_seed
        self.require_images = require_images
        split_path = Path(split_file)
        self.split_file = str(split_path)
        manifest_path = split_path if split_path.is_absolute() else self.root / split_path

        episode_dirs = _discover_episode_dirs(self.root)
        if manifest_path.is_file():
            splits = load_episode_splits(self.root, split_file=self.split_file)
        else:
            splits = make_episode_splits(tuple(episode_dirs.keys()), seed=0)
            warnings.warn(
                f"{manifest_path} is missing; using a deterministic in-memory episode-level split "
                "(seed=0, ratios=(0.8, 0.1, 0.1)). Persist it with save_episode_splits for reproducibility.",
                UserWarning,
                stacklevel=2,
            )

        selected = tuple(getattr(splits, split))
        if not selected:
            raise DatasetValidationError(
                f"split {split!r} is empty; dataset root has episodes {sorted(episode_dirs)}"
            )
        missing = [episode_id for episode_id in selected if episode_id not in episode_dirs]
        if missing:
            raise DatasetValidationError(f"split {split!r} references missing episode ids: {missing}")

        episodes: list[_Episode] = []
        for episode_id in selected:
            episode, diagnostics = _inspect_episode(
                episode_dirs[episode_id],
                image_size=self.image_size,
                instruction_id_fallback=self.instruction_id,
                require_images=self.require_images,
            )
            if episode is None:
                detail = "; ".join(diagnostics["errors"])
                raise DatasetValidationError(f"invalid episode {episode_id!r}: {detail}")
            if episode.episode_id != episode_id:
                raise DatasetValidationError(
                    f"episode id changed during validation: expected {episode_id!r}, "
                    f"got {episode.episode_id!r}"
                )
            episodes.append(episode)

        proprio_dims = {episode.proprio.shape[1] for episode in episodes}
        if len(proprio_dims) != 1:
            raise DatasetValidationError(
                f"selected episodes have inconsistent proprio dimensions {sorted(proprio_dims)}; "
                "training requires one column layout across a split"
            )
        image_dims = {
            (episode.image_height, episode.image_width)
            for episode in episodes
            if episode.image_source is not None
        }
        if len(image_dims) > 1:
            raise DatasetValidationError(
                f"selected episodes have inconsistent native image sizes {sorted(image_dims)}; "
                "a DataLoader batch cannot stack mixed HxW frames"
            )

        self._episodes = tuple(episodes)
        self._proprio_dim = int(next(iter(proprio_dims)))
        self._splits = splits
        self._image_permutations: dict[str, np.ndarray | None] = {}
        for episode in self._episodes:
            self._image_permutations[episode.episode_id] = self._make_image_permutation(episode)

        offsets = np.zeros(len(self._episodes) + 1, dtype=np.int64)
        offsets[1:] = np.cumsum([episode.length for episode in self._episodes])
        self._offsets = offsets

    def _make_image_permutation(self, episode: _Episode) -> np.ndarray | None:
        if self.image_shuffle_seed is None or episode.image_source is None:
            return None
        digest = hashlib.sha256(
            f"{self.image_shuffle_seed}\x00{episode.episode_id}".encode("utf-8")
        ).digest()
        local_seed = int.from_bytes(digest[:8], "little", signed=False)
        rng = np.random.default_rng(local_seed)
        permutation = rng.permutation(episode.length)
        if episode.length > 1 and np.array_equal(permutation, np.arange(episode.length)):
            # Keep the ablation effective even when the RNG happens to draw identity.
            permutation = np.roll(permutation, 1)
        return permutation

    @property
    def episode_ids(self) -> tuple[str, ...]:
        """Episode ids in this split, in dataset order."""
        return tuple(episode.episode_id for episode in self._episodes)

    @property
    def num_episodes(self) -> int:
        return len(self._episodes)

    @property
    def proprio_dim(self) -> int:
        return self._proprio_dim

    @property
    def episode_successes(self) -> tuple[bool, ...]:
        """Episode success labels ordered exactly like episode_ids."""
        return tuple(bool(episode.success) for episode in self._episodes)

    @property
    def action_dim(self) -> int:
        return ACTION_DIM

    @property
    def splits(self) -> EpisodeSplits:
        return self._splits

    def __len__(self) -> int:
        return int(self._offsets[-1])

    def __getitem__(self, index: int) -> dict[str, Any]:
        if isinstance(index, bool) or not isinstance(index, (int, np.integer)):
            raise TypeError(f"index must be an integer, got {type(index).__name__}")
        item_index = int(index)
        if item_index < 0:
            item_index += len(self)
        if item_index < 0 or item_index >= len(self):
            raise IndexError(f"index {index} out of range for dataset of length {len(self)}")

        episode_index = int(np.searchsorted(self._offsets, item_index, side="right") - 1)
        local_step = item_index - int(self._offsets[episode_index])
        episode = self._episodes[episode_index]

        image_step = local_step
        permutation = self._image_permutations.get(episode.episode_id)
        if permutation is not None:
            image_step = int(permutation[local_step])

        image = self._read_image(episode, image_step)
        proprio = torch.from_numpy(np.array(episode.proprio[local_step], dtype=np.float32, copy=True))
        action = torch.from_numpy(np.array(episode.action[local_step], dtype=np.float32, copy=True))
        step = int(episode.steps[local_step])

        return {
            "image": image,
            "proprio": proprio,
            "action": action,
            "instruction_id": torch.tensor(episode.instruction_id, dtype=torch.long),
            "episode_id": episode.episode_id,
            "step": torch.tensor(step, dtype=torch.long),
            "success": torch.tensor(float(episode.success), dtype=torch.float32),
        }

    def _read_image(self, episode: _Episode, image_step: int) -> torch.Tensor | None:
        if episode.image_source == "files":
            path = episode.image_paths[image_step]
            try:
                with Image.open(path) as image:
                    if image.mode != "RGB":
                        raise DatasetValidationError(
                            f"rgb frame {path} changed to mode {image.mode!r}; expected RGB"
                        )
                    width, height = image.size
                    if (
                        episode.image_width is not None
                        and episode.image_height is not None
                        and (width, height) != (episode.image_width, episode.image_height)
                    ):
                        raise DatasetValidationError(
                            f"rgb frame {path} changed size from "
                            f"{episode.image_width}x{episode.image_height} to {width}x{height}"
                        )
                    if width < self.image_size or height < self.image_size:
                        raise DatasetValidationError(
                            f"rgb frame {path} is {width}x{height}, below required minimum {self.image_size}"
                        )
                    array = np.array(image, dtype=np.uint8, copy=True)
            except DatasetValidationError:
                raise
            except (OSError, ValueError) as exc:
                raise DatasetValidationError(f"cannot decode rgb frame {path}: {exc}") from exc
        elif episode.image_source == "array":
            if episode.image_array is None:
                raise DatasetValidationError(f"episode {episode.episode_id!r} lost its images array")
            if episode.image_layout == "HWC":
                array = np.array(episode.image_array[image_step], dtype=np.uint8, copy=True)
            elif episode.image_layout == "CHW":
                array = np.array(
                    episode.image_array[image_step].transpose(1, 2, 0),
                    dtype=np.uint8,
                    copy=True,
                )
            else:
                raise DatasetValidationError(
                    f"episode {episode.episode_id!r} has an unset images layout"
                )
        else:
            return None

        if array.ndim != 3 or array.shape[2] != 3:
            raise DatasetValidationError(
                f"decoded image must be [H, W, 3] RGB, got shape {array.shape}"
            )
        tensor = torch.from_numpy(np.ascontiguousarray(array.transpose(2, 0, 1)))
        if tensor.dtype != torch.uint8:
            tensor = tensor.to(torch.uint8)
        return tensor

    def iter_action_proprio(self) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        """Yield per-step raw action and proprio without decoding images.

        This helper is what the statistics functions use, ensuring they cannot
        accidentally draw values from another split or from
        `privileged_state`.  Each yielded pair is 1-D: action `[6]` and
        proprio `[P]`.
        """
        for episode in self._episodes:
            for step in range(episode.length):
                yield episode.action[step], episode.proprio[step]


def _to_numpy(value: Any, label: str) -> np.ndarray:
    if isinstance(value, torch.Tensor):
        array = value.detach().cpu().numpy()
    else:
        array = np.asarray(value)
    if array.ndim != 1:
        raise ValueError(f"{label} must be 1-D, got shape {array.shape}")
    if not _is_numeric_array(array):
        raise ValueError(f"{label} must be numeric, got dtype {array.dtype}")
    if not np.isfinite(array).all():
        raise ValueError(f"{label} contains non-finite values")
    return array


def _iter_pairs(dataset: Dataset) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    iterator = getattr(dataset, "iter_action_proprio", None)
    if callable(iterator):
        for action, proprio in iterator():
            yield _to_numpy(action, "action"), _to_numpy(proprio, "proprio")
        return
    for index in range(len(dataset)):  # type: ignore[arg-type]
        sample = dataset[index]
        yield _to_numpy(sample["action"], "action"), _to_numpy(sample["proprio"], "proprio")


def _compute_stats(
    dataset: Dataset,
    *,
    dim: int,
    label: str,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    if not math.isfinite(float(eps)) or float(eps) <= 0:
        raise ValueError(f"eps must be finite and positive, got {eps!r}")
    if len(dataset) == 0:  # type: ignore[arg-type]
        raise ValueError(f"cannot compute {label} statistics from an empty dataset split")

    count = 0
    total: np.ndarray | None = None
    total_sq: np.ndarray | None = None
    for action, proprio in _iter_pairs(dataset):
        value = action if label == "action" else proprio
        if value.shape != (dim,):
            raise ValueError(f"{label} must have shape ({dim},), got {value.shape}")
        value64 = value.astype(np.float64, copy=False)
        if total is None:
            total = np.zeros(dim, dtype=np.float64)
            total_sq = np.zeros(dim, dtype=np.float64)
        total += value64
        total_sq += value64 * value64
        count += 1

    assert total is not None and total_sq is not None
    mean = total / count
    variance = np.maximum(total_sq / count - mean * mean, 0.0)
    std = np.sqrt(variance)
    std = np.maximum(std, float(eps))
    if not np.isfinite(mean).all() or not np.isfinite(std).all():
        raise FloatingPointError(f"non-finite {label} statistics computed")
    return (
        torch.tensor(mean, dtype=torch.float32),
        torch.tensor(std, dtype=torch.float32),
    )


def compute_action_stats(
    dataset: Dataset,
    *,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return raw-action `(mean[6], std[6])` from exactly this dataset split.

    The result is CPU `float32`.  Standard deviation is population std
    (`ddof=0`) and is clamped to at least `eps`.  When these values are
    used for normalization, `dataset` must be the training split.
    """
    return _compute_stats(dataset, dim=ACTION_DIM, label="action", eps=eps)


def compute_proprio_stats(
    dataset: Dataset,
    *,
    eps: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return proprio `(mean[P], std[P])` from exactly this dataset split.

    The result is CPU `float32`.  Standard deviation is population std
    (`ddof=0`) and is clamped to at least `eps`.
    """
    dim = getattr(dataset, "proprio_dim", None)
    if not isinstance(dim, int) or dim < 1:
        # Generic Dataset fallback: infer P from the first sample only.
        if len(dataset) == 0:  # type: ignore[arg-type]
            raise ValueError("cannot compute proprio statistics from an empty dataset split")
        dim = int(_to_numpy(dataset[0]["proprio"], "proprio").shape[0])
    return _compute_stats(dataset, dim=int(dim), label="proprio", eps=eps)


__all__ = [
    "ACTION_DIM",
    "DatasetValidationError",
    "EpisodeSplits",
    "PROPRIO_DIM",
    "PROPRIO_LAYOUT",
    "PROPRIO_NAMES",
    "RealTrajectoryDataset",
    "TARGET_IMAGE_SIZE",
    "compute_action_stats",
    "compute_proprio_stats",
    "describe_proprio_layout",
    "load_episode_splits",
    "make_episode_splits",
    "save_episode_splits",
    "validate_episode",
]
