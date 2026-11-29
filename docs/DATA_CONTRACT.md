# Real-Trajectory Data Contract

Status: interface and validation only.  **No real trajectory dataset exists in
this repository.**  The unit tests create small temporary 256x256 episodes;
they do not create or claim a training dataset.  Real data must be collected
and validated separately before training.

Owner: Agent 3 (data interface).  Public module:
`models/real_dataset.py`.

---

## 1. Dataset root layout

```text
<root>/
  splits.json                  # optional; required for reproducible experiments
  ep_000/
    meta.json
    arrays.npz
    rgb/
      frame_000000.png         # contiguous 000000 .. T-1
      frame_000001.png
      ...
  ep_001/
    ...
```

Episode directories may instead be placed under `<root>/episodes/`.  A root
that is itself one episode directory is accepted as a single-episode dataset.

- Episode id: `meta.json["episode_id"]` when present, otherwise the directory
  name.  Ids must be unique; duplicate ids are rejected.
- Images are loaded from `rgb/` **or** from an `images` array in `arrays.npz`,
  never both.
- Files, directories, or arrays that cannot satisfy this contract are rejected
  with an explicit error.  No missing value is zero-padded, no frame is
  duplicated, and no image is resized or synthesized.

---

## 2. `meta.json`

Required:

| key | type | meaning |
|---|---|---|
| `success` | bool (or 0/1) | Episode-level success label returned for every step of the episode. |

Optional:

| key | type | meaning |
|---|---|---|
| `episode_id` | non-empty string | Authoritative episode id.  Must be unique. |
| `instruction_id` | non-negative integer | Per-episode instruction id.  If absent, the dataset constructor fallback is used. |

The dataset rejects a missing/invalid `success` label; it never infers an
episode label from `privileged_state` or from a per-step array.

---

## 3. `arrays.npz`

All numeric arrays must be real, finite, and length-consistent.  A shape or
length mismatch is a hard error.

| key | required | shape | meaning |
|---|---|---|---|
| `action` | yes | `[T, 6]` | **Raw environment actions.** Returned unchanged; never normalized. |
| `proprio` | one of | `[T, P]` | Producer-assembled proprioception; column order is preserved. |
| `joint_pos` | one of | `[T, 7]` | Used only when `proprio` is absent. |
| `joint_vel` | one of | `[T, 7]` | Used only when `proprio` is absent. |
| `fingertip_quat` | optional | `[T, 4]` | Appended in canonical order, no gaps. |
| `ee_linvel` | optional | `[T, 3]` | Appended in canonical order, no gaps. |
| `ee_angvel` | optional | `[T, 3]` | Appended in canonical order, no gaps. |
| `prev_actions` (alias `prev_action`) | optional | `[T, 6]` | Official EMA-smoothed previous-action observation.  Never a shifted raw action. |
| `privileged_state` | optional | `[T, Q]` | Validation/diagnostics only.  **Prohibited as model input.** |
| `step` | optional | `[T]` integer | Step ids; defaults to `0 .. T-1`. |
| `success` | optional | scalar or `[T]` bool/0-1 | Validated only; the episode label comes from `meta.json`. |
| `images` | optional | `[T, H, W, 3]` or `[T, 3, H, W]`, `uint8` | Alternative to `rgb/` files. |

Provide either `proprio` or `joint_pos` + `joint_vel`.  If `proprio` is present,
it is authoritative and returned as-is (its producer is responsible for the
documented order).  Otherwise the dataset builds proprio explicitly as:

```text
[joint_pos(7) | joint_vel(7) | fingertip_quat(4) | ee_linvel(3) |
 ee_angvel(3) | prev_actions(6)]
```

Optional groups are appended only while the prefix has no gaps.  Missing
optional groups are omitted, so the derived width is 14, 18, 21, 24, or 30.
Zero-padding a missing group is forbidden.  All selected episodes in one split
must have the same proprio width; the model learns the actual `proprio_dim`.

Canonical full 30-D proprio order (matches
`isaac_deploy.PROPRIO_LAYOUT`):

```text
index  0..6    joint_pos
index  7..13   joint_vel
index 14..17   fingertip_quat
index 18..20   ee_linvel
index 21..23   ee_angvel
index 24..29   prev_actions
```

`prev_actions` (schema alias `prev_action`) must be copied from the official
observation's EMA-smoothed previous-action slice when available.  Do not build
it by shifting the raw action column: a shifted raw action is not equivalent to
the deployment input.  If it was not recorded, omit it rather than fabricate it.

Actions are the raw 6-D environment action convention used by the assembly
environment.  Do not store normalized actions under `action`; normalization is
applied by the training code using statistics from the training split only.

---

## 4. Images

Accepted sources (exactly one per episode):

1. `rgb/frame_%06d.(png|jpg|jpeg)` with contiguous indices `0 .. T-1`.
2. `arrays.npz["images"]` with `uint8` RGB data and shape `[T, H, W, 3]` or
   `[T, 3, H, W]`.

Requirements:

- 8-bit RGB.  Grayscale, RGBA, palette, and float image arrays are rejected.
- Native resolution is preserved.  The dataset returns `torch.uint8 [3, H, W]`
  and never resizes.
- The target task requires original frames of at least **256x256**.  Frames
  smaller than the configured `image_size` are rejected; if
  `image_size < 256`, a warning states that the dataset is not target-compliant.
  There is no silent upscaling and no claim of 256x256 compliance for 64x64
  data.
- Every episode must have exactly `T` frames.  Missing, duplicate, or extra
  frame indices are rejected.  Mixed frame sizes within an episode are
  rejected.
- With `require_images=False`, an episode without images is accepted and
  `__getitem__` returns `image=None`.  No image is fabricated.  With the
  default `require_images=True`, missing images are a hard error.

---

## 5. Splits

`splits.json` may be written as:

```json
{
  "train": ["ep_000", "ep_001"],
  "val": ["ep_002"],
  "test": ["ep_003"]
}
```

or nested under a `"splits"` object.  Splits are **episode-level** and
**disjoint**:

- every id occurs at most once across all three splits;
- duplicate ids within a split are rejected;
- an id appearing in more than one split is rejected as leakage;
- referenced ids must exist under the root when episodes are present (and
  `RealTrajectoryDataset` always enforces existence).

`make_episode_splits(ids, ratios=(0.8, 0.1, 0.1), seed=0)` shuffles episode ids
deterministically and allocates whole episodes.  For small datasets it reserves
one episode per enabled split when possible (three episodes => one each).  When
`splits.json` is absent, `RealTrajectoryDataset` creates the same deterministic
in-memory split and emits a warning; call `save_episode_splits` to persist it.

**Normalization rule:** action/proprio statistics must be computed from the
training split only.  `compute_action_stats(dataset)` and
`compute_proprio_stats(dataset)` read only the episodes in the passed dataset
object.  Passing a validation or test dataset to them produces statistics for
that split; do not use those values to normalize training data.

---

## 6. Public Python API

```python
from models.real_dataset import (
    PROPRIO_DIM,
    PROPRIO_LAYOUT,
    PROPRIO_NAMES,
    RealTrajectoryDataset,
    describe_proprio_layout,
    load_episode_splits,
    make_episode_splits,
    compute_action_stats,
    compute_proprio_stats,
    validate_episode,
)

dataset = RealTrajectoryDataset(
    root,
    "train",
    image_size=256,
    instruction_id=0,
    image_shuffle_seed=None,
    require_images=True,
)
```

Properties: `episode_ids: tuple[str, ...]`, `num_episodes: int`,
`proprio_dim: int`.

The module exports the canonical deployment contract:

```python
PROPRIO_DIM == 30
PROPRIO_LAYOUT == (
    ("joint_pos", 7),
    ("joint_vel", 7),
    ("fingertip_quat", 4),
    ("ee_linvel", 3),
    ("ee_angvel", 3),
    ("prev_actions", 6),
)
```

`describe_proprio_layout()` returns the order, per-slice offsets, and the
explicit exclusion of `fingertip_pos_rel_fixed`.  Real deployment training
requires `dataset.proprio_dim == PROPRIO_DIM`; a shorter derived vector is a
valid interface fallback but is **not** deployment-compatible.  The dataset
returns raw `[6]` actions; normalization remains the trainer's job.

`dataset[i]` returns exactly:

| key | type / shape |
|---|---|
| `image` | `torch.uint8 [3, H, W]`, RGB, native resolution; `None` only when `require_images=False` and the episode has no images |
| `proprio` | `torch.float32 [P]` |
| `action` | `torch.float32 [6]`, raw environment action |
| `instruction_id` | `torch.long` scalar |
| `episode_id` | `str` |
| `step` | `torch.long` scalar |
| `success` | `torch.float32` scalar, episode label |

The batch contains **no `privileged_state` key** and no privileged values.

`compute_action_stats` returns CPU `float32` `(mean[6], std[6])`;
`compute_proprio_stats` returns `(mean[P], std[P])`.  Standard deviation is
population std with a minimum clamp of `eps` (default `1e-6`).

`image_shuffle_seed` is an explicit ablation control only: when set, images are
permuted within each episode with a deterministic RNG, while proprio, action,
step, and labels stay at their true indices.  It defaults to off; do not enable
it for normal training.

---

## 7. Privileged-state prohibition

`privileged_state` (peg/hole ground-truth pose, insertion depth, contact labels,
or any simulator-only quantity) is **not a model input** and **must not be a
training target** for the VLA policy or the world model.

Allowed uses:

- read-only schema/finiteness validation;
- offline evaluation and diagnostics;
- analysis in a separate evaluation script that does not feed the policy.

Forbidden uses:

- adding it to `__getitem__` or any batch passed to the model;
- using it to compute action/proprio normalization statistics;
- using it to infer the success label at training time;
- concatenating it with `proprio`;
- training a privileged teacher and silently distilling it into the deployed
  policy without an explicit, separately documented experiment.

`validate_episode` reports only `privileged_state.present` and its shape; it
never returns the values.  The training dataset drops the array after
shape/finiteness validation.

---

## 8. Failure and alignment policy

The loader rejects, with an actionable error:

- non-finite `action`, `proprio`, joint, optional proprio, or
  `privileged_state` values;
- any length different from `T` (action, proprio/joint, step, success, images,
  privileged state);
- wrong action width (not 6), wrong joint width (not 7), wrong optional width;
- missing `proprio` and incomplete joint fallback;
- optional proprio groups with gaps;
- missing/duplicate/non-contiguous RGB frames;
- grayscale/RGBA/float images, frames below the required size, mixed frame
  dimensions, and simultaneous `rgb/` + `images` sources;
- malformed/missing `meta.json`, missing `success`, duplicate episode ids;
- overlapping or malformed splits, unknown split ids, and empty selected splits.

`validate_episode(episode_dir)` returns a diagnostics dictionary instead of
raising: `ok`, `errors`, `warnings`, `arrays` (key -> shape/dtype), image
metadata, `num_steps`, `success`, `instruction_id`, `proprio_dim`, and the
privileged-state presence/shape.  It performs no padding, no resizing, and no
relabeling.

---

## 9. Tests

Temporary-fixture contract tests live in `models/test_real_dataset.py`.  They
cover episode-level disjoint splits, split-local statistics, absence of
privileged keys in batches, RGB/native-resolution preservation, raw action
shape, mismatched lengths, undersized images, legacy arrays without images,
the 30-D derived proprio order, image-array input, and single-episode roots.

Run with the project environment:

```bash
/srv/drone/Desktop/零次方/zerith_h1_mujoco/.venv/bin/python models/test_real_dataset.py
```

These tests are the only data artifacts created by this work.  They are not a
real dataset and must not be described as one.
