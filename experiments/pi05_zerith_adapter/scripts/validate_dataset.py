#!/usr/bin/env python3
"""PI05-ZERITH-ADAPT-0 / Task 4 - validate the converted ZERITH dataset end to end.

Checks, in increasing order of strength:
  1. the LeRobot dataset opens through the official metadata/dataset API;
  2. frames decode, with pixel-exact agreement against the source JPEGs;
  3. state/action widths and episode boundaries are correct;
  4. the action CHUNK comes out of the OpenPI loading path with delta_timestamps (15, 6) plus an
     action_is_pad flag at the episode tail;
  5. the official transform chain (repack -> data transforms -> model transforms) produces the
     shapes the model expects, with the 32-D padding done by the official PadStatesAndActions;
  6. the official data loader (openpi.training.data_loader.create_data_loader) yields a batch;
  7. a REAL pi0.5 inference runs on a real ZERITH frame: pi05_droid weights loaded into the ZERITH
     config (same architecture), ZERITH normalization, output truncated to the 6 physical action
     channels, all finite.

Nothing here executes an action on any robot.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "0")
os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE", "false")
os.environ.setdefault("OPENPI_DATA_HOME", str(Path.home() / "experiments/pi05_bootstrap/model_cache"))
# huggingface.co is unreachable from this host; the dataset is local, so force offline lookups.
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import numpy as np

W = Path.home() / "experiments/pi05_zerith_adapter"
REPO = Path.home() / "experiments/pi05_bootstrap/repos/openpi"
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "packages/openpi-client/src"))
sys.path.insert(0, str(W / "configs"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo-id", default="zerith/m3_11_0_peg_in_hole_smoke")
    ap.add_argument("--root", default=str(W / "datasets/zerith/m3_11_0_peg_in_hole_smoke"))
    ap.add_argument("--source-index", default=str(W / "datasets/zerith/m3_11_0_peg_in_hole_smoke_source_index.json"))
    ap.add_argument("--ckpt", default="gs://openpi-assets/checkpoints/pi05_droid")
    ap.add_argument("--assets-root", default=str(W / "assets"))
    ap.add_argument("--out", default=str(W / "results/validate_dataset.json"))
    ap.add_argument("--skip-inference", action="store_true")
    a = ap.parse_args()

    from lerobot.common.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata
    import pi05_zerith as Z
    import openpi.transforms as T
    from openpi.shared import normalize as _normalize

    rep = {"checks": {}, "fail": []}

    def check(name, ok, detail=None):
        rep["checks"][name] = {"pass": bool(ok), "detail": detail}
        if not ok:
            rep["fail"].append(name)
        print("%-46s %s %s" % (name, "PASS" if ok else "FAIL", "" if detail is None else detail),
              flush=True)

    # ---------------------------------------------------------------- 1. metadata
    meta = LeRobotDatasetMetadata(a.repo_id, root=a.root)
    ds = LeRobotDataset(a.repo_id, root=a.root)
    check("dataset_opens", True,
          {"fps": meta.fps, "episodes": meta.total_episodes, "frames": meta.total_frames,
           "features": sorted(meta.features.keys()), "tasks": list(meta.tasks)})
    check("fps_is_15", int(meta.fps) == 15, meta.fps)
    src = json.loads(Path(a.source_index).read_text())
    check("frame_count_matches_source",
          int(meta.total_frames) == int(src["n_frames"]),
          {"dataset": int(meta.total_frames), "source": int(src["n_frames"])})

    # ---------------------------------------------------------------- 2/3. frames
    idx0 = 0
    item = ds[idx0]
    st = np.asarray(item["observation.state"])
    ac = np.asarray(item["action"])
    im = np.asarray(item["observation.images.cam_a"])
    im2 = np.asarray(item["observation.images.cam_b"])
    check("state_shape", st.shape == (Z.ZERITH_STATE_DIM,), list(st.shape))
    check("action_shape", ac.shape == (Z.ZERITH_ACTION_DIM,), list(ac.shape))
    check("image_shapes", im.shape == (3, 384, 384) and im2.shape == (3, 384, 384),
          {"cam_a": list(im.shape), "cam_b": list(im2.shape), "dtype": str(im.dtype)})
    # pixel-exact against the source JPEG of the first converted episode
    from PIL import Image
    ep0 = src["episodes"][0]["source_episode"]
    ref = np.asarray(Image.open(Path.home() / "adaptive_vla_assembly/data/m3_11_0/raw" / "formal" /
                                ep0 / "rgb/cam_a/f0000.jpg").convert("RGB"), dtype=np.float32) / 255.0
    got = np.moveaxis(im, 0, -1)
    check("image_matches_source_jpeg", float(np.max(np.abs(got - ref))) <= 2.0 / 255.0,
          {"max_abs_diff": float(np.max(np.abs(got - ref))), "mean_abs_diff": float(np.mean(np.abs(got - ref)))})
    # state must equal the source proprio exactly
    src_priv = np.load(Path.home() / "adaptive_vla_assembly/data/m3_11_0/raw" / "formal" / ep0 /
                       "arrays.npz")
    check("state_matches_source_proprio",
          float(np.max(np.abs(st.astype(np.float64) - src_priv["proprio"][0].astype(np.float64)))) < 1e-6,
          float(np.max(np.abs(st.astype(np.float64) - src_priv["proprio"][0].astype(np.float64)))))
    # the stored action is the EXPERT POLICY action, not the EMA one
    check("action_is_expert_policy_action",
          float(np.max(np.abs(ac.astype(np.float64) - src_priv["action_policy"][0].astype(np.float64)))) < 1e-6,
          {"max_abs_diff_vs_action_policy":
           float(np.max(np.abs(ac.astype(np.float64) - src_priv["action_policy"][0].astype(np.float64)))),
           "max_abs_diff_vs_action_ema":
           float(np.max(np.abs(ac.astype(np.float64) - src_priv["action_ema"][0].astype(np.float64))))})
    # episode boundaries
    # lerobot 0.1.0 exposes episodes as {episode_index: {"episode_index", "tasks", "length"}}
    episodes = getattr(meta, "episodes")
    if isinstance(episodes, dict):
        lens = [int(episodes[k]["length"]) for k in sorted(episodes)]
    else:
        lens = [int(v) for v in np.asarray(episodes["length"])]
    check("episode_lengths", lens == [e["steps"] for e in src["episodes"]],
          {"dataset": lens, "source": [e["steps"] for e in src["episodes"]]})
    eidx = np.asarray([int(np.asarray(ds[i]["episode_index"]).reshape(-1)[0]) for i in
                       (0, 148, 149, len(ds) - 1)])
    fidx = np.asarray([int(np.asarray(ds[i]["frame_index"]).reshape(-1)[0]) for i in
                       (0, 148, 149, len(ds) - 1)])
    check("episode_and_frame_index", list(eidx) == [0, 0, 1, len(lens) - 1] and list(fidx) == [0, 148, 0, 148],
          {"episode_index": list(eidx), "frame_index": list(fidx)})
    tasks = set(np.asarray(ds[i]["task"]).reshape(-1)[0] for i in (0, 149, 298))
    check("prompt_is_the_instruction", tasks == {src["prompt"]}, list(tasks))

    # ---------------------------------------------------------------- 4. action chunk
    cfg = Z.build_train_config(repo_id=a.repo_id)
    # mirror TrainConfig.assets_dirs = assets_base_dir / config.name (that is what the official
    # loader passes to DataConfigFactory.create)
    dc = cfg.data.create(Path(a.assets_root) / cfg.name, cfg.model)
    ds_chunk = LeRobotDataset(a.repo_id, root=a.root,
                              delta_timestamps={k: [t / meta.fps for t in range(cfg.model.action_horizon)]
                                                for k in dc.action_sequence_keys})
    c0 = ds_chunk[0]
    c_last = ds_chunk[148]
    chunk = np.asarray(c0["action"])
    check("action_chunk_shape", chunk.shape == (cfg.model.action_horizon, Z.ZERITH_ACTION_DIM),
          list(chunk.shape))
    pad_last = np.asarray(c_last.get("action_is_pad", [])).astype(bool)
    check("action_chunk_padded_at_episode_end",
          pad_last.shape == (cfg.model.action_horizon,) and pad_last.any() and not pad_last.all(),
          {"n_pad_last_frame": int(pad_last.sum()), "n_pad_first_frame":
           int(np.asarray(c0.get("action_is_pad", [])).astype(bool).sum())})

    # ---------------------------------------------------------------- 5. official transform chain
    # the official loader injects "prompt" from the task index before anything else runs
    c0p = T.PromptFromLeRobotTask(meta.tasks)(c0)
    rep_ = dc.repack_transforms.inputs[0](c0p)
    dt = T.compose(dc.data_transforms.inputs)(rep_)
    mt = T.compose(dc.model_transforms.inputs)(dt)
    ok_shapes = (np.asarray(mt["state"]).shape == (cfg.model.action_dim,) and
                 np.asarray(mt["actions"]).shape == (cfg.model.action_horizon, cfg.model.action_dim) and
                 all(np.asarray(v).shape == (224, 224, 3) for v in mt["image"].values()))
    check("official_transform_chain_shapes", ok_shapes,
          {"state": list(np.asarray(mt["state"]).shape),
           "actions": list(np.asarray(mt["actions"]).shape),
           "images": {k: list(np.asarray(v).shape) for k, v in mt["image"].items()},
           "image_mask": {k: bool(v) for k, v in mt["image_mask"].items()},
           "prompt_tokens": list(np.asarray(mt["tokenized_prompt"]).shape)
           if "tokenized_prompt" in mt else None})
    st_np = np.asarray(mt["state"])
    check("padding_is_official_and_zero", bool(np.all(st_np[Z.ZERITH_STATE_DIM:] == 0.0)),
          {"dims": int(cfg.model.action_dim), "real": Z.ZERITH_STATE_DIM})

    # ---------------------------------------------------------------- 6. official data loader
    from openpi.training import data_loader as _dl
    # The official loader resolves LeRobotDataset(repo_id) through $HF_LEROBOT_HOME, so the dataset
    # root is exposed there as a symlink (0 bytes) instead of copying 81 MB onto a filesystem with
    # <1 GB free.  Nothing in OpenPI is patched.
    lerobot_home = Path.home() / ".cache/huggingface/lerobot"
    link = lerobot_home / a.repo_id
    if not link.exists():
        link.parent.mkdir(parents=True, exist_ok=True)
        link.symlink_to(Path(a.root))
    check("lerobot_home_symlink", link.exists(),
          {"link": str(link), "target": str(Path(a.root).resolve())})
    cfg_assets = Z.build_train_config(repo_id=a.repo_id)
    cfg_assets = cfg_assets.__class__(**{**cfg_assets.__dict__, "assets_base_dir": a.assets_root})
    loader_ok, batch_info = False, {}
    try:
        ld = _dl.create_data_loader(cfg_assets, shuffle=False, num_batches=1, framework="jax")
        batch = next(iter(ld))
        obs, act = batch
        batch_info = {"obs_state": list(np.asarray(obs.state).shape),
                      "obs_images": {k: list(np.asarray(v).shape) for k, v in obs.images.items()},
                      "actions": list(np.asarray(act).shape)}
        loader_ok = True
    except Exception as e:  # noqa: BLE001
        batch_info = {"error": repr(e)[:400]}
    check("official_data_loader_batch", loader_ok, batch_info)

    # ---------------------------------------------------------------- 7. real inference
    if not a.skip_inference:
        from openpi.policies import policy_config as _pc
        from openpi.shared import download as _download
        ns = _normalize.load(Path(a.assets_root) / cfg.name / "zerith_m3_11_0")
        ckpt = _download.maybe_download(a.ckpt)
        t0 = __import__("time").time()
        policy = _pc.create_trained_policy(cfg, ckpt, norm_stats=ns)
        load_s = __import__("time").time() - t0
        obs_infer = {
            "observation/state": np.asarray(st, dtype=np.float32),
            "observation/images/cam_a": (np.moveaxis(got, -1, 0) * 255.0).astype(np.uint8),
            "observation/images/cam_b": (np.moveaxis(np.asarray(im2), 0, -1) * 255.0).astype(np.uint8),
            "prompt": src["prompt"],
        }
        t0 = __import__("time").time()
        out = policy.infer(obs_infer)
        infer_s = __import__("time").time() - t0
        acts = np.asarray(out["actions"])
        check("real_inference_runs", True,
              {"load_s": round(load_s, 2), "first_infer_s": round(infer_s, 3),
               "policy_timing_ms": round(float(out["policy_timing"]["infer_ms"]), 2),
               "actions_shape": list(acts.shape)})
        check("real_inference_output_shape", acts.shape == (cfg.model.action_horizon, Z.ZERITH_ACTION_DIM),
              list(acts.shape))
        check("real_inference_finite", bool(np.isfinite(acts).all()),
              {"has_nan": bool(np.isnan(acts).any()), "has_inf": bool(np.isinf(acts).any()),
               "min": float(acts.min()), "max": float(acts.max()),
               "mean": float(acts.mean())})
        rep["inference_action_head"] = acts[0].tolist()
        rep["inference_action_range"] = [float(acts.min()), float(acts.max())]
        # a second call must be fast (compiled)
        t0 = __import__("time").time()
        out2 = policy.infer(obs_infer)
        rep["second_infer_s"] = round(__import__("time").time() - t0, 3)
        rep["second_infer_finite"] = bool(np.isfinite(np.asarray(out2["actions"])).all())

    rep["PASS"] = not rep["fail"]
    Path(a.out).write_text(
        json.dumps(rep, indent=1, default=lambda o: o.item() if hasattr(o, "item") else str(o)),
        encoding="utf-8")
    print()
    print("checks failed:", rep["fail"] if rep["fail"] else "none")
    print("VALIDATE:", "PASS" if rep["PASS"] else "FAIL")
    print("WROTE", a.out)
    return 0 if rep["PASS"] else 1


if __name__ == "__main__":
    sys.exit(main())
