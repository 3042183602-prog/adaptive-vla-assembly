"""T2.1 Task 3 - A1 (pi05_base + LoRA) real JAX GPU-0 inference. Weights untouched."""
import hashlib, json, sys, time
from pathlib import Path
OUT = Path.home() / "experiments/pi05_belief_adapt"
sys.path.insert(0, str(OUT / "scripts")); sys.path.insert(0, str(OUT / "configs"))
import numpy as np, jax, jax.numpy as jnp
import flax.nnx as nnx
import openpi.shared.nnx_utils as nnx_utils
import openpi_train_util as U
import pi05_belief_zerith as CFG

CK = OUT / "checkpoints/pi05_belief_zerith/lora_a1_best"
def sha_dir(d):
    h = hashlib.sha256()
    for p in sorted(Path(d).rglob("*")):
        if p.is_file():
            h.update(p.relative_to(d).as_posix().encode()); h.update(p.read_bytes())
    return h.hexdigest()
rep = {"checkpoint_dir": str(CK), "checkpoint_sha256": sha_dir(CK),
       "weights_modified": False, "device": str(jax.devices())}
cfg = CFG.build_train_config(exp_name="t21_a1_infer", batch_size=32, num_workers=0, num_train_steps=3000)
mesh = U.make_mesh(1)
t0 = time.time()
state, _ = U.init_train_state(cfg, jax.random.key(0), mesh, resume=False)
jax.block_until_ready(state)
mgr = U.make_manager(CK, max_to_keep=1)
steps = tuple(mgr.all_steps())
state, _ = U.restore_lora(mgr, state, cfg, step=max(steps), include_opt_state=False)
jax.block_until_ready(state); mgr.close()
rep["restored_step"] = int(state.step); rep["load_seconds"] = round(time.time()-t0, 2)
model = nnx.merge(state.model_def, state.params); model.eval()
obs_spec, act_spec = cfg.model.inputs_spec(batch_size=1)
imgs = {k: jnp.zeros(v.shape, v.dtype) for k, v in obs_spec.images.items()}
masks = {k: jnp.ones(v.shape, v.dtype) for k, v in obs_spec.image_masks.items()}
masks["right_wrist_0_rgb"] = jnp.zeros_like(masks["right_wrist_0_rgb"])
obs = type(obs_spec)(images=imgs, image_masks=masks, state=jnp.zeros(obs_spec.state.shape, obs_spec.state.dtype),
                     tokenized_prompt=jnp.zeros(obs_spec.tokenized_prompt.shape, obs_spec.tokenized_prompt.dtype),
                     tokenized_prompt_mask=jnp.zeros(obs_spec.tokenized_prompt_mask.shape, obs_spec.tokenized_prompt_mask.dtype))
fn = nnx_utils.module_jit(model.sample_actions)
noise = jax.random.normal(jax.random.key(1), (1, cfg.model.action_horizon, cfg.model.action_dim))
t0 = time.time()
out = fn(jax.random.key(7), obs, noise=noise); jax.block_until_ready(out)
rep["first_call_seconds"] = round(time.time()-t0, 3)
t0 = time.time(); out2 = fn(jax.random.key(7), obs, noise=noise); jax.block_until_ready(out2)
rep["steady_seconds"] = round(time.time()-t0, 3)
a = np.asarray(out)
rep["inputs"] = {"state": list(obs.state.shape), "images": {k: list(v.shape) for k, v in obs.images.items()},
                 "image_masks": {k: int(v.sum()) for k, v in obs.image_masks.items()},
                 "tokenized_prompt": list(obs.tokenized_prompt.shape)}
rep["output"] = {"shape": list(a.shape), "horizon": int(a.shape[1]), "action_dim": int(a.shape[2]),
                 "zerith_action_dim": 6, "finite": bool(np.isfinite(a).all()),
                 "min": float(a.min()), "max": float(a.max()), "first6": a[0, 0, :6].tolist(),
                 "pad6_32_maxabs": float(np.abs(a[..., 6:]).max())}
dev = jax.local_devices()[0].memory_stats() or {}
rep["gpu0_mem_gb"] = {k: round(float(v)/1e9, 2) for k, v in dev.items() if isinstance(v, (int, float))}
rep["deterministic_same_noise"] = bool(np.array_equal(a, np.asarray(out2)))
rep["trainable_params"] = U.param_report(cfg, state.params)["n_params_trainable"]
print("=== RESULT " + json.dumps(rep, indent=1, default=str))
(OUT / "t2_1_pilot").mkdir(exist_ok=True)
json.dump(rep, open(OUT / "t2_1_pilot/a1_inference.json", "w"), indent=1, default=str)

