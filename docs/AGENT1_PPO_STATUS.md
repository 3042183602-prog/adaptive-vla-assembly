# Agent 1 — PPO training/evaluation status audit

**Snapshot:** 2026-11-27T20:18+08:00  
**Host:** `newyi-Victus-by-HP-Gaming-Laptop-15-fa2xxx` (local laptop, not the GPU training host)  
**Task status:** **BLOCKED** — no PPO log/checkpoint is accessible, and this machine has no usable NVIDIA driver or Isaac Lab. No new training run was started.

## Bottom line: requested metrics

| Requested value | Independently verified result |
|---|---|
| Latest PPO epoch | **NONE** |
| Cumulative environment interactions (frames) | **NONE** |
| PPO reward | **NONE** |
| True assembly success rate from an independently evaluated checkpoint | **NONE** |
| “512 envs” run | **UNVERIFIED** — prose claim only; no log, checkpoint, run directory, or process found |

The only numeric PPO results available locally are statements inside prior reports. They are not backed by a log, checkpoint, TensorBoard event file, or process state, so this audit does not promote them to measured results.

## Evidence observed

### Project state

- Project: `/srv/drone/Desktop/零次方/adaptive_vla_assembly`
- No `logs/` directory exists in the project.
- No `.git` repository; cannot use commit history as provenance.
- Project contents at snapshot are code/docs plus one local checkpoint:
  - `models/ckpt_smoke.pt` — 7,335,890 bytes, SHA-256 `8667b0c700955d8ca529f054b77b73ec118f0910a61d567303f60c61a1fdc7ad`
  - `models/smoke_metrics.json` — SHA-256 `dc33930e79432ee7449aa95cb539fd89d7b3eb967b3e6118f6d7c7dd1a61fe25`
- The local checkpoint is **not a PPO checkpoint**. Loading it with the existing CPU venv gives:
  - `model_class = "VisionProprioPolicy"`
  - `format_version = 1`, `train_step = 50`
  - keys: `action_stats, format_version, model_class, model_config, model_state_dict, optimizer, optimizer_state_dict, train_step`
  - `smoke_metrics.json` records `data.kind = "synthetic"`, 50 optimizer steps, CPU, 50 synthetic batches. It is a behavior-cloning smoke artifact, not an assembly policy with a measured success rate.
- No local artifact matching any of these was found under the project tree:
  - `**/Factory.pth`
  - `**/nn/*.pth`
  - `**/ppo_smoke.log`
  - `**/m3_1_eval/**`
  - `**/m3_1_data/**`
  - `**/eval.json`
  - `**/*rl_games*` (only the project shell/Python scripts matched, not a run directory)

### Training/evaluation scripts present (read only)

- `scripts/train_ppo.sh` — template for 64 envs, 500 iterations, seed 0; it was **not** run here.
- `scripts/eval_policy.sh` — template for 100 episodes; it was **not** run here.
- `scripts/m3_1_eval.py` — currently 4,119 bytes, modified at 2026-11-27T20:16:37+08:00; it expects a CUDA/Isaac Lab runtime and a checkpoint argument. No `eval.json` or evaluation log exists.
- `scripts/m3_1_collect.py` — collector; no local `m3_1_data` directory exists.

### Host/runtime checks

- `nvidia-smi` exists but fails: **“NVIDIA-SMI has failed because it couldn't communicate with the NVIDIA driver.”**
- System `python3` has **no `torch`** installed.
- `isaaclab`, `isaacsim`, and `isaaclab_tasks` all fail to import (`ModuleNotFoundError`).
- `~/IsaacLab`, `~/isaacsim`, `~/isaac-sim`, and `/opt/isaac*` do not exist.
- The existing `zerith_h1_mujoco/.venv` has `torch 2.15.0+cpu`; `torch.cuda.is_available() == False`, CUDA device count 0.
- No PPO/rl_games/Isaac training process is running. A generic `ps` scan shows only editor/tooling Python processes.
- Missing local paths checked explicitly: `~/ppo_smoke.log`, `~/m3_1_eval`, `~/m3_1_data`, `~/IsaacLab`, and `~/logs`.
- **DSH SSH access:** `ssh_list` returns `{"hosts": []}`. No remote host is configured for the SSH tool, so no remote read-only check was performed.
- `~/.ssh/config` contains only two unrelated LAN entries, both user `orangepi`: `192.168.50.20` and `192.168.8.189`. No GPU/Isaac Lab host is configured there.
- Concurrently, at 20:16:37 a *different* local process (PIDs 176227/176230) attempted an ad hoc password SSH to `student4@10.8.12.110` to run `~/run_eval.sh` and inspect `~/m3_1_eval.log`. This is not a DSH-configured host, its result is not part of this audit, and this agent did not use its credentials or process. It does not make any remote PPO artifact accessible to this audit.

## Prior prose claims (recorded, but **not verified**)

These are the only PPO numbers available locally. They are quoted from reports and must not be treated as independently measured:

- `docs/M3.0_REPORT.md` (SHA-256 `e5dfec744a824943b8864da038d366d72e231d7c7c8d1254f2d083ee1af45643`):
  - claims a 16-env smoke run at epoch 27/100, 53,248 frames, best reward moving 63.78 → 99.79; claims 14 saves at `~/IsaacLab/logs/rl_games/Factory/2026-11-27_18-51-43/nn/Factory.pth`.
- `docs/M3.1_REPORT.md` (SHA-256 `b3bb13c6a250bf361916b69b1c385edcd909284c5278f2f1bde9c1b8c6c07634`):
  - claims the 16-env run reached epoch 51/100 and 102,400 frames with best reward 106.26;
  - then claims 100/100 iterations completed with best reward 106.26 and the same checkpoint path;
  - separately claims a later formal PPO run with **512 envs, ~2,000 fps, checkpoints continuously saved**;
  - the same report says the 20-episode real success-rate evaluation was never obtained and that its log was 0 bytes.
- **“512 envs” is explicitly marked UNVERIFIED** by this audit. No local or DSH-accessible log, checkpoint, run directory, TensorBoard event, or process supports it. It is not corroborated by the artifact-free 16-env claims on this machine.

## Exact commands used (read-only)

```bash
date -Is; hostname; uname -a
nvidia-smi
python3 - <<'PY'
try:
 import torch
 print(torch.__version__, torch.version.cuda, torch.cuda.is_available(), torch.cuda.device_count())
except Exception as e:
 print(type(e).__name__, e)
PY
python3 - <<'PY'
for m in ('isaaclab','isaacsim','isaaclab_tasks'):
 try:
  __import__(m); print(m, 'OK')
 except Exception as e:
  print(m, type(e).__name__, e)
PY
ls -ld "$HOME/IsaacLab" "$HOME/isaacsim" "$HOME/isaac-sim" /opt/isaac*
ls -la "$HOME/ppo_smoke.log" "$HOME/m3_1_eval" "$HOME/m3_1_data" "$HOME/logs"
ps -eo pid,ppid,etime,stat,pcpu,pmem,args --sort=-pcpu | grep -Ei 'ppo|rl_games|isaac|train.py|m3_1'
sha256sum models/ckpt_smoke.pt models/smoke_metrics.json docs/M3.0_REPORT.md docs/M3.1_REPORT.md
/srv/drone/Desktop/零次方/zerith_h1_mujoco/.venv/bin/python - <<'PY'
import torch
d = torch.load('models/ckpt_smoke.pt', map_location='cpu', weights_only=False)
print(sorted(d.keys()))
print(d['model_class'], d['train_step'], d['model_config'])
PY
```

DSH tool queries (read-only): `ssh_list({})` → `{"hosts": []}`; `glob` searches for `**/Factory.pth`, `**/nn/*.pth`, `**/ppo_smoke.log`, `**/m3_1_eval/**`, `**/m3_1_data/**`, `**/eval.json`, and `**/*rl_games*` under the project parent.

## Verified vs unverified

**Verified**

- The local laptop cannot run Isaac Lab or CUDA evaluation.
- No PPO checkpoint, training log, evaluation log, or run directory is present under the project tree or the checked home paths.
- The only checkpoint inside this project is a 50-step synthetic behavior-cloning smoke checkpoint, not a PPO policy.
- `ssh_list` has no configured host, so the claimed remote run cannot be inspected through DSH SSH.
- The two prior reports themselves admit the success-rate evaluation was not obtained.

**Unverified**

- Any PPO epoch, frame count, throughput, reward, or checkpoint save count.
- The existence and completion of the 16-env 100-iteration run.
- The existence of the 512-env run and its ~2,000 fps claim.
- Any true assembly success rate.

## Missing access/data

1. A configured SSH host (or an approved direct shell) for the GPU machine that holds `~/IsaacLab` and the PPO run directory. `ssh_list` is empty; the ad hoc `student4@10.8.12.110` process observed above is not an accessible DSH host and was not used.
2. The claimed checkpoint `~/IsaacLab/logs/rl_games/Factory/2026-11-27_18-51-43/nn/Factory.pth`, plus its training stdout/log and TensorBoard events.
3. The claimed 512-env run directory, command line, log, and latest checkpoint.
4. `~/m3_1_eval/eval.json` / episode-level evaluation records and the corresponding `~/m3_1_eval.log`.
5. Isaac Lab 3.0 + Isaac Sim, a working NVIDIA driver/GPU, and the Factory PegInsert task assets for an independent evaluation.
6. If an independent evaluation is to be more than a checkpoint replay: the exact evaluation protocol (episode count, success predicate, deterministic action setting) and any task data needed to reproduce the official success criterion.

## What was not done

- No training run was started.
- No evaluation episode was run.
- No model files were edited or written.
- No remote command was executed; the only remote attempt observed belongs to a different local process and was not used.

## Unblocking procedure for the delegating agent

1. Configure the GPU host in DSH SSH (or provide a scoped shell) and verify it with a read-only `hostname; nvidia-smi`.
2. Run read-only checks on that host:
   ```bash
   ls -lh ~/IsaacLab/logs/rl_games/Factory/2026-11-27_18-51-43/nn/Factory.pth
   tail -n 100 ~/ppo_smoke.log
   find ~/IsaacLab/logs/rl_games -maxdepth 4 -type f | sort
   nvidia-smi
   ps -eo pid,etime,args | grep -E 'train.py|rl_games'
   cat ~/m3_1_eval/eval.json
   ```
3. Only after a real checkpoint and a complete eval record exist, copy them to a controlled location and run the official play/eval path for a stated number of episodes. Report the actual success predicate and per-episode outcomes.
4. Keep “512 envs” marked unverified until its own log/checkpoint is produced.

---
*Audit was limited to local read-only inspection and DSH tool queries. No metric above is inferred, extrapolated, or copied from prose into a measured result.*
