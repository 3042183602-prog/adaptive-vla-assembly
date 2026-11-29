# PROJECT_STATE

Updated: 2026-11-28 16:04 +08:00
Scope: adaptive_vla_assembly (Factory PegInsert visual behavior cloning)

## Live status page (read-only, no credentials)

- Public URL: https://circus-authors-direct-prospect.trycloudflare.com
- JSON: https://circus-authors-direct-prospect.trycloudflare.com/status.json
- Auto-refresh: 30 s
- Tailscale IP of server: 100.82.76.22 (http://100.82.76.22:8099 also works on the tailnet)
- The quick tunnel URL changes if the cloudflared process restarts.

## Remote GPU server (verified live)

- Host: 10.8.12.110
- SSH port: 22
- User: student4
- Authentication: managed out-of-band by the main operator; credentials are NOT stored in this repository or this file.
- Isaac Lab: /home/student4/IsaacLab
- Python: /home/student4/IsaacLab/env_isaaclab/bin/python
- Isaac Lab version: 3.0.0
- Task: IsaacContrib-Factory-PegInsert-Direct
- GPU: 2 x NVIDIA RTX PRO 6000 Blackwell Workstation Edition, 97887 MiB each
- GPU allocation: formal PPO on GPU 0. GPU 1 is occupied by another user's Strata services; do not use or kill those processes.
- Disk: / has 41G available (99% used at last check); monitor before large collection.

## Verified live training state

Completed at 2026-11-28 11:51 +08:00, checked at 16:03:

- Formal PPO: **1500/1500 epochs, completed normally** (MAX EPOCHS NUM, no crash)
- Total: 98,238,464 frames, 20.41 h, final log reward 378.9169
- Best checkpoint reward: **383.17807** (Factory.pth, 05:25)
- Final periodic checkpoint: last_Factory_ep_1500_rew_378.9169.pth
- Do not start another formal PPO run unless explicitly requested.
- GPU0 is now used by another student's job; our eval uses spare memory only.
- Throughput: approximately 1,700-2,100 fps total (varies with GPU contention)
- Do not start a second formal PPO run.
- Formal run dir: /home/student4/IsaacLab/logs/rl_games/Factory/2026-11-27_19-38-27
- Latest best checkpoint: .../nn/Factory.pth (212,885,999 bytes, 2026-11-27 20:41)
- Periodic checkpoint: .../nn/last_Factory_ep_100_rew_370.70557.pth
- TensorBoard events: .../summaries/
- Smoke checkpoint (separate, 16-env 100-iteration run): /home/student4/IsaacLab/logs/rl_games/Factory/2026-11-27_18-51-43/nn/Factory.pth
- Formal log: /home/student4/ppo_formal.log

## Independent PPO evaluation

The old eval script was blocked by a missing rl_games RNN-state initialization and
only produced a traceback. scripts/m3_1_eval.py was corrected with player.reset()
and uploaded to /home/student4/m3_1_eval.py.

Verified one-episode evaluation of the formal checkpoint (Factory.pth):
- loaded: true
- steps: 149
- reward: 363.518626
- success_any_step: true
- success_final_step: true
- output: /home/student4/m3_1_eval_formal/eval.json

Evaluation batches currently verified:
- 10 episodes on the 20:41 checkpoint: 10/10 success (9 from the first 20-episode
  batch log plus the separate 1-episode run).
- 11-episode continuation on the 21:07 checkpoint: **11/11 successful**
  (eval.json written; mean reward 377.731852, mean steps 149).
- Therefore the 20-episode evaluation target is exceeded: **21/21 successful
  episodes** across two adjacent checkpoints (10 at 20:41 + 11 at 21:07).
  This is not a single-checkpoint 20-episode run; the checkpoint revision is
  reported explicitly.
- The **final best checkpoint (383.17807)** is now being evaluated for 20
  independent episodes in ~/m3_1_eval_final_20. Its result is not yet available
  and must not be conflated with the 21/21 result above.

## Remote data state

- /home/student4/m3_1_data: five old episodes from the zero_action_debug collector;
  arrays.npz ~2.2 KB each, no RGB, not expert trajectories.
- First real PPO RGB episode: /home/student4/m3_1_real_rgb/ep_000
  - 149 frames, 256x256 JPEG quality 95 (subsampling 0)
  - single-episode success=true; success_step sum=123
  - arrays.npz: action [149,6], obs_policy [149,19], proprio [149,30],
    privileged_state [149,24], success_step, reward, terminated/truncated
  - meta.json: success=true (label added after first collection), camera pose,
    proprio layout, prev_actions source, privileged layout
  - local validation copy: coordination/real_sample_ep_000; first frame:
    coordination/first_real_rgb_256.jpg
  - loader validation: validate_episode ok, RealTrajectoryDataset len=149,
    image uint8 [3,256,256], proprio [30], action [6],
    proprio[:,24:30] == obs_policy[:,13:19], proprio[:,14:18] == obs_policy[:,3:7]
- Five real PPO RGB episodes: /home/student4/m3_1_real_rgb_5
  - 5/5 successful, 745 frames, 256x256 JPEG quality 95
  - all five have success=true and the same 30-D proprio contract
- scripts/m3_1_collect_real.py is the new collector (not the old no-camera
  m3_1_collect.py). It uses CameraCfg at 256x256, JPEG q95/4:4:4, player.reset(),
  a real checkpoint only, and fails loudly on missing camera/fields.
- The old /home/student4/m3_1_data is NOT target data and must not be used.

## Current blockers

- 20-episode independent PPO evaluation is still running; do not generalize the
  current partial successes to a final rate.
- Only one real expert episode exists; the 5-episode batch has not finished.
- Disk headroom is 41G; monitor before bulk capture.
- GPU 1 is occupied by another user; keep all work on GPU 0.

## Local project

- Contract: docs/DATA_CONTRACT.md (30-D proprio, episode-level splits, train-only stats)
- Dataset: models/real_dataset.py
- Model/preprocessing: models/vision_policy.py, models/preprocessing.py
- Training: models/train_real.py
- Deployment: models/isaac_deploy.py
- Ablations: models/run_visual_ablation.py
- 30-D proprio order:
  joint_pos[7], joint_vel[7], fingertip_quat[4], ee_linvel[3], ee_angvel[3], prev_actions[6]
- Excluded privileged observation: fingertip_pos_rel_fixed (policy obs[0:3])
- Image policy: store native >=256 RGB; resize only online at train/deploy.

## Agent dependencies

- Agent 1: read-only monitor of formal PPO on the remote host; must not start a duplicate run.
- Agent 2: remote RGB collector and first real episode; main operator handles SSH/auth and uploads scripts.
- Agent 3: dataset interface frozen; assist only with real-data ingestion.
- Agent 4: integrate first real trajectory into existing training; no new synthetic training.
- Agent 5: research complete; no new literature task this round.
- Agent 6: acceptance after real PPO eval and real RGB episode exist.
