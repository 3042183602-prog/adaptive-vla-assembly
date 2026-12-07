# M4.0-R 00 Inventory — 关键线索（主控已在本会话内实测过，必须先复核）

## 最重要的线索：历史成功很可能已经在本会话被复现过

本会话（M3.13 阶段）用**冻结 PPO `Factory.pth`** 跑过一次插入可达性对比，结论是：

| 孔资产 | 最大穿透深度 | 是否成功 |
|---|---:|---|
| **原始 factory 孔** `factory_hole_8mm.usd`（盲孔、径向约 507 µm、孔口 45°×1 mm 倒角） | **24.99 mm** | **3/3 成功** |
| Stage 0 自建资产 L020/L040/L070/L130/L260/L480/L700（通孔、无倒角） | 0.03–0.48 mm | 0/… 全失败 |

同时本会话还测到（见 `docs/M3.13_VLA_CLOSED_LOOP_REPORT.md` §3、§10）：
- 失败帧 peg 残余倾斜 **2.026°**、侧向偏移仅 **0.44 µm**、浸入 0.464 mm；
- 判据 `25·tanθ = 884 µm`（θ=2.026°），远大于 20/70/700 µm 的径向间隙；
- 加 45°×1 mm 倒角后 Stage 0 资产**仍然失败**（20/70/700 µm 全卡在 0.53–0.81 mm）；
- 落球测试证明自建孔在 PhysX 里**确实是通孔**（r=3.993 mm 球能穿过）；
- 原始孔**是盲孔**，孔底 z≈0，所以 `max_depth 24.99 mm` = **插到孔底**，也就是任务 success 判据（`held_z − fixed_z < 1 mm`）满足。

### 由此得到的第一优先假设（必须优先证伪/证实）

**H1：历史 PPO 成功跑在"原始 factory 孔资产"上；M4.0 的 0/28 跑在"Stage 0 自建资产"上 —— 两者不是同一个环境。**
若 H1 成立，则"历史成功不可复现"是假问题，真正的问题是**资产替换导致的几何差异（孔口倒角缺失 + 盲孔/通孔 + 孔深不同）**。

**关键：24.99 mm 是"插到盲孔底"，而 Stage 0 通孔的 success 需要穿透到 z=−3 mm 之后，两者的 success 判据在几何上不等价。** 这一点必须以证据确认，不能靠文字推断。

## 必须复核的证据位置

- `docs/M3.13_GEOMETRY_AUDIT.md`（原始孔 vs 自建孔的实测半径/孔深/倒角；视觉网格 vs 碰撞网格）
- `docs/M3.13_VLA_CLOSED_LOOP_REPORT.md` §3（PPO 可达性表）、§10（崩溃二分与倒角实验）
- `docs/M4.0-0_DECISION_VERDICT.md`（当前 M4.0 的 0/28、109.79 N、100% OOD）
- Stage 0 注册表：`/home/student4/results/stage0/registry/environments.json`
- 原始资产：`/tmp/https/omniverse-content-production.s3-us-west-2.amazonaws.com/Assets/Isaac/6.0/Isaac/IsaacLab/Factory/{factory_hole_8mm.usd,factory_peg_8mm.usd,franka_mimic.usd}`
- PPO checkpoint：`/home/student4/IsaacLab/logs/rl_games/Factory/2026-11-27_19-38-27/nn/Factory.pth`（212,885,999 B）
- PPO 配置：`/home/student4/IsaacLab/source/isaaclab_tasks/isaaclab_tasks/contrib/factory/agents/rl_games_ppo_cfg.yaml`
- M4.0 Track A 的 0/28 原始记录：`results/M4_0/trackA/a3_baseline/`（28 个 149 步 Episode、4,172 次 env.step、峰值 109.7867 N）
- `results/M4_0/trackA/a1_audit/a1_audit.json`（30 步真实回放的逐位对账）

## 历史成功数字（用户提供，需找原始日志对应）

| Episode | Reward | Steps | Success |
|---|---:|---:|---|
| 1 | 389.96 | 149 | True |
| 2 | 377.40 | 149 | True |
| 3 | 393.97 | 149 | True |

PPO 冒烟训练：best reward 106.26、16 envs；正式训练 512 envs；rl_games PPO；多次 checkpoint；官方 Runner 评估。
**必须找到这些数字对应的原始 Episode 日志与 checkpoint SHA256；找不到就明确标"证据缺失"，不得用其他 checkpoint 冒充。**
