# M4.0 — 00 Inventory（代码与数据审计）

阶段：**M4.0 Policy-Distribution-Aware Belief + π0.5 Closed-Loop**
分支：`m4-policy-distribution-vla-closed-loop`（从 `62147db` 建立，未覆盖任何历史分支/提交）

## 1. 版本与保护对象

| 项 | 状态 |
|---|---|
| 起始 HEAD | `62147db` M3.14-R2 final（存在性已用 `git cat-file -t` 确认为 commit） |
| 工作树 | 干净（`git status --porcelain` = 0） |
| 分支历史 | 已保留 `m3.12.2-…`、`m3.12.3-vla-closed-loop`、`m3.14-microstage-belief-closed-loop` |
| A1 原始 checkpoint | 不动（`experiments/pi05_belief_adapt/checkpoints/pi05_belief_zerith/lora_a1_best`） |
| π0.5 Player / 推理主体 / 解码 / EMA | 不动；M4.0 只加**外部** Bridge / Adapter / OOD Monitor |
| 环境奖励与成功判据 | 不动 |
| Stage 0 / M3.13 / M3.14 / R2 数据与 checkpoint | 不覆盖、不删除 |

## 2. 关键路径

| 内容 | 路径 |
|---|---|
| Stage 0 数据与注册表 | `results/stage0/{probe,registry,belief,validation.json}` |
| Stage 0 报告 | `docs/STAGE0_REPORT.md` |
| Stage 0 Belief 集成（6 个 pkl） | `results/stage0/belief/ensemble_*.pkl` |
| 在线 Belief 特征（R2，逐位一致） | `experiments/pi05_belief_adapt/m3_14/online_belief_features.py` |
| π0.5 真实推理链 | `experiments/pi05_belief_adapt/m3_13/pi05/{pi05_server,pi05_closed_loop,pi05_decode,pi05_common,pi05_infer_once,obs_check}.py` |
| M3.13 报告 | `docs/M3.13_{VLA_CLOSED_LOOP_REPORT,GEOMETRY_AUDIT,VISION_DIAGNOSIS,PI05_INFERENCE}.md` |
| M3.14 / R2 报告 | `docs/M3.14_{MICROSTAGE_BELIEF_CLOSED_LOOP,ACTIVE_RADIAL_PROBING_REPORT,R2_ONLINE_BELIEF_AND_C,R2_MULTIEPISODE_PROTOCOL}.md` |
| 微米滑台审计 | `results/m3_14_microstage/actuator_audit.json` |
| R2 A/B/C 数据 | `results/m3_14_microstage/active_probing/` |

## 3. 环境（split 必须严格遵守）

`results/stage0/registry/environments.json`：30 个环境，**train 18 / val 6 / test 6**。
**test 环境从未参与任何训练、归一化、阈值选择或调参**（已逐轮核对）。
**注意**：M3.14-R2 在 L020_S1 / L070_S1（train）与 L020_S3（val）上调过协议与常量，
因此这三个环境在 M4.0 中仍属 train/val，未被"暴露"为测试环境；6 个 test 环境保持干净。

## 4. 资源

| 资源 | 状态 |
|---|---|
| 本地磁盘 | `/` 87G/125G，**32 GB 可用** |
| 远程磁盘 | `/` 约 86 GB 可用（2026-12-07 实测） |
| GPU0 | 约 90 GB 空闲（RTX PRO 6000 95 GB）；GPU1 属他人，禁碰 |
| 宿主 load | ~600（24 核），严重拥挤 → 长任务必须 nohup + 轮询 |
| 已有训练进程 | 未发现属于本项目的长跑训练；未终止任何他人进程 |

## 5. 继承的四条硬结论（M4.0 不得重测或推翻）

1. **RTX 不可用**（NVML 内核 595.99.02 vs 用户态 595.112.07），17 用例穷尽；NewtonWarp 依赖 Newton 物理，
   Factory 孔件在 Newton 下 articulation=0 → **任务内真实 RGB 不可得**。视觉通道只能用真实录像帧，**非闭环**。
2. **Factory 机械臂**：settle 后静止精度 0.000 µm，但闭环下降速率 ~15 µm/步、单命令响应 0–250 µm 不可重复、
   动作空间仅 4 自由度（dim 3/4 无权限）、失败帧 peg 残余倾斜 2.026°（`25·tanθ=884 µm`）。
3. **π0.5 真实推理可用**：加载 10.13 s、稳态 0.0477 s ≈ 21 Hz、显存 7.57 GB，30 步真实 `env.step` 闭环已跑通但**任务未成功**。
4. **Belief 在线 OOD**：55.75% 行越界、max |z|=5.03（dact）、μ 漂移 51.7→141.4 µm（真值 22）/74.8→196.1（真值 70），
   导致 R2 的 C 组力积分比 B 高 20.1%/29.8%。**不能把 R2 的失败模型直接用于控制。**

## 6. 并行工作流（本轮已启动）

| Track | 内容 | 子代理 |
|---|---|---|
| A | π0.5 动作链路审计 → 外部 Action Bridge → A1 基线闭环 → Shadow Mode | 已启动 |
| B | 分布偏移逐维根因 → policy-distribution 管线 → 协议对齐/适配 → OOD Monitor → 信念稳定性 | 已启动 |
| C | Raw History vs Physical Belief 双 Adapter + 公平性 | 待启动（依赖 A 的 Shadow 数据） |
| D | 正式 A/B/C（6 test 环境 × 10 配对初始状态 × 3 组 = 180 Episode）+ 统计 | 待启动（依赖 A/B/C） |
