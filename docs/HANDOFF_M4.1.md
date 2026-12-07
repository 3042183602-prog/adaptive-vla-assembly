# HANDOFF — 新对话从这里开始（M4.1 进行中）

> 把这份文件全文贴给新对话，或让新对话先读它。**不要重新设计研究方向。**

## 0. 一句话现状

研究目标冻结不变：**历史交互 → 环境信念 → VLA 动作调整 → 自适应精密装配**。
当前已证明"Belief 本身可用，但三个通道各自截断"；**π0.5 在本执行器上做不出插入**，A/B/C 正式评估在等两个门禁结果。

## 1. 仓库与版本（先核对，勿假设）

- 仓库：`/srv/drone/Desktop/零次方/adaptive_vla_assembly`
- 分支：**m4.1-factory-abc**（从 `006c053` 建立），HEAD 见 `git log --oneline -1`，**工作树应干净、未 push**
- 远程仿真机：`m361-lab`；Isaac python `/home/student4/IsaacLab/env_isaaclab/bin/python`（**无 JAX**）；JAX 在 `/dev/shm/pi05_venv/bin/python`（**无 Isaac**）→ π0.5 必须**双进程 + localhost socket**
- 宿主 load ~600（24 核）；长任务用 `nohup setsid ... &` + 轮询；**禁用** `pgrep/pkill -f`、`nvidia-smi`（会挂住）；GPU0 可用、GPU1 属他人

## 2. 必须先读的权威文件（按顺序）

1. `experiments/M4_1_FACTORY_ABC/00_inventory/INVENTORY.md` — 本轮冻结项与继承事实
2. `experiments/M4_1_FACTORY_ABC/00_inventory/GATES_G11_G12_G13.md` — 三项补充硬门禁
3. `docs/M4.0_R_Simulation_Regression_Report.md` — **历史成功复现 + 0/28 归因**（本轮最重要的一份）
4. `experiments/M4_0_R/02_environment_diff/HISTORICAL_VS_CURRENT_ENV_DIFF.md` — 21 项环境差异表
5. `docs/M4.0-0_DECISION_VERDICT.md` — 四项决策价值审计的放行判定
6. `docs/M4.0_TRACKB_BELIEF_RELIABILITY.md` — Belief OOD 根因（`dact` 是协议特征）与协议对齐结果
7. `docs/STAGE0_REPORT.md` — 30 环境/300 回合数据集与 Belief 训练结果

## 3. 已确立的硬事实（不要重测，不要推翻）

| 事实 | 数字 |
|---|---|
| 原始 Factory 孔 | **盲孔**、径向 **505.9–507.0 µm**、孔口 **45°×1 mm 倒角**、孔底 **z=0** |
| 冻结 PPO 在原始孔 | **10/10 成功**（max depth 24.92 mm，lateral 0.247 mm，mean reward 383.09） |
| 同一 PPO 在 Stage0 L700 | **0/3**（0.033–0.463 mm）→ **L700 间隙 700 µm 更大却更差 ⇒ 间隙不是主因** |
| **π0.5（A1）在原始孔** | **0/3**：lateral 0.4866 mm、tilt 0.314°、峰值 9.33 N **卡在孔口** |
| 诊断控制器（Oracle）在 L700 | lateral 压到 **0.018 mm**、tilt 0.131°，**仍 0.485 mm 硬停** |
| 有效自由度 | **4**（环境每步把 roll→π、pitch→0，dim 3/4 无权限） |
| 倾角判据 | `25·tanθ`，θ=2.026° → **884 µm = 间隙的 15.5×** |
| π0.5 输入 | 单帧 2 相机（224 上 **966 µm/px**）、30 维**仅当前** proprio、**0 个接触通道**、**无内部记忆**、1 步动作历史 |
| 57 µm 间隙的视觉可分辨性 | **0.059 像素** |
| R2 OOD 根因 | `dact`（协议特征），49/113 行；**不是** `nrows`/`penetr`（实测 0 行） |
| 协议对齐效果 | range-OOD **55.75% → 0%**、间隙 MAE **93.8 → 37.2 µm**、Stage0 val 51.23→51.74（不动） |
| 109.79 N 峰值力 | **真实孔外接触**（首触 lateral 18.15 mm），不是传感器 bug |
| `depth > 25 mm` | **不能判插入**（163 个这样的步里横向最小 49.3 mm） |

**已否决的假设**（别再走）：孔被 PhysX 填死（落球测试全穿）、夹爪撞块（最近 link 在孔口上方 104 mm）、臂有噪声（settle 后静止精度 0.000 µm）、1 mm 倒角能救（20/70/700 µm 全卡）、"间隙太小"（见上）。

## 4. 必须修的两个测量 bug（否则数据不可比）

1. `measure()` **不得把 fingertip 当 peg tip**（旧口径 depth 起点错 −44 mm）
2. **不得传 `check_rot=True`**（额外 yaw<0 会把官方 success 翻 false）

## 5. 正在跑的两条工作流（新对话先查它们是否已有回执/产物）

| 工作流 | 内容 | 产物位置 |
|---|---|---|
| Stage 1 | A1 在原始 Factory 上 **20 Episode** 基线 + 修 bug + **G11 逐维残差影响矩阵** + Shadow 记录 | `results/M4_1/a1_baseline/`、`docs/M4.1_STAGE1_A1_BASELINE.md` |
| Stage 2 | **只改摩擦**的 Factory 派生环境 + 摩擦双验证 + **G12 物理可分 vs Belief 可辨识** + G13 环境划分 | `results/M4_1/factory_variants/`、`docs/M4.1_STAGE2_FACTORY_VARIANTS.md` |

## 6. 门禁与放行规则

- **G11**：若 dim 3/4 影响恒为 0 → **不得声称 B/C 能修倾角**；零影响维必须屏蔽
- **G12**：只有"适配后能在**独立验证环境**辨识摩擦"成立，**C 组才允许进正式评估**；否则 **C 组 BLOCKED**，**禁止把 `contact_level` 当摩擦估计**
- **G13**：环境身份 = `(原始资产 SHA, friction, 序号)`；同摩擦不同 Episode **不算不同环境**；统计必须**双轨**（Episode 级 + 环境级配对）
- 预算固定：A1 标准 **20** + A/B/C 各 **20** = **80 Episode**；B/C 各**一次**训练预算；Belief **最多一次**修复

## 7. 论文/报告的写法（用户已认可的方向）

**不要**把三个发现并列（视觉分辨率 / 协议特征 / 执行器权限），那样"不好写"。
用**一个主张 + 三层上界 + 两个收束实验**：

- 主张：自适应精密装配需要的物理信息，在这套系统里被**三个通道各自截断**
- 三层上界：视觉 **966 µm/px**（0.059 px）｜策略 **0 接触通道/无记忆**｜执行器 **4 DOF**（`25·tanθ=884 µm=15.5×`）
- 收束一（修复）：协议对齐 **55.75%→0%**、MAE **93.8→37.2 µm**
- 收束二（反事实）：原始孔 **10/10** vs L700 **0/3**，且 700 > 507 µm ⇒ 排除间隙
- 备选短篇：只讲"资产替换 + 几何口径导致仿真回归"（数据全齐，可最快交）

## 8. 用户当前意图

**在这个实验上花的时间已偏多，想尽快拿出一个"还看得过去"的结果。**
⇒ 优先：① 用现有数据先出 figure/table；② 若要求成功率非零，最快路径是**改执行器/几何**（放开 roll/pitch，或换短鼻/大倒角 peg 使 `25·tanθ < clearance`），成本 1–2 轮。

## 9. 禁止事项（任何时候）

改 A1 checkpoint / π0.5 Player / 推理主体 / 解码 / EMA / reward / 官方 success 判据 / 原始 Factory 几何；用 Stage 0 v1 通孔资产；用测试环境真值或未来观测；挑种子；删失败 Episode；把 Oracle 当 Belief、把 PPO 成功当 π0.5 成功、把接口 PASS 当物理 PASS、把 `depth>25 mm` 当插入；无限调参。
