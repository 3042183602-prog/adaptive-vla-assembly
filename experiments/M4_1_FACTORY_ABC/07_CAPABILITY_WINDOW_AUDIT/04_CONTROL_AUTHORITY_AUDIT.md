# M4.1-07 / 04 — 控制权限与柔顺性审计

- 对象：**当前 m4.1 分支实际运行的 env 源码**（不是记忆、不是旧分支）。
- 源码快照：`results/M4_1/capability_window/source_snapshot/`（`factory_env.py` SHA256
  `481ec94629adb95afc7db541f306a5f805960ca623412ef150571eccd42f9c77`、`factory_control.py`、
  `factory_env_cfg.py`、`factory_tasks_cfg.py`、`factory_utils.py`），来自
  `/home/student4/IsaacLab/source/isaaclab_tasks/isaaclab_tasks/contrib/factory/`。
- 数据：`results/M4_1/capability_window/control/control_authority.json`（A 源码证据 / B 指令通道 6×6 / C 运行时链路 / D 静态权限）
  + `results/M4_1/capability_window/stage1/*.jsonl`（20 集真实 env.step 逐步记录）。
- 代码：`experiments/M4_1_FACTORY_ABC/07_CAPABILITY_WINDOW_AUDIT/control_authority.py`。

## 0. 结论摘要

| 门 | 内容 | 状态 | 依据 |
|---|---|---|---|
| C1 | roll/pitch 在当前分支是否仍被每步覆盖 | **PASS（仍被覆盖）** | §1 |
| C2 | 6×6 指令通道影响矩阵 | **PASS** | §2 |
| C3 | 运行时 raw → EMA → target → 实际 TCP 链路 | **PASS** | §3 |
| C4 | 接触后横向纠偏能力（能否压回孔心） | **FAIL（权限=~2 N/轴，无位置刚度）** | §4 |
| C5 | 控制器柔顺性（Cartesian impedance 增益） | **PASS（已量化）** | §4 |
| C6 | 接触时关节是否被锁 | **PASS（未锁，力矩控制）** | §6 |
| C7 | 是否允许 peg 在倒角作用下自定心 | **PASS（物理上允许，工程上被策略压过）** | §5 |
| C8 | EMA 是否使纠偏过慢 | **PASS（不是瓶颈：τ=0.30 s）** | §7 |
| C9 | 逐维残差 ±δ 注入实验（1 Episode） | **NOT RUN**（见 §8：GPU 与 Stage 2 串行） | §8 |

**一句话**：roll/pitch 的指令权限**仍然是零**；横向纠偏权限只有 **约 2 N/轴**且**没有位置刚度**（推得动、也顶不回去）；
倒角自定心的向内分量在 10 N 法向下只有 **1.77 N**，**小于策略典型动作产生的 2.90 N 侧推** →
**即使几何上允许自定心，控制器也会把它压掉**。

## 1. roll/pitch 仍然被每步覆盖（源码级证据）

`factory_env.py` 中**两处**完全相同：

| 行号 | 代码 |
|---:|---|
| 245 / 246 | `target_euler_xyz[:, 0] = 3.14159` / `target_euler_xyz[:, 1] = 0.0`（`close_gripper_in_place`，仅 reset 内用） |
| **296 / 297** | `target_euler_xyz[:, 0] = 3.14159  # Restrict actions to be upright.` / `target_euler_xyz[:, 1] = 0.0`（**`_apply_action`，每个物理步**） |

上下文（`_apply_action`，行 258–307，逐字）：

```
pos_actions = self.actions[:, 0:3] * self.pos_threshold          # 0.02 m/单位
rot_actions = self.actions[:, 3:6]
if self.cfg_task.unidirectional_rot: ...                          # peg_insert 为 False，不触发
rot_actions = rot_actions * self.rot_threshold                     # 0.097 rad/单位
ctrl_target_fingertip_midpoint_pos = self.fingertip_midpoint_pos + pos_actions
delta_pos = ctrl_target_fingertip_midpoint_pos - fixed_pos_action_frame
pos_error_clipped = clip(delta_pos, -0.05, +0.05)                  # 相对 fixed_pos_obs_frame ±5 cm
...
ctrl_target_fingertip_midpoint_quat = rot_actions_quat * fingertip_midpoint_quat
target_euler_xyz = euler_xyz_from_quat(ctrl_target_fingertip_midpoint_quat)
target_euler_xyz[:, 0] = 3.14159                                   # <<< roll 覆盖
target_euler_xyz[:, 1] = 0.0                                       # <<< pitch 覆盖
ctrl_target_fingertip_midpoint_quat = quat_from_euler_xyz(roll, pitch, yaw)
```

另：`factory_env.py:218` `self.actions = self.ema_factor * action + (1-ema_factor) * self.actions`（α = 0.2，**每控制步一次**）。

**因此 peg_insert 的有效动作自由度是 4（x, y, z, yaw）。** 这一条与本轮 Stage-1 的实测一致（§3：实际 TCP 的
roll = −179.78° ± 0.22°、pitch = −0.21° … +0.21°，全部落在目标 180°/0° 的 0.3° 以内）。

## 2. 指令通道影响矩阵（精确复刻 env 数学，float64）

把 6 维残差逐维、逐幅度（±0.05 / ±0.2 / ±0.5）× 5 个 yaw（0/30/90/180/−45°）推过
`quat_from_angle_axis → quat_mul → euler_xyz_from_quat → (roll:=π, pitch:=0) → quat_from_euler_xyz`，
**看被执行的目标四元数到底变成什么**（这是 env 的性质，与动力学无关）：

| 残差维 | 平移增益 (m / action unit) | 姿态增益 (deg / action unit) | |Δtarget quat| 最大 (deg) | 有效？ |
|---|---|---:|---:|---:|---|
| 0 (x) | **[0.020, 0, 0]** | [0, 0, 0] | 0.0000 | **是** |
| 1 (y) | **[0, 0.020, 0]** | [0, 0, 0] | 0.0000 | **是** |
| 2 (z) | **[0, 0, 0.020]** | [0, 0, 0] | 0.0000 | **是** |
| **3 (roll)** | [0, 0, 0] | **[0, 0, +0.000904]** | **0.0337** | **否（roll/pitch 恒为 0）** |
| **4 (pitch)** | [0, 0, 0] | **[0, 0, −0.000902]** | **0.0337** | **否（roll/pitch 恒为 0）** |
| 5 (yaw) | [0, 0, 0] | [0, 0, **+5.5577**] | 2.7788 | 是 |

- dim 3/4 的"姿态增益"里那 0.0009 deg/unit 是**二阶泄漏到 yaw** 的部分（|Δquat| ≤ 0.034° @ |a|=0.5，名义应为 2.78°，
  即 **1.2%**），roll/pitch 分量**严格为 0**。在 yaw=0 的采样下三个欧拉分量全部精确为 0（残差 8e−6 deg 为数值噪声）。
- **结论（对应 G11 判据）**：dim 3/4 在 Adapter 设计里必须**显式置零**；否则会出现"看起来改了动作、实际没生效"。
  同时**不得声称 B/C 能用残差修倾角**。当前动作权限下**不可修复的失败模式**首先就是倾角（见 §5.3）。

## 3. 运行时链路（20 集真实 env.step，节选 ep000 的 149 步）

逐层记录（每步）：`action.applied / ema_action` → `target.ctrl_target_pos / ctrl_target_quat` →
`tracking.e_x_mm / e_R_deg / roll_after_deg / pitch_after_deg / tracking_ratio` → `state_after.fingertip_* / joint_pos_7`。

| 量 | 中位 | p90 | min | max |
|---|---:|---:|---:|---:|
| 指令位置增量 `applied_target_delta_mm`（每控制步） | **28.92 mm** | 29.19 | 6.07 | 29.36 |
| 实际 TCP 位移（每控制步） | **0.032 mm** | 0.817 | 0.0003 | 4.87 |
| **tracking_ratio**（实际/指令的投影比） | **0.00015** | 0.024 | −0.005 | 0.228 |
| e_x = |target − actual| | **28.93 mm** | 29.18 | 6.09 | 29.37 |
| e_R（含 yaw 误差） | 1.41° | 4.03 | 0.26 | 4.39 |
| 实际 TCP roll | −179.78° | −179.71 | −179.999 | +179.999 |
| 实际 TCP pitch | −0.21° | 0.12 | −0.27 | +0.21 |

**这条链路说明三件事**：

1. 指令进去了（EMA 合约 20 集 `ema_contract_max_abs = 0.0`），但**实际几乎不动**：指令 29 mm/步，实际 0.03 mm/步。
2. 所以 `e_x ≈ 29 mm` **不是"跟踪误差"，而是"被接触卡住的位移量"**。不能把 e_x 当成控制器精度指标。
3. **实际 TCP 姿态被 env 钉在 roll≈180°、pitch≈0**（±0.3° 内），`e_R` 的 1.4° 中位几乎全是 **yaw** 跟踪误差。

### 3.3 一个必须写下来的观测：**peg 在夹爪里会转**

`held_quat` 与 `fingertip_quat` 的轴向夹角（20 集，逐步）：

| | 值 |
|---|---|
| 单集内最大偏转 | **11.44°**（ep012）；ep003 10.69°、ep016 10.80°、ep019 10.10° |
| 20 集中位偏转（各集最大值的中位） | **≈2.4°** |
| fingertip→peg 距离范围 | **28.36 – 35.13 mm**（设计值 32.392 mm） |

即：**环境只能控制"指尖"的姿态，控制不了 peg 的姿态**。peg 仅靠两指摩擦夹持，在 10–22 N 接触载荷下
最多转 11.4°、平移 ±3 mm。这解释了为什么 Stage 1 的 `peg_tilt_deg` 中位 2.50°（最大 3.14°）而 TCP pitch 只有 0.2°。
（这**不**等于"物理上限"：冻结 PPO 在同一资产上 10/10、lateral 0.247 mm，说明只要不猛烈撞击就不会滑。
它是"策略把 peg 撞歪之后无法恢复"的证据。）

## 4. 接触后的横向纠偏能力与柔顺性（DERIVED + 实测）

### 4.1 增益（源码常量）

| 量 | 值 | 出处 |
|---|---|---|
| kp_lin / kd_lin | **100 N/m / 20 N·s/m**（临界阻尼 2√100 = 20 ✅） | `CtrlCfg.default_task_prop_gains = [100,100,100,30,30,30]` |
| kp_rot / kd_rot | **30 N·m/rad / 10.954 N·m·s/rad**（2√30 = 10.954 ✅） | 同上 + `get_deriv_gains` |
| kp_null / kd_null | 10.0 / 6.3246 | `CtrlCfg` |
| 位置动作阈值 | 0.02 m/单位 | `CtrlCfg.pos_action_threshold` |
| 姿态动作阈值 | 0.097 rad/单位 | `CtrlCfg.rot_action_threshold` |
| 位置目标裁剪 | 相对 `fixed_pos_obs_frame` ±0.05 m | `pos_action_bounds` |
| 力矩上限 | ±100 N·m（关节） | `factory_control.compute_dof_torque` |

### 4.2 **关键结构事实：参考点每个物理步都被重锚定 ⇒ 没有位置刚度**

`_apply_action` 每个物理步（120 Hz）执行 `target = 当前实测 fingertip 位姿 + 0.02·a`。
所以弹簧的伸长量**恒为 `0.02·a`**，与"已经偏离多远"无关：

| 量 | 值 | 含义 |
|---|---:|---|
| 每轴可用推力 | **kp·0.02·a = 2.0·a N**（|a|=1 → 2.0 N；A1 典型 |a|≈1.45 → **2.90 N**） | 控制器"推"的上限 |
| 指令速度 | **0.02·a/dt = 2.4·a m/s**（|a|=1） | 空载时 |
| **静态保持刚度** | **0 N/m** | 外力推得动，控制器不会回顶 |
| 含重锚定的等效阻尼 | **kd + kp·dt = 20.83 N·s/m** | 平衡式 `v = (2a − F)/20.83` |

**这条就是"基础精度不足"的机制**：横向没有任何位置伺服，只有一个"速度执行器 + 阻尼"。
- 好处：外力（含倒角法向力）**能**推动 peg → 自定心在物理上**可行**。
- 坏处：**控制器无法把 peg "压" 回孔心**；它只能"命令一个方向的速度"，而孔壁会把 peg 顶回来。
  一旦指令方向与倒角法向力的向内分量相抵，peg 就停在原地（ep15 §5 的实测就是这样）。

### 4.3 接触后是否有能力把 0.5 mm 的横向误差消掉？

- **能力存在但极窄**：0.5 mm 只需 2.1e−4 s 的满载速度（§7），时间完全够。
- **但需要"方向正确 + 不与被动力相抵"**。倒角给的内向力 = **0.177·N**；N = 10 N 时 1.77 N；
  A1 典型动作的侧推 2.90 N **更大** ⇒ **策略的侧推把自定心压掉了**。
  实测 ep15 里倒角确实把 peg 从 4.21 mm 推到 1.83 mm（说明在 |a| 小的那几步自定心有效），
  随后深度反向减少（0.234 → 0.022 mm）就是侧推重新占优的表现。

## 5. 是否允许 peg 在倒角作用下自定心？

**物理上：允许，且有实测证据。工程上：当前策略不允许。——必须明确写：单纯扩大倒角不一定解决问题。**

1. **物理允许**：§4.2 的零位置刚度 = 倒角推得动；摩擦条件 `μ = 0.75 < tan45° = 1.0`（余量 25%，03 §2）。
2. **实测证据**：ep15 的 4.21 → 1.83 mm（0.27 s 内），以及 03 的滑移模型"从 1.83 mm 可插到底"。
3. **为什么策略不允许**：§4.3 —— 侧推 2.90 N > 向内分量 1.77 N（N=10 N）；而策略**没有力/接触通道**
   （π0.5 观测 = `[fingertip_pos_rel_fixed, fingertip_quat, ee_linvel, ee_angvel]` + 两路图像），
   所以它**感知不到**自己正在把 peg 压偏，也就不会退让。
4. **所以**：**扩大倒角只能扩大"能接住"的半径（2.006 mm → 更大），不能改变"接住之后能否让进去"**。
   在自定心被侧推压掉的情况下，把倒角从 1 mm 扩到 2 mm，只会让 peg 更早接触、卡在更浅的位置，**成功率不一定上升**。
   **这一条是本审计对"情况 B"的核心否证条件。**

### 5.3 当前动作权限下不可修复的失败模式（G11 要求明确列出）

| 失败模式 | 是否可修 | 原因 |
|---|---|---|
| 倾角超界（`θ` 使自由进入半径 < 0.5 mm，03 §3.2） | **不可修** | dim 3/4 指令通道被清零（§2） |
| peg 在夹爪内转动（最大 11.4°，§3.3） | **不可修** | 不在观测里，也不在任何指令通道里 |
| 横向 > 2.006 mm（进不了倒角窗口） | 可修，但**只能靠策略自己命令** | dim 0/1 有权限；但无位置刚度，接触后无法"压"回去 |
| 横向 0.5–2.0 mm（窗口内） | 可修，前提是**退让** | 需要接触感知或力反馈，当前观测里没有 |

## 6. 接触时关节是否被锁？

**没有。** 手臂 7 关节是**力矩控制**（`set_joint_effort_target_index`），执行器 `stiffness=0, damping=0`，
只有 `effort_limit_sim = 87 N·m（joint1–4）/ 12 N·m（joint5–7）`；
夹爪两指是位置 PD（`stiffness=7500, damping=173`, `effort_limit=40 N`）。
关节限位余量：Stage-1 20 集最小 **0.838 rad**（`joint_limit_margin_rad` 的 min），**从未接近限位**。
零空间项（kp_null=10、kd_null=6.32）把人拉向默认构型，是**软**的，不锁关节。

## 7. EMA 是否使纠偏过慢？

**不是瓶颈。** α = 0.2、控制周期 1/15 s ⇒ 一阶低通时间常数

```
τ = −dt / ln(1 − α) = 0.0667 / 0.2231 = 0.2988 s       截止频率 0.533 Hz
```

- 走完 95% 需 ≈ 3τ ≈ 0.90 s；一次 episode 有 **149 步 = 9.93 s**，接触步中位 **22 步（1.47 s）**，
  ep15 有 **68 步（4.5 s）**。**时间足以**完成 2–3 次 EMA 收敛。
- 而且 EMA 只作用在**动作**上，不影响 PD 环（PD 在 120 Hz 跑）。
- 实测 `ema_contract_max_abs = 0.0`（20 集），EMA 实现无误。
- 结论：**EMA 不是纠偏慢的原因**；慢的原因是 §4.2 的"没有位置刚度 + 无接触感知"。

## 8. 逐维残差 ±δ 注入实验（1 Episode）— **NOT RUN**

- 协议允许（"可跑 1 个 Episode 的短注入实验"），G11 要求给出 6×6 **实际**影响矩阵（TCP 真实响应）。
- **本轮没有跑**，原因：Isaac/PhysX 在同一张卡上**正在被 Stage 2（`friction_probe.py`）占用**，
  硬约束要求"与它们串行、避免同时占卡"，且 Stage 1 刚刚跑完 20 集（18:15–18:48）。
  并发第三个 Isaac 进程会同时拖慢 Stage 2 并引入 GPU 争用，**不做**。
- **替代证据充分性**：dim 3/4 的零增益是**指令通道层面**的结论（§2，精确复刻 env 数学，误差 8e−6 deg），
  动力学**不可能**恢复一个目标里根本不存在的姿态自由度。因此"roll/pitch 无权限"这一条**不需要**注入实验即可判定；
  注入实验能额外给的只是 dim 0/1/2/5 的**增益数值**（已知是 0.02 m/单位与 5.5577 deg/单位）。
- 明确标注：**C9 = NOT RUN**；若后续要 G11 的完整 PASS，需要在 GPU 空出的窗口里补跑（脚本待写，1 集 ≈ 1–2 min）。
