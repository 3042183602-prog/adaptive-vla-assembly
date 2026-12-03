# PI05-ZERITH-ADAPT-0 报告：π0.5 与 ZERITH-H1-PRO 数据的适配

工作目录（服务器）：`~/experiments/pi05_zerith_adapter`
本地副本：`/srv/drone/Desktop/零次方/adaptive_vla_assembly/experiments/pi05_zerith_adapter/`
上一阶段：PI0.5-BOOTSTRAP，commit `4c5c59f`（官方 `pi05_droid` 权重已加载、GPU 推理 PASS）

> **结论：数据接口 PASS，正式训练 BLOCKED（磁盘）。**
> 3 集真实 ZERITH 数据已转成 LeRobot 并通过 **19/19** 项校验，官方 DataLoader 能产出 batch
> （state `[32,32]`、images `[32,224,224,3]`、actions `[32,15,32]`），官方 π0.5 在**真实 ZERITH 观测**上
> 完成推理并输出 `(15, 6)`、无 NaN/Inf。全部 120 集的转换被磁盘卡住：本阶段结束时根分区只剩
> **764 MB**，而 3 集就已占 81 MB（全量约 3.2 GB）。
> 本阶段**没有**启动训练、**没有**执行任何模型输出动作、**没有**修改任何既有资产。

---

## 1. 数据可追溯性（不依赖报告，重新核实）

| 项 | 报告里的数字 | **本次从文件重新核实** | 一致 |
|---|---|---|---|
| 正式集数 | 120 | 120（`data/m3_11_0/raw/formal/ep_000..ep_119`） | ✅ |
| 成功集数 | 79 | **79** | ✅ |
| 总时间步 | 17,880 | **17,880**（120 × 149，每集都恰好 149 步） | ✅ |
| RGB-D | 两路 384×384 | cam_a / cam_b 各 149 帧 RGB + 149 帧深度，**无缺帧、无重复** | ✅ |
| 原始体量 | ≈1.7 GB | `du` 1.6 GB（`raw/formal`） | ✅ |
| 安全中止 | 0 | **0** | ✅ |
| 分块 | A/B 各 60 集 | A 60（40 成功）、B 60（39 成功）；重叠 0 | ✅ |

按倾角带的成功率（实测，展示难度梯度真实存在）：带 0–1 为 10/10、带 8 为 2/10、带 10–11 各 2/10。

溯源：每集 `meta.json` 记录了 `seed`、`band`、`tilt_requested/measured_deg`、`offset_mm_requested`、
`perturbation`（含 tilt_axis）、`block`、`policy_ckpt`（`.../Factory.pth`）、`policy_cfg`、相机内外参、
`depth_encoding`、`privileged_used_as_input: false`。转换脚本为每集记录了 `arrays.npz` 与首帧 JPEG 的
SHA-256（`datasets/zerith/m3_11_0_peg_in_hole_smoke_source_index.json`）。

**M3.12.2 的主动探测数据未参与本次任何一步**（它只用于 M3.12.2 自己的频率分析，目录独立）。

---

## 2. Task 1：完整数据契约（每一条都有实测依据）

### 2.1 本体状态：30-D，逐维已解释

| 维 | 名称 | 单位 | 坐标系 | 实测证据（不是"按维度猜"） |
|---|---|---|---|---|
| 0–6 | `joint_pos` | rad | Franka 7 关节（IsaacLab URDF 序） | 源码 `raw.joint_pos[0,:7]` |
| 7–13 | `joint_vel` | rad/s | 同上 | 源码 `raw.joint_vel[0,:7]` |
| 14–17 | `fingertip_quat` | xyzw 四元数 | 世界系 | **所有集最大 \|‖q‖−1\| = 1.3e-7** → 确实是四元数 |
| 18–20 | `ee_linvel` | m/s | 世界系 | 与特权末端位置的**有限差分**相关：中位 **0.952**（最小 0.594） |
| 21–23 | `ee_angvel` | rad/s | 世界系 | 源码 |
| 24–29 | `prev_actions` | EMA 动作单位 | 上一步实际施加的动作 | **proprio[24:30] 与 action_ema 同索引逐位相等（误差 0.0）**，滞后 1 的假设误差 0.395 → 不是猜的 |

- **归一化方式**：数据里存的是**原始物理量**，未归一化。归一化统计量由官方 `RunningStats`（mean/std/q01/q99）从**训练集**计算，写进 `assets/pi05_zerith/zerith_m3_11_0/norm_stats.json`。
- **是否含 privileged 信息**：**不含**。30-D 只由关节状态、FK、以及已施加动作构成；孔位姿/倾角/偏移/扰动/结果标签都在 `arrays.npz:privileged`(24-D) 与 `meta.json` 里，**从不进入模型输入**。

### 2.2 动作：6-D，语义与单位全部确认

```
action[t] = 世界系 位置/姿态目标增量，作用于指尖中点
           位置 0.02 m / 单位，姿态 0.097 rad / 单位
           环境每控制步做一次 EMA(α=0.2)，然后把总和夹到 [-1,1]
```

| 维 | 名称 | 尺度 | 是否生效 | 实测饱和（\|a\|>0.99 的步比例） |
|---|---|---|---|---|
| 0 | pos_x | 0.02 m/单位 | ✅ | 20.4% |
| 1 | pos_y | 0.02 m/单位 | ✅（但长期贴边） | **83.0%** |
| 2 | pos_z | 0.02 m/单位 | ✅（但长期贴边） | **96.9%** |
| 3 | rot_roll | 0.097 rad/单位 | ❌ **环境每步把 roll 覆写为 π** | 10.7% |
| 4 | rot_pitch | 0.097 rad/单位 | ❌ **环境每步把 pitch 覆写为 0** | 14.8% |
| 5 | rot_yaw | 0.097 rad/单位 | ✅ 唯一生效的转动通道 | 32.1% |

- **不是力**，也不是关节目标，也不是 DROID 的 8-D 关节速度+夹爪。**没有夹爪动作**（夹爪由环境固定在闭合位）。
- **失效维 3、4 照原样保留**：丢掉会改变动作布局，而且预测出的动作必须能原封不动回放到控制接口。
- **控制频率 15 Hz**（`step_dt = 0.0666667`，全部 120 集一致），物理 120 Hz、decimation 8。

**两个必须说清的实测事实**：

1. **时间对应关系（通过实验确定，不是假设）**：
   `action_ema[t] = 0.2·action_policy[t−1] + 0.8·action_ema[t−1]` 的残差 **7.2e-8**；而"同索引"版本残差 0.400。
   因此采集器记录的是**步首**的 EMA 状态，第 t 步**真正施加**给环境的是 `action_ema[t+1]`。
2. **动作→运动的实测增益**：自由空间（前 8 步）拟合 `Δ指尖 = k·a`，得 k = **1.39 / 3.18 / 2.15 mm/单位**（z 轴相关 0.94），比名义 20 mm/单位小 **6–14 倍**；全部步上更小（0.14/0.02/0.24 mm）。这不是数据错误：目标是**每物理步重算**的位置增量，实际运动受任务空间阻抗（kp=100 N/m）与接触限制，Peg 坐实后几乎不动。**契约只认名义 0.02 m / 0.097 rad，实现增益是环境属性，不是动作定义的一部分。**

**与 M3.12.1 的 action 语义审计是否同一套接口**：是。M3.12.1/M3.12.2 的审计与本次都读同一份 IsaacLab 源码
（`factory_env.py::_apply_action`、`CtrlCfg`、`rl_games.py:303`），且本次用 M3.11.0 的实际数据独立验证了
EMA 递推（α=0.2）与 prev_actions 对齐，两者一致。

### 2.3 视觉：两路都是外部相机

| 相机 | 视角 | 分辨率 | 深度 | 有效率 | 用途 |
|---|---|---|---|---|---|
| cam_a | 外部，方位角 **−55°**，仰角 35°，半径 0.26 m | 384×384×3 | 384×384，uint16 png ×10000/m | 94.0% | 模型 `base_0_rgb` |
| cam_b | 外部，方位角 **+55°** | 384×384×3 | 同上 | 96.8% | 模型 `left_wrist_0_rgb`**（槽位复用，不是腕部相机）** |

**标定证据**：对每台相机、多集反投影深度图并做平面拟合 → 法向 = (0,0,1)（偏差 <2e-4），残差 sd
**0.021–0.097 mm**，平面高度 −1.43 mm。说明存下来的内外参就是录制时用的那套。
**同步证据**：采集循环里图像、本体、策略动作都在同一次迭代、`env.step` 之前读取，所以偏移按构造为 0；
实测 Peg 底面投影深度误差**中位 5.5–10.4 mm**（≈几个控制步的位移量级），与"同一步"一致。指尖中点在夹爪
内部、被遮挡（实测 ~23 mm 偏差），所以不能用它做同步探针——这一点也写进了报告，而不是拿它当证据。

**深度数据未删除、未进数据集**：第一阶段只用 RGB，原始深度原样保留在源目录（`camera_mapping.json` 记录
编码与统计）。两路图像**可以**对应到 OpenPI 的两个输入槽，但**语义上都是外部视角**：把 cam_b 放进
`left_wrist_0_rgb` 是槽位复用（槽位是学习到的位置角色，不是硬件声明）。也支持 `camera_slots=("cam_a", None)`
只用单视角，并把腕部槽 mask 掉。

---

## 3. Task 2：π0.5 输入输出适配器（`configs/pi05_zerith.py`）

**不修改官方 OpenPI 源码**：只新增一个模块，全部机制都从官方导入。

```
RepackTransform            数据集键 -> 观测键
ZerithInputs               (新增) 观测 -> 模型 observation（含三图像槽与 mask）
ZerithOutputs              (新增) 模型输出 -> actions[..., :6]（ZERITH 原始 6 维）
ModelTransformFactory      官方：InjectDefaultPrompt / ResizeImages(224,224) /
                                 TokenizePrompt(discrete_state_input=True) / PadStatesAndActions(32)
Normalize / Unnormalize    官方，使用 quantile（pi05 固有）
DataConfigFactory.create_base_config  官方
```

| 要求 | 实现与验证 |
|---|---|
| 两路视觉正确映射 | cam_a→`base_0_rgb`、cam_b→`left_wrist_0_rgb`、`right_wrist_0_rgb` 补零且 mask=False（与 DROID 处理缺失右腕相机的方式相同）。实测 mask = `{base: True, left: True, right: False}` |
| 30-D proprio 字段明确 | `observation.state` 原样 30 维，逐维含义见 `feature_contract.json`；数据集里的 state 与源 `arrays.npz:proprio` **逐位相等**（误差 0.0） |
| 动作按真实物理语义保存 | `action` = `action_policy`（专家策略输出，未过 EMA），与源逐位相等；与 `action_ema` 最大差 1.0，验证了没存错 |
| 支持 action chunk | 官方加载路径用 `delta_timestamps` 生成 `(15, 6)` 块，末帧 `action_is_pad` 标记 14 个填充位（实测） |
| 训练与推理使用完全相同的变换 | 同一个 `TrainConfig` 对象同时喂 DataLoader 与 `create_trained_policy`；图像不在转换时缩放，统一由官方 `ResizeImages(224,224)` 在加载时处理 |
| 归一化统计只由训练数据计算 | 官方 `RunningStats`，只吃 `splits.json` 里 `train` 的集（本次 3 集全在 train，447 帧）；脚本在发现任何非训练集时会打印告警 |
| 输出可恢复成 ZERITH 原始单位 | `ZerithOutputs` 截到前 6 维，不做任何反缩放；`Unnormalize` 用我们自己的 q01/q99 回到动作单位 |
| 模型内部 padding 不得误读为自由度 | 6 维动作与 30 维状态由官方 `PadStatesAndActions` 零填充到 32；实测填充位**全为 0**，且只在模型内部存在 |

**一个容易漏的点**：官方 loader 在 `prompt_from_task=True` 时才把 LeRobot 的 `task_index` 变成 `prompt`。
适配器把这一项打开，否则 repack 读不到 prompt。这也是为什么"训练和推理用同一套变换"必须靠**同一个 config**，
而不是两处各写一遍。

---

## 4. Task 3：数据集划分（`results/splits.json`）

| 划分 | 集数 | 说明 |
|---|---|---|
| train | **32** | block A 的成功集 |
| val | **8** | block A 的成功集，按倾角带交错抽取（覆盖带 0/1/2/3/5/6/7/9） |
| test（held-out） | **39** | **block B 的全部成功集**（独立种子块，真正的跨块留出） |
| 排除 | **41** | 失败集：保留在清单里、不删除、**不混入第一轮正向示范** |

- 单元是**集**，帧不会跨划分：重叠检查 `train∩val = train∩test = val∩test = 0`。
- 不泄漏：`privileged`(24-D)、`tilt/offset/perturbation/seed`、`success` 都只在 `splits.json`/清单里，**从不是模型输入**。
- 失败集保留的价值：可用于后续的失败分析/负样本，但第一轮 BC 不使用。

**说明**：本次只转换了 3 集（`ep_000, ep_016, ep_020`，均属 train，覆盖倾角带 0 / 4 / 8），因此冒烟测试的
数据集不覆盖 val/test；全量转换的划分已经写好，等磁盘允许即可执行。

---

## 5. Task 4：3 集 LeRobot 冒烟测试（19/19 通过）

转换结果：**3 集 / 447 帧 / 81 MB**（`use_videos=False`，图像字节存在 parquet 内），
`datasets/zerith/m3_11_0_peg_in_hole_smoke`，随附 `_source_index.json` 记录每集来源与 SHA-256。

`scripts/validate_dataset.py` 的逐项结果：

| 检查 | 结果 |
|---|---|
| 数据集可打开（官方 metadata/dataset API） | ✅ fps=15, episodes=3, frames=447, features 齐全 |
| 帧数与源一致 | ✅ 447 = 447 |
| state / action 维度 | ✅ 30 / 6 |
| 图像尺寸与类型 | ✅ (3,384,384) float32（LeRobot 通道优先约定） |
| **图像与源 JPEG 逐像素一致** | ✅ max abs diff **0.0** |
| state 与源 proprio 一致 | ✅ 0.0 |
| action 与源 action_policy 一致 | ✅ 0.0（与 action_ema 差 1.0 → 确认存的是专家动作） |
| episode 边界 | ✅ 长度 [149,149,149]，`episode_index`/`frame_index` 正确 |
| prompt | ✅ "insert the peg into the hole"（唯一 task） |
| action chunk | ✅ (15,6)，末帧 14 个 pad、首帧 0 个 pad |
| 官方变换链形状 | ✅ state (32,)、actions (15,32)、三图像 (224,224,3)、mask 正确 |
| padding 为官方且为零 | ✅ 32 维中后 2 位全 0 |
| **官方 DataLoader 出 batch** | ✅ obs.state `[32,32]`、images `{base,left,right}` `[32,224,224,3]`、actions `[32,15,32]` |
| **真实 ZERITH 数据 → 官方 π0.5 推理** | ✅ 输出 **(15,6)**，无 NaN/Inf，范围 [−0.939, +0.304] |
| 第二次推理（已编译） | ✅ 0.053 s |

推理用的是 `pi05_droid` 权重装进 **ZERITH 配置**（同架构，见第 6 节）+ **ZERITH 自己的归一化统计**，
输入是真实的 cam_a/cam_b/30-D state/prompt。加载 4.78 s，首次推理 7.98 s（含编译）。

**这一步只验证接口**：没有把动作发给任何机器人，也没有对动作质量做任何评价（权重来自 DROID，与 ZERITH 语义不同）。

---

## 6. Task 5：预训练权重选择审计

### 6.1 架构是否一致：**是，且可证明**

下载两个候选的 `params/_METADATA` 与 `params/_sharding`（21 KB + 11 KB，不下整份权重）：

| 文件 | pi05_base | pi05_droid | 结论 |
|---|---|---|---|
| `params/_METADATA` | `250d0ad0…` | `250d0ad0…` | **逐字节相同** → 参数名/形状/dtype 完全一致 |
| `params/_sharding` | `38efd4f2…` | `38efd4f2…` | **逐字节相同** → 分片布局一致 |
| `params/_CHECKPOINT_METADATA` | 时间戳 2025-07-13 | 时间戳 2025-06-27 | 只有时间戳不同 |

→ **两者架构完全相同**，权重可以互相加载（已在第 5 节实测：pi05_droid 权重直接装进 ZERITH 配置跑通）；
总大小 11.59 vs 11.58 GB 的差异只是元数据与分片打包。**action head 的形状也相同**，没有"初始化差异"，
只有**数值**差异。

### 6.2 归一化统计的差异：**不可复用，必须自己算**

| 项 | pi05_base | pi05_droid | ZERITH（本次） |
|---|---|---|---|
| state 维数 | 8（DROID 资产） | 8 | **30** |
| action 维数 | 8 | 8 | **6** |
| droid 资产 sha256 | `508e75bb…` | `403b3a22…` | — |
| 随包提供的资产 | arx / arx_mobile / droid / fibocom_mobile / franka / trossen / trossen_mobile / ur5e / ur5e_dual（9 个机器人的 stats） | 仅 droid | 只有我们自己的 |

**结论**：即使同为 DROID，base 与 droid 两个 checkpoint 里的 droid stats 都不是同一份（sha256 不同）；
而 ZERITH 的 state/action 维度、单位、语义都不同，**必须用 ZERITH 训练集重算**（已完成，见第 3 节）。

### 6.3 首选初始化方案

**首选：`pi05_base`。依据**
1. 官方对"新机器人"的指引是 base + 微调；它随包提供 **9 个不同机器人**的 norm stats，说明其动作头面向多具身、不偏向某一台机器人的动作约定。
2. ZERITH 的动作是**世界系目标增量、无夹爪**；DROID 是**关节速度 + 夹爪**。droid 的动作头已经被专门化到后者的约定上，base 没有。
3. base 不含 DROID 的场地/相机/物体先验偏置，迁移到 peg-in-hole 更干净。

**现状：磁盘不允许下载第二份完整权重。** 本阶段结束时根分区只剩 **764 MB**，`pi05_base` 需要 **11.59 GB**。

**过渡方案（仅用于把训练管线跑通，不用于科学结论）：`pi05_droid`。**
它已在磁盘上并通过 MD5 校验；因为参数树逐字节相同，加载进 ZERITH 配置零改动（第 5 节已实测）；
其自带的 DROID stats 被我们显式忽略（`create_trained_policy(..., norm_stats=<ZERITH stats>)`）。

**结论一句话**：**架构上两者等价，科学上选 `pi05_base`，工程上先用 `pi05_droid` 打通；真正开训前必须先解决磁盘。**

---

## 7. 问题、偏离与限制

| # | 问题 | 处理 |
|---|---|---|
| 1 | **磁盘几乎被写满**：本阶段开始时剩 7.7 GB，结束时剩 **764 MB**。我自己的增量只有 81 MB（数据集）+ 少量 JSON，其余不是本任务产生的（我无法在不越权的情况下查清是哪个进程/用户） | 只转换 3 集；不做全量（120 集约 **3.2 GB**）；所有大文件写在独立工作目录，未动任何既有资产；**全量转换与正式训练在本任务内 BLOCKED**，需先清理磁盘 |
| 2 | HuggingFace 不可达 | 官方 loader 通过 `$HF_LEROBOT_HOME` 解析 repo_id，因此在那里放了一个**指向本地数据集目录的软链接**（0 字节），并设 `HF_HUB_OFFLINE=1`；**没有修改 OpenPI** |
| 3 | 官方 `compute_norm_stats.py` 需要把配置注册进 openpi（等于改官方源码） | 改用官方 `RunningStats` + `normalize.save` 自己算，格式完全一致，且强制只吃训练集 |
| 4 | 我最初把 action 的对齐假设写错（同索引 EMA 递推） | 用实测否定（残差 0.400 vs 7.2e-8），改为经过验证的 `action_ema[t]=0.2a[t−1]+0.8a_ema[t−1]` 与 `prev_actions` 同索引；这一点直接决定了数据集里存哪一个动作 |
| 5 | 用指尖中点做相机同步探针失败（~23 mm 偏差） | 查明原因是指尖中点在夹爪内部被遮挡，改用**Peg 底面投影**与**桌面平面拟合**；结论写进 `camera_mapping.json`，没有把失败的探针当成证据 |
| 6 | cam_b 不是腕部相机 | 明确记录为"外部视角占用腕部槽位"，并提供单视角配置 |
| 7 | 专家动作大量饱和（pos_y 83%、pos_z 96.9%） | 如实记录；这会让 quantile 归一化退化成 [-1,1] 的近似恒等映射（q01/q99 见 `norm_stats_report.json`），是数据属性不是错误 |

**不能声称**：不能说 DROID 的动作语义与 ZERITH 相同；不能说冒烟测试的推理结果有任务意义；不能说 3 集数据可以
训练；不能说 cam_b 是腕部相机；不能把 32 维模型动作空间当成 32 个机器人自由度；没用真机、没执行动作、没开始训练。

---

## 8. 验收对照

| # | 条件 | 结果 |
|---|---|---|
| 1 | M3.11.0 原始数据可追溯 | ✅ 120 集/79 成功/17,880 步逐一核实；每集 meta 含 seed/band/扰动/相机；转换记录 SHA-256 |
| 2 | 视觉输入映射有明确依据 | ✅ 内外参来自 meta，标定残差 0.02–0.10 mm；槽位映射与 mask 实测；cam_b 语义如实标注 |
| 3 | 30-D proprio 字段全部解释 | ✅ 逐维名称/单位/坐标系，四项独立实测校验（四元数范数、速度-差分相关、prev_actions 同索引、EMA 递推） |
| 4 | 动作语义与单位全部确认 | ✅ 6 维逐维含义、0.02 m / 0.097 rad、15 Hz、非力、无夹爪、维 3/4 失效、EMA 对齐由实验确定 |
| 5 | 三集成功转换 | ✅ 447 帧，图像逐像素一致、state/action 逐位一致 |
| 6 | 官方 DataLoader 成功读取 | ✅ batch state `[32,32]` / images `[32,224,224,3]` / actions `[32,15,32]` |
| 7 | 模型读取真实 ZERITH 数据并完成推理 | ✅ `(15,6)`，第二次 0.053 s |
| 8 | 输出无 NaN/Inf | ✅ 全部有限 |
| 9 | 原研究资产未被修改 | ✅ PPO checkpoint、M3.11.0 原始数据、M3.12.x 数据、Isaac Lab 环境、OpenPI 源码**均未改动**（源目录只读访问；OpenPI 目录只读取与 import） |

**综合判定：数据接口与适配 PASS；全量转换/正式训练 BLOCKED（磁盘）。**

---

## 9. 交付物

```
PI05_ZERITH_ADAPT_REPORT.md
feature_contract.json            # 30-D 逐维契约 + 实测证据 + 划分/归一化
action_contract.json             # 6-D 逐维语义、尺度、时间基准、EMA 对齐、padding 说明
camera_mapping.json              # 相机语义、内外参、槽位、标定与同步证据、深度说明
configs/pi05_zerith.py           # 适配器（ZerithInputs/ZerithOutputs/LeRobotZerithDataConfig/TrainConfig）
scripts/audit_m3_11.py           # Task 1 审计（全部数字来源）
scripts/make_splits.py           # Task 3 划分
scripts/convert_m3_11_to_lerobot.py  # Task 4 转换
scripts/compute_norm_stats.py    # 训练集归一化统计（官方 RunningStats）
scripts/validate_dataset.py      # Task 4 校验 + 官方 DataLoader + 真实推理
scripts/write_contracts.py       # 由实测 JSON 生成三份契约（防止手抄漂移）
scripts/write_sha256sums.py
results/audit_m3_11.json         # 审计原始结果
results/splits.json              # 划分与清单
results/norm_stats_report.json
results/validate_dataset.json    # 19 项校验逐条结果
results/init_audit/              # pi05_base vs pi05_droid 的参数元数据与 norm stats 对比
assets/pi05_zerith/zerith_m3_11_0/norm_stats.json
datasets/zerith/m3_11_0_peg_in_hole_smoke/          # 3 集 LeRobot 冒烟数据（81 MB）
datasets/zerith/m3_11_0_peg_in_hole_smoke_source_index.json
SHA256SUMS.txt                   # 52 个文件的哈希
```

复现顺序：

```bash
cd ~/experiments/pi05_zerith_adapter
~/IsaacLab/env_isaaclab/bin/python scripts/audit_m3_11.py          # 审计（只读源数据）
~/IsaacLab/env_isaaclab/bin/python scripts/make_splits.py          # 划分
CUDA_VISIBLE_DEVICES=0 /dev/shm/pi05_venv/bin/python scripts/convert_m3_11_to_lerobot.py --n 3 --overwrite
CUDA_VISIBLE_DEVICES=0 /dev/shm/pi05_venv/bin/python scripts/compute_norm_stats.py
CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 /dev/shm/pi05_venv/bin/python scripts/validate_dataset.py
~/IsaacLab/env_isaaclab/bin/python scripts/write_contracts.py && ~/IsaacLab/env_isaaclab/bin/python scripts/write_sha256sums.py
```

## 10. 下一步（等待指令，不自行开始）

1. **先解决磁盘**（需要 ≥ 4 GB 用于全量 120 集转换；若要 `pi05_base` 初始化则需 ≥ 12 GB 额外空间）。
2. 全量转换 79 个成功集（train 32 / val 8 / test 39），用训练集重算 norm stats。
3. 用 `pi05_base`（首选）或 `pi05_droid`（过渡）做 LoRA 微调，只在 val 上选模型，test 块只看一次。
4. 训练开始前再确认：不执行动作、不上真机、不改控制接口。

---

## 11. 交付后校验（`sha256sum` / mtime 实测）

| 校验 | 结果 |
|---|---|
| `data/m3_11_0` 下今天被修改的文件数 | **0**（最新 mtime 仍是 2026-12-01，即本次任务之前） |
| `data/m3_12_0 / 12_1 / 12_2` 下今天被修改的文件数 | **0** |
| PPO 专家 checkpoint `Factory.pth` | `6c0a36020f2fd553…`（与本项目历次记录一致，未变） |
| 官方 OpenPI 源码 | `src/` `scripts/` `packages/` `pyproject.toml` 改动数 **0** |
| 官方 OpenPI 工作副本中唯一变化的文件 | **`uv.lock`**：因为安装时把索引指向了清华镜像，uv 重写了 lock 里的 registry URL 与 revision 头（2627 行对称替换，包版本不变）。这是**安装副产物，不是源码改动**，如实记录 |
| GPU 1（他人占用） | 全程 78809 MiB，未被使用 |
| 我的进程 | 结束时无残留渲染/推理进程（GPU 0 回到 652 MiB） |
