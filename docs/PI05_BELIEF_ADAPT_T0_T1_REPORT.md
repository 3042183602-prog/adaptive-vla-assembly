# PI05-BELIEF-ADAPT-0 — T0 数据整合 + T1 π0.5 基线（A1）

**里程碑**：PI05-BELIEF-ADAPT-0（T0 + T1）
**执行日期**：2026-12-04
**代码仓库**：`adaptive_vla_assembly`，基线 commit `33268ec`（PI05-ZERITH-ADAPT-1）
**GPU**：仅 GPU 0（RTX PRO 6000 Blackwell，97 GB）；GPU 1 全程为他人占用（78,809 MiB），从未触碰
**上游**：官方 OpenPI 快照 `215abfb217dbac7d5f1273282331b9b1866c0479`，**未修改任何上游文件**
**实时产出目录**：服务器 `~/experiments/pi05_belief_adapt/`、`~/experiments/pi05_zerith_workspace/`

---

## 1. 研究目标（冻结，未改动）

**Persistent Physical Belief for Adaptive VLA**

研究问题：在外观相似、物理属性不同的装配环境中，机器人能否利用跨回合历史经验形成持续更新的物理信念，通过主动交互识别环境差异，并利用这些信念调整预训练 VLA 的动作，从而降低新环境的适应成本？

四条核心假设（H1 历史提供视觉不可见的物理信息 / H2 应保留多假设而非过早收敛 / H3 信念必须真正影响动作生成 / H4 跨回合经验应改善未知环境的适应）在本里程碑中**没有被实现，也没有被检验**。本里程碑只做两件事：

- **T0**：把已有 ZERITH 数据整合成"同时支持普通 VLA 训练、历史经验学习、后续物理信念学习"的统一数据基础；
- **T1**：让官方 π0.5 在 ZERITH Peg-in-Hole 专家数据上完成**第一次真实微调**，得到后续所有实验共用的固定基线 **A**。

History Encoder、Physical Belief Head、主动探测控制器、信念条件化策略：**本阶段不实现**。

---

## 2. 数据资产审计（T0.1，全部重新实测）

所有数字都是本次重新从原始目录读出来的，不引用旧报告。

### 2.1 原始数据完整性

| 项目 | 结果 |
|---|---|
| 原始 episode 目录 | 120（`data/m3_11_0/raw/formal/ep_000 … ep_119`） |
| 成功 / 失败 | **79 / 41**（成功率 65.8%；manifest 的 `aborts = []`，即 41 例都是跑满 149 步后的任务失败，不是中断） |
| 每集步数 | **全部 149 步**（环境 max_steps，成功无提前终止），15 Hz |
| 帧数 | 成功 11,771 / 失败 6,109 / 合计 17,880 |
| 图像完整性 | **120/120 集的 4 路图像齐全**（rgb/cam_a、rgb/cam_b 各 149 张 `.jpg`；depth/cam_a、depth/cam_b 各 149 张 `.png`） |
| 缺失帧 | 0 |
| 场景 seed | 120 个互不相同 |
| 倾角实测范围 | 0.368° – 4.744°（12 个区间，每区间宽 0.381°） |

> 注意：**失败集的图像是完整的**。我最初用 `*.png` 去数 rgb 目录得到 0，是因为 RGB 存的是 `.jpg`；改成实际后缀后 41 集的 4 路图像全部 149/149。这一条先查证再下结论，避免了"失败数据没有图像"的错误结论。

### 2.2 时间对齐（决定性重测）

| 检验项 | 实测值 |
|---|---|
| `action_ema[t]` vs `0.2·action_policy[t-1] + 0.8·action_ema[t-1]` | **7.15e-08**（数值精度级） |
| 同索引假设 `action_ema[t]` vs `0.2·action_policy[t] + 0.8·action_ema[t]` | **0.3955**（差 O(1)，被明确排除） |
| `proprio[24:30][t]` vs `action_ema[t]` | **0.0**（逐位相等） |
| `proprio[24:30][t]` vs `action_ema[t-1]` | 0.3955（排除） |
| 时间戳 | `step_dt = 0.0666667 s`（唯一值，15 Hz）；`wall_ts` 中位间隔 0.216–0.242 s（含相机读取+策略耗时），仅作来源记录，**不是控制时钟** |

**结论（测得，不是假设）**：`action_ema[t]` 是 t-1 步策略输出的 EMA 状态；第 t 步真正施加给环境、并产生 t→t+1 转移的动作是 **`action_ema[t+1]`**；行为克隆目标用 `action_policy`（EMA 滤波**没有**被烘焙进目标）。

### 2.3 划分与泄漏

| Split | Episodes | Block | 帧数 |
|---|---:|---|---:|
| train | 32 | A | 4,768 |
| val | 8 | A | 1,192 |
| test | 39 | **B（独立）** | 5,811 |
| 失败（排除） | 41 | A20 + B21 | 6,109 |

- train/val/test 两两 episode 交集 **空**；41 个失败集与任何 split 交集 **空**；120 个场景 seed 在两两 split 间 **空**；
- 每集首帧 cam_a 的 SHA-256 在 120 集上互不相同（不存在重复场景）；
- `split_equals_success_union = true`（三 split 的并集恰好等于 79 个成功集）；
- 三个 split 已物化为**三个物理独立的 LeRobot 数据集**（见 §4.1），因此"测试集不可能进入训练/归一化/选模"是文件系统的性质，而不是靠自律。

### 2.4 归一化统计来源（重新证明）

用官方 `RunningStats` 重新计算，并与训练管线实际加载的 `norm_stats.json` 逐字段比较：

| 重算方式 | 与已发布文件的最大绝对差 |
|---|---|
| **只用 train 32 集（4,768 帧）**，逐帧、按数据集顺序更新 | **0.0**（mean/std/q01/q99 全部逐位相同） |
| 用全部 79 个成功集 | 0.0524（state mean） / 0.0211（action mean） |

→ 已发布的统计量**可证明只来自训练集**；DROID 的 8 维统计在整条管线中未被使用。

> 这段还纠正了一个技术细节：官方 `RunningStats` 的分位数来自 5000-bin 运行直方图，其 bin 边界由**第一个 batch** 决定，所以分位数是**顺序相关**的；必须按原计算顺序逐帧重放才能复现。按单 batch 重算会得到 0.0085 的差，这不是错误而是顺序效应——已写入 `results/data_audit.json`。

### 2.5 ADAPT-1 的 19 项验证：重新执行

重新执行**同一个、未修改的** `validate_dataset.py`（ADAPT-1 用它做的验证），推理模型换成最终选定的 `pi05_base`：

**结果：21 项检查全部 PASS，0 FAIL，`PASS: true`**（该脚本当前版本共 21 条检查；ADAPT-1 报告里概括为 19/19）。检查内容包括：数据集可打开、fps=15、帧数与源一致、state/action 形状、图像与源 JPEG 逐像素一致、state 与源 proprio 逐位一致、action 等于 `action_policy`、episode 长度、帧索引、prompt、动作 chunk 形状与尾部 padding、官方变换链形状、32 维 padding 全零、HF 软链、**官方 DataLoader 出 batch**、**真实 π0.5 推理**（输出 (15,6)，无 NaN/Inf，第二次调用 0.104 s）。

> 第一次重跑在第 19 项失败：`create_trained_policy` 用默认 `assets_base_dir="./assets"` 找统计量，而我在错误的工作目录下运行。把工作目录切到 `~/experiments/pi05_zerith_workspace`（那里确实有 `assets/pi05_zerith/zerith_m3_11_0`）后全部通过。这是**运行环境**问题，不是数据或模型问题。

<!-- T1_SECTION -->
## 3. 数据契约（继承，未改动）

`state`：30-D proprio（joint_pos 7 / joint_vel 7 / fingertip_quat 4 / ee_linvel 3 / ee_angvel 3 / prev_action_ema 6）。
`cam_a`、`cam_b`：两路**外部**相机，384×384 → 模型输入 224×224。第三相机槽位为零图像 + `mask=False`。**cam_b 不是腕部相机**（它在复用的 `left_wrist_0_rgb` 槽位里）。
指令：`insert the peg into the hole`（单一任务）。

动作：输出 `(15, 6)`。官方 32 维 padding 由 `PadStatesAndActions` 完成（实测 padding 列全 0），**不代表新增 26 个自由度**。动作是世界坐标系下的**目标增量**，名义尺度平移 0.02 m/单位、旋转 0.097 rad/单位，**无夹爪动作**。维度 3（roll）、4（pitch）被环境每步覆写为 π / 0，是失效通道，本轮**保留原始契约、未重定义**。

失败集的 action 语义：失败 episode 的 `action_policy` 是同一冻结 PPO 策略的输出，但**不是成功示范**，所以失败数据集的列名故意**不叫 `action`**（叫 `action_policy` / `action_ema`），从接口上杜绝任何 BC 管线误用。失败集也不参与归一化统计、不参与训练。

---

## 4. 数据处理过程

### 4.1 四个物理独立的数据集

| 数据集 | Episodes | 帧数 | 大小 | 用途 |
|---|---:|---:|---:|---|
| `zerith/m3_11_0_train` | 32 | 4,768 | 883 MB | 训练（唯一进入梯度） |
| `zerith/m3_11_0_val` | 8 | 1,192 | 216 MB | **只用于选模** |
| `zerith/m3_11_0_test` | 39 | 5,811 | 1.1 GB | block B，冻结后**只开一次** |
| `zerith/zerith_failure_m3_11_0` | 41 | 6,109 | 1.2 GB | 失败经验集，供后续 outcome / 信念学习，**不作专家动作** |

为什么拆成四个而不是一个 79 集数据集加 mask：官方 `create_torch_dataset` 直接 `LeRobotDataset(repo_id)` 打开整个 repo，**没有 episode 过滤参数**，一个数据集就意味着 val/test 帧对训练 loader 可达。拆开后"测试集不可达"变成文件系统性质。

帧由**未修改的** ADAPT-0 转换器生成（就是通过 ADAPT-1 验证的那条代码路径）。

### 4.2 统一交互数据结构（T0.3）

每集一个 `unified/episodes/ep_XXX.npz`（共 120 个），字段与语义写在 `unified/UNIFIED_INTERACTION_CONTRACT.json`：

| 字段 | 形状 | 语义 |
|---|---|---|
| `t` / `timestamp_s` | T | 控制步 / 物理时间 = t·step_dt（15 Hz，无漂移） |
| `wall_ts` | T | 采集主机墙钟，仅来源记录 |
| `proprio` | T,30 | 可部署 30-D |
| `obs_policy` | T,19 | 冻结 PPO 自己的观测（含特权相对位姿）→ **不可部署**，仅留档 |
| `privileged` | T,24 | 仿真真值位姿 → **仅监督** |
| `action_policy` | T,6 | 专家输出 = **行为克隆目标** |
| `action_ema` | T,6 | 环境 EMA 状态（= proprio[24:30]），**不是目标** |
| `action_applied` | T-1,6 | = `action_ema[t+1]`，**转移标签** |
| `next_proprio` / `delta_proprio` | T-1,30 | 转移的下一观测及其增量 |
| `insertion_depth_mm` / `lateral_offset_mm` / `axis_error_tot_deg` | T | 由冻结几何定义得到的 outcome（25 mm = 孔底 = 环境成功判据） |
| `transition_valid` | T-1 | 无下一观测时为 False |

图像**不复制**，用 `(repo_id, lerobot_episode_index, frame_index)` 精确引用。

**历史序列索引** `unified/history_index.json`：历史定义为"本机器人此前采集过的 episode，按采集时间排序"，**不按成功/失败过滤**（过去既有成功也有失败），并给出每个 episode 在窗口长度 1/4/8 下的窗口起点范围与窗口数。120 集全部建立。

**本阶段不训练信念网络**，只建立索引与转移记录。

### 4.3 失败原因（T0.2，全部可验证、不打标签靠猜）

规则 `failure_stage/v1` 只用可测量量（插入深度，单位 mm，25 mm = 孔底），每条标签都带它被算出来的数字：

| 阶段 | 判据 | 数量 |
|---|---|---:|
| `never_entered_bore` | 最大插入深度 < 0 | **0** |
| `bore_entry_only` | 0 ≤ 深度 < 10 | **0** |
| `inside_bore_stall_shallow` | 10 ≤ 深度 < 18 | 13 |
| `inside_bore_stall_mid` | 18 ≤ 深度 < 22 | 20 |
| `inside_bore_stall_near_bottom` | 22 ≤ 深度 < 24.5 | 8 |
| `reached_bottom_but_not_accepted` | ≥ 24.5 且失败 | **0** |

- **41/41 都进入了孔内**（最小横向偏差 0.05–0.52 mm），**0/41 到达孔底**；
- 深度亏空 1.55 / 中位 4.83 / 最大 10.81 mm；与实测倾角相关 **r = 0.549**（倾角越大亏空越大，符合紧配合孔内的卡滞物理）；
- 失败集倾角中位 **3.73°**，成功集 1.79–1.92°；
- `contact_mode`：**不可用**。24 维特权量是位姿、19 维策略观测是位姿+速度+上一动作，**整份记录没有接触力/力矩通道**，所以标为 null 并写明原因，而不是用几何代理冒充接触模式。
- 成功/失败物理条件对应关系：**未建立**。41 个失败集的场景 seed 与所有成功集**互不相同**，没有同一场景的成功对照，因此不做任何"配对"。

---

## 5. 数据质量报告（T0.4）

| 项目 | 结果 |
|---|---|
| 总体 | 120 集 / 17,880 帧 / 17,760 转移；四 split 见 §2.3 |
| 成功:失败 | 79:41（65.8%）；按 block A 40/60、B 39/60 |
| 倾斜分布 | band0–1 成功率 100%，随倾角单调下降，band 8/10/11 仅 2/10 |
| 每集帧数 | 全部 149（min = max = 149，标准差 0） |
| 动作统计（120 集，`action_policy`） | 逐维 min/max 均为 ±1（RlGames 限幅）；`|a|>0.99` 比例 [0.204, **0.830**, **0.969**, 0.107, 0.148, 0.321] |
| `action_ema` 饱和率 | [0.045, 0.619, 0.797, 0.066, 0.046, 0.091]（EMA 抹平后明显下降，与 §2.2 的对齐结论一致） |
| 图像缺失率 | **0**；四个数据集各抽样 1/4 帧共 4,471 帧×2 相机解码，**0 张空白**，像素均值 0.49 |
| 时间对齐 | §2.2；120/120 集时间戳严格递增、步长恒为 step_dt |
| 泄漏检查 | 全空（§2.3），归一化统计仅训练集（§2.4） |
| 机器可读 | `results/data_audit.json`、`data_quality_report.json`、`failure_analysis.json`、`t0_1_inventory.csv`、`t0_2_failures.csv`、`t0_4_action_stats.csv`、`t0_4_episode_stats.csv`、`unified/episodes_index.csv` |
| 图 | `results/plots/figure1_dataset_distribution.png`、`figure2_data_contract_alignment.png`、`figure5_data_quality_actions.png` |

---

## 6. 训练配置（T1.2）

完整配置见 `configs/train_a1.yaml`（含每个取值的来源与理由）。要点：

| 项 | 取值 | 来源 |
|---|---|---|
| 初始化 | `pi05_base`（本地 11.59 GB，29/29 已校验） | ADAPT-1 的受控对比：ZERITH 观测上病态产物更少 |
| 模型 | 官方 `Pi0Config(pi05=True, action_horizon=15)` | 冻结数据契约 (15,6) |
| LoRA | 官方 `gemma_2b_lora` + `gemma_300m_lora`（rank 16, alpha 16） | 上游 `pi0_libero_low_mem_finetune` 配方 |
| 冻结 | 官方 `get_freeze_filter()` **+ 项目侧追加冻结 SigLIP 视觉塔** `.*PaliGemma/img.*` | 本任务要求"初期冻结视觉语言主干"；32 集无法支撑 4 亿参数视觉塔适配 |
| 可训练参数 | **52,153,376**（49,987,584 LoRA + 2,165,792 非 LLM 模块）= 3,403,421,456 的 **1.53%** | 实测 |
| 损失 | 官方 flow-matching `Pi0.compute_loss` | 未改 |
| batch / steps | 32 / 3000（≈20.1 epoch） | 实测预算（下方） |
| lr | cosine，warmup 300，peak 5e-5，decay 5e-6 | 上游 pi05_libero 的 peak 值 |
| optimizer | 官方 `AdamW(b1 .9, b2 .95, wd 1e-10, clip 1.0)` | 官方默认 |
| EMA | 关闭（`ema_decay=None`） | 官方：LoRA 微调关 EMA |
| 数据 | 只读 train 32 集；val 8 集只做选模；test 39 集不加载 | §2.3 |

**预算实测（8 / 32 / 64 三个 batch size 全部用真实 loader + 真实官方 train_step 测过）**：

| batch | step 时间中位 | 吞吐 | JAX 峰值显存 |
|---|---:|---:|---:|
| 8 | 0.6169 s | 12.97 帧/s | 20.07 GB |
| **32** | **2.2172 s** | **14.43 帧/s** | 23.14 GB |
| 64 | 4.4914 s | 14.25 帧/s | 34.21 GB |

bs32 是三者中**吞吐最高**的（14.43 帧/s），只占 97 GB 中的 23 GB；bs64 显存与单步时间都翻倍、吞吐反而略低，bs8 吞吐最低。曲线在 32–64 之间基本持平，因为代价由 3.35B 参数的前向/反向决定，而不是 batch size。**训练中实测**：2.048 s/step（3000 步中位）、GPU 利用率 100%、nvidia-smi 59,478 MiB。

**checkpoint 策略**：官方 saver 每个 checkpoint 都写完整 3.35B 参数（6.7 GB），磁盘只有 18–20 GB 可用，**装不下**。因此只存"训练真正改变的部分"：LoRA 参数 + 对应 AdamW 状态 = **493.4 MB/个**（keep_last=5），另有 best 槽只存参数 **185 MB**。恢复的正确性由 preflight 第 10 项证明（见 §7）。

---

## 7. 训练前检查（T1.3）：11/11 PASS

| 检查 | 结果 |
|---|---|
| 1 权重加载 | 通过；可训练 52,153,376 / 冻结 3,351,268,080；可训练项 = LoRA 28 张量 + 非 LLM 8 张量；**视觉塔可训练张量数 0** |
| 1b 基础权重逐张量比对 | **51/51 张量通过**：冻结项与"官方 bf16 转换后的 checkpoint 值"逐位相同，可训练非 LoRA 项与 checkpoint 逐位相同（fp32↔bf16 的原始差 0.595 完全来自位宽转换，即官方 `astype(bfloat16)` 的结果，不是加载错误） |
| 2 DataLoader 输出 | `state[32,32] action[32,15,32] tokens[32,200] images[32,224,224,3]×3` |
| 3 维度与 padding | state 第 30–31 列 = 0.0，action 第 6–31 列 = 0.0，horizon = 15 |
| 4 图像 mask | base/left mask 全 True，right mask 全 False 且图像为常数 −1 |
| 5 归一化来源 | 由官方 `DataConfig` 加载，`use_quantile_norm=True`，state 30 维 / action 6 维，与训练集统计 SHA-256 一致 |
| 6 NaN/Inf | batch 全有限 |
| 7 显存预算 | JAX 峰值 25.21 GB，GPU 0 已用 59,478/97,887 MiB，GPU 1 未参与 |
| 8 磁盘预算 | 可用 20.2 GB，计划占用 2.96 GB |
| 9 前向+反向 | loss 0.5805、grad_norm 1.542 均有限；28 个 LoRA 张量全部更新；**冻结参数变化 0.0**（无 weight decay 泄漏） |
| 10 checkpoint 往返 | 参数差 **0.0**、优化器状态差 **0.0**；从恢复状态继续 3 步，loss 序列 [0.51893, 0.51606, 0.50228] 与未中断轨迹**完全相同**，3 步后参数差 **0.0**；单 ckpt 493.4 MB，保存 0.62 s |

**T1.1 官方训练机制检查结论**（逐条读源码 + 实测）：
- 官方 **确实支持 LoRA**（`gemma_2b_lora` / `gemma_300m_lora` + `Pi0Config.get_freeze_filter()`），且 `CheckpointWeightLoader` 会自动补齐 `.*lora.*` 缺失张量 —— 所以**不需要**退回全参数微调；
- 官方 `scripts/train.py` 被**逐字复用**（按文件路径导入 `init_train_state` 与 `train_step`），未改一行；
- 官方训练脚本**没有验证集、且每个 checkpoint 写 6.7 GB 全参数**，因此项目侧补了两件事：确定性验证损失、LoRA-only checkpoint。这两点都是"加"，不是"改上游"。
- 一个**必须报告的偏离**：官方 LoRA 配方并不冻结视觉塔（实测可训练参数 466,957,072 = 13.7%，几乎全在 `PaliGemma/img`）。本任务的"冻结视觉语言主干"要求与之冲突，因此 A1 追加冻结视觉塔，可训练参数降到 1.53%。两组数字都记录在案，可审计。

---

## 8. 训练过程（T1.4，真实运行）

| 项 | 值 |
|---|---|
| 运行名 | `lora_a1`（配置 `configs/train_a1.yaml`，sha256 `45f04bcc53bf66a5…`） |
| 步数 | **3000 / 3000**（无中断、无重启） |
| 墙钟 | **109.4 分钟** |
| step 时间 | 中位 **2.048 s**（2000 次以上采样，min 2.013 s） |
| GPU | 利用率中位 **100%**，显存 **59,478 MiB**，JAX 峰值 25.2 GB（仅 GPU 0） |
| 日志 | `results/train_metrics_lora_a1.jsonl`（314 行：301 条训练、13 条验证） |

**损失曲线**

| step | 0 | 100 | 250 | 500 | 750 | 1000 | 1500 | 2000 | 2500 | 2999 |
|---|---|---|---|---|---|---|---|---|---|---|
| train loss | 0.5522 | 0.1550 | 0.0441 | 0.0251 | 0.0237 | 0.0226 | 0.0193 | 0.0156 | 0.0151 | 0.0160 |

| step | 0 | 250 | 500 | **750** | 1000 | 1250 | 1500 | 1750 | 2000 | 2250 | 2500 | 2750 | 3000 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| **val loss** | 0.5279 | 0.0636 | 0.0531 | **0.05000** | 0.0501 | 0.0519 | 0.0531 | 0.0527 | 0.0548 | 0.0556 | 0.0572 | 0.0576 | 0.0579 |

**选模**：全程只用 val（8 集，固定噪声键，确定性）选模。**最佳 checkpoint = step 750，val loss 0.050003**。之后 val loss 缓慢上升（3000 步时 0.0579）而 train loss 继续下降到 0.015 左右——这是**典型的过拟合**：32 集 / 4,768 帧在约 5 个 epoch（step 750）后被记住。**没有**用训练集表现选模，也没有在测试集上回头调任何超参。

**checkpoint 策略落地情况**

| 项 | 值 |
|---|---|
| resume 槽（参数 + AdamW） | 每 500 步一个，共 6 个（500…3000），`keep_last=5` → 磁盘 **2.4 GB** |
| best 槽（只存参数） | **185 MB**，仅在 val 改善时覆盖 |
| 单 ckpt 大小 | 493.4 MB（实测） |
| 磁盘（训练结束） | 13 GB 可用（低于训练前的 20.2 GB，差额 = 2.4 GB ckpt + 2.4 GB 恢复测试副本 + 数据） |

**恢复验证（对真实产物）**

1. preflight 第 10 项：从 checkpoint 恢复后继续 3 步，loss 序列与未中断轨迹**完全相同**（差 0.0），参数与优化器状态差 **0.0**。
2. `results/resume_check.json`（对真实运行的产物）：最后一个 checkpoint 恢复到 **step 3000**；在固定训练 batch 上 loss = **0.0465**，而未训练初始状态是 **0.5173**（低 11 倍）→ 权重确实是训练后的；best 槽的 loss 0.0623、参数到初始点的 L2 距离 101.04，last 槽 102.09（差 1.05）→ **best ≠ last，选模不是空操作**。
3. 一个**如实记录的失败**：我用 `train_lora.py --resume` 在 checkpoint 副本上做端到端 2 步续训时，进程卡在 `pipe_write`（dataloader worker 的管道 IPC），15 分钟后被我 kill 并用上面的 `resume_check.py`（`num_workers=0`）替代。**端到端的"位精确续训"证据来自 preflight 第 10 项，不来自这次尝试。**

---

## 9. 基线评估：A0 vs A1（测试集 block B，只开一次）

**协议**：39 个测试 episode / 5,811 帧；同一份 train-only 归一化统计、同一 prompt、同一 10 步 flow-matching 采样、**同一逐步噪声键**（`fold_in(key(12345+7919), batch_index)`）。预测经官方 `Unnormalize` 回到物理单位，再由 `ZerithOutputs` 截断到 6 个真实通道。A0 = 官方 `pi05_base` 零样本（`config.model.load(restore_params(..., bfloat16))`，即官方推理路径）；A1 = `pi05_base` + step 750 的 LoRA。

> loader 取整使评估帧数为 182×32 = **5,824**，比测试集 5,811 多 13 帧（最后一批重复），已如实记录。

| 指标（物理单位：m 或 rad） | A0 零样本 | **A1 LoRA** | 常数基线（训练均值动作） |
|---|---|---|---|
| 总 MAE | 0.5871 | **0.1527** | 0.2712 |
| 总 RMSE | 0.7279 | **0.3112** | 0.4192 |
| 相对 A0 的 MAE | — | **−74.0%** | — |
| 相对常数基线 | **+16.5%（更差）** | **−43.7%** | — |
| 逐维 MAE (x,y,z,roll,pitch,yaw) | 0.465 / 0.907 / 0.261 / 0.678 / 0.526 / 0.686 | **0.294 / 0.129 / 0.0138 / 0.220 / 0.137 / 0.122** | 0.390 / 0.246 / 0.0077 / 0.419 / 0.168 / 0.396 |
| chunk 内平滑度 \|Δ\| | 0.0117（过平） | **0.0427** | 0（常数） |
| 专家平滑度 \|Δ\| | 0.0560 | 0.0560 | 0.0560 |
| 超出训练 q01–q99 比例 | 2.1% | **18.1%** | 0% |
| NaN/Inf | 无 | 无 | 无 |
| chunk 误差（horizon 0→14） | 0.592 → 0.583（几乎不变=常数输出） | **0.169 → 0.143** | 0.293 → 0.249 |
| 推理延迟 / 观测（bs32） | 21.5 ms | 24.8 ms | — |
| 两者输出相关性 | — | r = 0.342 | — |
| 两模型同驻显存峰值 | 28.8 GB | | |

**怎么读这张表（重要）**

- **A1 相对 A0 的动作误差降了 74%**，而且**同时**优于常数基线 44%——说明它学到了随观测变化的动作，而不是退化成常数。
- **A0 比"永远输出训练均值"还差 16.5%**，且其输出几乎不随时间变化（平滑度 0.0117、chunk 误差不随 horizon 变化）。这与 ADAPT-1 的结论一致：**零样本 π0.5 不具备 ZERITH 任务能力**，"能推理"不等于"会做任务"。
- **A1 的越界比例更高（18.1% vs 2.1%）**，集中在饱和通道 y（36.7%）和 z（57.3%）：训练集里这两维动作被 RlGames 限幅钉在 ±1（归一化后恰为 q01），A1 预测略微越过 q01。**这两维恰恰是 A1 误差最小的两维**（0.129 / 0.0138），所以这不是"输出崩坏"，而是一个真实的分布性注意点，已记录。
- **绝对数值偏低是正常的**：动作以"目标增量"为单位，平移名义尺度 0.02 m/单位，MAE 0.29 对应约 5.8 mm 的平移增量差。
- **本阶段没有闭环部署，所以不报告任务成功率。** 上面的数字是"冻结 PPO 专家动作复现误差"，不是"装配成功与否"。ADAPT-1 已经证明，把专家动作的 L1 距离直接解释成成功率是不成立的。

---

## 10. 论文图表（全部由脚本从真实结果生成）

| 图 | 文件 | 内容 |
|---|---|---|
| Figure 1 | `results/plots/figure1_dataset_distribution.png` | 成功/失败数量、倾角直方图、横向偏移参数、episode 长度、划分、倾角×split 覆盖 |
| Figure 2 | `results/plots/figure2_data_contract_alignment.png` | t 时刻两路相机、t+1 观测、proprio 通道、`action_policy` / `action_ema` / `action_applied` 的三条不同曲线与位移关系、对齐残差（恒 0）、特权 outcome 曲线 |
| Figure 3 | `results/plots/figure3_training_curves.png` | train loss、val loss + 最佳 checkpoint 标记、学习率 |
| Figure 4 | `results/plots/figure4_action_comparison.png` | A0 vs A1 vs 常数基线的逐维 MAE/RMSE、chunk 误差- horizon、越界比例 |
| Figure 5 | `results/plots/figure5_data_quality_actions.png` | 逐维动作直方图（训练 vs A1 预测）、饱和比例、限幅线 |

生成脚本：`scripts/make_figures.py`（读 `results/*.json` 与 `unified/episodes/*.npz`，**没有任何手写数字**）。

---

## 11. 失败、偏离与限制（必须一起读）

1. **没有闭环部署** → 不报告任何成功率。所有"改进"都在开环动作空间里。
2. **A1 在 step 750 后过拟合**：val 0.0500 → 0.0579（3000 步），train 0.024 → 0.015。32 集支撑不起 3000 步。**这一条本身就是 T2 的动机之一**：数据量小、且同一物理条件下的多回合经验被浪费了。
3. **偏离官方 LoRA 配方**：官方 `get_freeze_filter()` 只冻结 LLM 主干，实测可训练 466,957,072 参数（13.7%），其中绝大部分是 4 亿参数的 SigLIP 视觉塔。本任务要求"初期冻结视觉语言主干"，所以我追加冻结 `.*PaliGemma/img.*`，可训练降到 52,153,376（1.53%）。**两组数字都已记录**；代价是 A1 不能直接与公开的 LIBERO LoRA 结果横向比较。
4. **评估有 13 帧重复**（182×32 与 5,811 的取整差），影响可忽略但已披露。
5. **A1 的 18.1% 越界比例**（见 §9），集中在两个饱和通道。
6. **`contact_mode` 不可用**：整份记录没有接触力/力矩通道；已明确标 null，没有用几何代理冒充。
7. **失败/成功的物理条件配对没有建立**：41 个失败集的场景 seed 与所有成功集互不相同，没有同场景对照，因此不做任何配对，也不声称任何"因果"。
8. **端到端 `--resume` 续训卡在 pipe_write 被终止**（§8），位精确续训的证据来自 preflight 第 10 项与 `resume_check.py`。
9. **验证损失与训练损失不可跨模型比较**：都是归一化空间里的 flow-matching loss。
10. **磁盘一直很紧**：训练结束剩 13 GB（其中 2.4 GB 是恢复测试副本）。已删除该副本回收空间；**没有再删除任何其他项目资产**。

---

## 12. 后续 T2 所需的数据接口（已就绪）

| T2 需要 | 位置 | 状态 |
|---|---|---|
| 多回合转移记录（含真实施加动作与下一观测） | `unified/episodes/ep_XXX.npz` 的 `action_applied` / `next_proprio` / `delta_proprio` | ✅ 17,760 条 |
| 历史序列索引（按采集顺序的"过去"） | `unified/history_index.json`（窗口长度 1/4/8、前序 episode 列表） | ✅ 120 集 |
| 物理真值标签（仅监督） | `unified/manifest.json` → `physical_params`，`deployable=false` | ✅ |
| outcome / 失败证据 | `insertion_depth_mm` 序列 + `results/failure_analysis.json` | ✅ |
| 可适应的策略 | A0（零样本）与 A1（`lora_a1_best`, step 750） | ✅ |
| 失败经验（不得当专家动作） | `zerith/zerith_failure_m3_11_0`（列名故意不叫 `action`） | ✅ |

**明确禁止**（写入 `UNIFIED_INTERACTION_CONTRACT.json` 的 `prohibited` 字段）：`physical_params` 进入模型输入、`privileged` / `obs_policy` 进入模型输入、`action_applied` 当行为克隆目标、失败轨迹当专家动作、把 EMA 滤波烘焙进 BC 目标。

T2 需要**新增**（本阶段没有做）：history encoder、prediction-residual 计算与 gate、physical belief head（多假设）、belief-conditioned policy、主动探测控制器。

---

## 13. Gate 状态

| Gate | 状态 | 证据 |
|---|---|---|
| T0.1 数据审计重跑 | **PASS** | 120/120 集数据与图像完整，对齐误差 7.15e-08，零泄漏 |
| T0.1 ADAPT-1 验证重跑 | **PASS** | 21/21 检查，0 FAIL |
| T0.2 失败集整合 | **PASS** | 41/41 转换 + 可验证失败阶段（孔内卡滞 41/41，0 到达孔底） |
| T0.3 统一交互数据 | **PASS** | 120 集 / 17,880 帧 / 17,760 转移 + 历史索引 + 契约 |
| T0.4 数据质量报告 | **PASS** | JSON/CSV/图 1、2、5 |
| T1.1 官方训练机制检查 | **PASS** | 官方 LoRA 支持已确认，未改上游，偏离点已报告 |
| T1.2 训练配置 | **PASS** | YAML 全参数 + 来源 + 实测预算 |
| T1.3 训练前检查 | **PASS** | 11/11（含逐张量权重比对、checkpoint 往返） |
| T1.4 正式训练 | **PASS** | 3000/3000，109.4 min，val 选模 step 750 |
| T1 评估 A0 vs A1 | **PASS** | 5,824 帧，MAE −74.0%，无 NaN/Inf |
| 闭环成功率 | **NOT ATTEMPTED** | 本阶段不做闭环部署，因此**没有**成功率结论 |

---

## 14. 复现方式与交付物

`@bash
# 0) 环境（reboot 后需要重建，脚本幂等）
bash experiments/pi05_bootstrap/scripts/setup_env.sh

# 1) T0.1 审计（CPU）
python scripts/audit_data.py
# 2) T0.2 失败集
python scripts/convert_failures.py
# 3) 三个 split 数据集
bash scripts/convert_splits.sh
# 4) T0.3 统一交互数据
python scripts/build_unified.py
# 5) T0.4 质量报告
python scripts/data_quality_report.py
# 6) ADAPT-1 验证重跑
bash scripts/revalidate_adapter.sh
# 7) 训练前检查
python scripts/preflight.py --batch-size 32
# 8) 训练（~110 min, GPU 0）
python scripts/train_lora.py --config configs/train_a1.yaml
# 9) 恢复验证 + 评估 + 图 + 汇总
python scripts/resume_check.py
python scripts/eval_policies.py --ckpt-dir <best> --out results/eval_a0_a1.json
python scripts/make_figures.py
python scripts/build_summary.py
`@

交付物：`results/summary.json`、`results/metrics.json`、`results/plots/`、本报告、`experiments/pi05_belief_adapt/{scripts,configs,results,unified}`。大体积数据（数据集体积 5.5 GB、checkpoint 2.6 GB、权重 12 GB）**不进 Git**。
