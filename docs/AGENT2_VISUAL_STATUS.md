# AGENT2 视觉数据采集状态审计（M3.1 / M3.2 前置）

日期：2026-11-27 · 工作区：`/srv/drone/Desktop/零次方/adaptive_vla_assembly`
范围：只做审计与契约设计。**本文不含任何伪造的相机数据，不声称已跑通 Isaac Lab RGB 采集，未修改任何模型文件。**

---

## 0. 结论先行（可核对）

| 项目 | 实测结果 |
|---|---|
| 目标数据：Isaac Lab Factory PegInsert 专家 RGB episode | **0 条** |
| 目标数据：可用 RGB 帧（≥256×256 且与本任务、专家动作同步） | **0 帧** |
| 已直接存储的 64×64 数据集 | **0**（全盘无 64×64 图像文件；64 仅出现在模型/合成 smoke 配置） |
| 本机能否跑 Isaac Lab 采集 | **不能**（无 NVIDIA 驱动、无 isaaclab/isaacsim、无 GPU） |
| 现有采集脚本是否保存图像 | **否**（collector 与 eval 都没有任何取图代码） |
| 目标数据当前所在地 | 远端 GPU 服务器（脚本默认 `/home/student4/...`），本机不可达 |

任务状态：**BLOCKED**。视觉数据采集在本机范围内不可执行；下方第 5 节给出解除条件，第 6 节给出下一轮（在 GPU 服务器上）可直接执行的最小采集契约。

已集成 Agent 4 的部署契约：proprio 固定 **30-D**（§6.3.1，排除特权量 fingertip_pos_rel_fixed、prev_actions 取官方 EMA），RGB 保持**原生 ≥256 + JPEG**，resize 仅在训练/部署侧在线进行。§6 已对齐 `models/real_dataset.py` 的最终读取契约（`rgb/` 帧目录、`action`/`success` 键、meta `success`/`instruction_id`）。原先标注的 26-D canonical 与缺失 `docs/DATA_CONTRACT.md` 两项已在 Agent 3/4 集成中解决：loader 现支持 30-D canonical（含 fingertip_quat），数据契约文档已存在。

---

## 1. 本机环境实测（阻塞根因）

| 检查 | 实测值 | 证据 |
|---|---|---|
| NVIDIA 驱动 | 不可用：`nvidia-smi` 报 "failed because it couldn't communicate with the NVIDIA driver" | `nvidia-smi` |
| `/proc/driver/nvidia` | 目录存在但为空（无 version/devices 文件） | `ls -la` |
| isaaclab / isaacsim / omni / rl_games / gymnasium / mujoco | Python 侧全部 MISSING | `python3 -c "import ..."` |
| torch（系统 python） | 未安装 | 同上 |
| torch（zerith .venv，`零次方/.venv` 软链） | `2.15.0+cpu`，`cuda_available=False` | `.venv/bin/python -c` |
| 本机 Isaac 安装（`~/IsaacLab`、`/opt/isaac*` 等） | 不存在 | `ls -d` / `find /home /srv` |
| SSH 目标主机（dsh-ssh） | `ssh_list` 返回空列表；`~/.dsh/dsh-ssh.json` 不存在 | 只有 `~/.ssh/config` 里两台无关的 `orangepi` 主机 |
| 本机能拿到的 Python 依赖 | numpy 2.5.1 / PIL 10.2.0 / cv2 5.0.0；**h5py 缺失** | `python3 -c` |
| 本机磁盘 | `/dev/nvme0n1p6` 125G，已用 85G，**可用 35G** | `df -h` |

结论：Isaac Lab AppLauncher 无法在本机启动（需要 CUDA + kit），因此本机既不能采集也不能验证渲染；文档 M3.1 中的采集结果全部来自远端服务器，本机无副本。

---

## 2. 本地候选数据全量清单（逐项判定，不误标）

### 2.1 `precision_assembly/datasets/raw/episode_000001` —— 真机 RealSense RGB-D，**不是**目标数据

| 项 | 实测 |
|---|---|
| RGB | 269 个 PNG，`640×480`，RGB |
| Depth | 269 个 `.npy`，`uint16`，单位 mm，invalid = {0, 65535}，`640×480` |
| 同步 | `timestamps.csv` 269 行：RGB 与 depth 时间差最大 **35.30 ms**，中位 10.37 ms；`valid=1` 269/269 |
| 时长 | 9.894 s（metadata `duration_s` 10.054） |
| 相机 | `rs/cam_high`（ZERITH-H1-PRO，RealSense；同机另有 cam_left_wrist / cam_right_wrist） |
| 附带 | `camera_info.json`（内参 606.55 / 388.33）、`metadata.json`（含相机位姿、SDK 版本等） |
| **缺少** | **无 action、无 proprio、无 success 标签、无 instruction**；单场景、单次采集 |

判定：真机感知数据（M1 交付物），来源与任务均与 Isaac Lab Factory PegInsert 无关。**不可作为 VLA 专家轨迹**（没有动作与成功标签）；其价值仅在于「同步 RGB-D 采集格式」的参考实现（见 6.5）。

### 2.2 `precision_assembly/datasets/parts/source/*` —— 零件参考帧，**不是**目标数据

- `rotor_01/images`：20 张 `640×480` PNG；`rotor_01/aligned_depth`：20 个 `640×480` uint16 npy
- `stream_check_depth/images`：10 张 `640×480`；`stream_check_depth/aligned_depth`：10 个 npy
- 用途：M2.1 YOLO 零件数据集与对齐检查。单个静态场景，无动作/无时序语义。

### 2.3 `precision_assembly/logs/vendor_episode/episode.hdf5` —— 厂商格式样本，**格式未解析**

- 大小 118,629,312 B（114 MB），唯一文件；本机无 h5py / h5dump，**无法打开验证内容**。
- 仅从文件内字符串可确认的键：`timestamp`、`observation`、`action`、`subtask_transitions`、`episode_id`、`task_id`、`task_name`、`version`、`control_frequency`(=30)、`action_mode`(=absolute)、`total_subtasks`/`completed_subtasks`；相机通道 `rs/cam_left_wrist`、`cam_high`、`cam_right_wrist`，编码 `jpeg`/`uint8` + 深度 `zlib`/`uint16`；含 `jpeg_quality` 字段。
- 判定：零次方数据采集工具链样本格式（真机/厂商工具），**不是** Isaac Lab 数据；且未验证其是否为 PegInsert 专家轨迹。**不计入目标数据**。

### 2.4 `zerith_h1_mujoco/logs/m2_2_1/episodes/L0_chamfer_s00..s06` —— MuJoCo 仿真，**不是**目标数据，且分辨率不足

| 项 | 实测（7 条 episode 全部一致） |
|---|---|
| 帧 | 每条 **96 张 JPEG，160×160**，共 672 张；`frames_every_n_steps=6`，而 episode 长 **574 步** |
| 状态 | `observations.npz`：step/q/qd/ee_pos/ee_quat/ee_vel/**action(574,7)**/peg_contact_force/total_contact_force/ncon_peg/progress/phase/reward/done/saturation |
| 特权真值 | `ground_truth.json`：peg_pos/peg_quat/hole_xy/hole_top/depth_mm/xy_mm/verticality/weld_relpose_error/fail_reason |
| 成功标签 | `meta.json → result.success`：**7/7 全部 `false`**（`success_held` 亦 false；失败原因均为 "contact force 18.79 N above 8.0 N"） |
| 环境 | MuJoCo 4.0.1 / Python 3.12；相机 `item_1/right_d405`；level L0，bore 20 mm |

判定：这是 ZERITH-H1 MuJoCo 工程的 M2.2 失败轨迹，**双重不合格**：(a) 非 Isaac Lab Factory PegInsert；(b) 160×160 < 256。**不得当作目标 RGB 数据**，也不得用它冒充"至少 256"的采集成果。

### 2.5 其余图像：预览图 / 截图 / VLN 叠加图，**非 episode 数据**

`precision_assembly/logs/*`（alignment、part_reference、vln、m2_audit 联络表等，640×480…1920×960，共 16 张图片）、`zerith_h1_mujoco/docs/screenshots`（1280×720 等 11 张）——均为可视化/文档截图，无时序、无动作。

### 2.6 视频与 64×64 文件

- 视频（mp4/avi/mov/mkv/webm）：**0 个**。
- 64×64 图像文件：**0 个**（全盘扫描覆盖 640×480、160×160、800×800、960×882、1024×768、1280×720、1440×600、1440×540、1920×960 等尺寸，无 64 级尺寸）。

### 2.7 计数汇总

| 类别 | episode | 帧 | 是否目标 |
|---|---|---|---|
| Isaac Lab Factory PegInsert RGB（目标） | **0** | **0** | 目标（缺失） |
| 真机 RealSense RGB-D（precision_assembly M1） | 1 | 269 @640×480 | 否（无 action/success） |
| 零件参考帧（parts/source） | — | 30 @640×480（+30 depth） | 否（静态单场景） |
| 厂商 HDF5 样本 | 1（未验证） | 未知（无法解析） | 否（非 Isaac Lab） |
| MuJoCo 轨迹（zerith M2.2） | 7 | 672 @160×160 | 否（非 Isaac Lab 且 <256） |

---

## 3. 现有采集脚本审计（逐点，带行号）

### 3.1 `scripts/m3_1_collect.py`（当前唯一采集脚本）

**实际落盘内容（每 episode）**
- `arrays.npz`：`t`、`joint_pos`、`joint_vel`、`action`、`reward`、`terminated`、`truncated`
- `meta.json`：`episode`、`steps`、`policy_kind`、`policy_ckpt`、`action_dim`、`reward_sum`、`info`（**仅最后一步**的标量 info）、`wall_s`
- 规模证据：M3.1 报告实测 5 ep × 120 step ≈ 2.6 KB/episode → **不含任何图像**

**逐项判定**

| 需求 | 现状 | 精确缺失点 |
|---|---|---|
| ≥256×256 原始 RGB | **完全没有图像** | L15/L17 只有 `--enable_cameras` 传给 AppLauncher；场景中**没有创建任何相机**（无 TiledCameraCfg 注入），L66–L89 的 step 循环里没有任何取图/写图调用；docstring L2 声称 "RGB jpg" 与实现不符 |
| JPEG 质量 | 无实现 | 无 `--jpeg_quality` 参数、无编码调用 |
| 帧/动作同步 | 无帧，故无同步；时间戳用**墙钟相对值** | L74 `t.append(time.time()-t0)`：非仿真时间（应为 step_counter × step_dt），跨进程/负载波动，不可用于与帧或动作对齐；也无 `sim_step` / `camera_timestamp` |
| 每步 obs | **未保存** | L70 后的 `obs`（policy 19 维）从未写入；只存了关节 14 维；critic/privileged 43 维未存 |
| privileged_state | **未保存** | 无 peg/hole 真值位姿、插入深度、xy 误差、接触力（M3.1 报告 §4-3 已自认未完成） |
| success 标签 | **仅最后一步 info 的标量痕迹**，无 success 字段 | L79–L87 只把最后一步 info 汇总成 `last_info`；`logs_rew_curr_success` 未按步保存，episode 级 success 未计算（M3.1 报告 §2 明确：该键是**当前步**成功标志，不能直接当 episode 成功率） |
| episode 边界 | 状态数组**未跨集污染**（L58 reset、L88 终止即 break、L103 保存后再 reset） | 但**首帧/reset 帧未保存**，无 `episode_start` 标记；若加入相机，需保证首帧来自 reset 后的同一步（见 6.6） |
| 专家性 | `policy_kind=zero_action_debug` 曾出现 | 已标注，不冒充专家（M3.1 报告 §4-1） |

### 3.2 `scripts/m3_1_eval.py`

| 需求 | 现状 | 精确缺失点 |
|---|---|---|
| 相机 | docstring L3 声称 "optionally save RGB frames with a TiledCamera" | L10/L14 只把 `--camera` 传给 AppLauncher，**脚本内没有任何 TiledCamera 构造、没有 `cam.data.output` 读取、没有写图** |
| success | L71–L73 用 `logs_rew_curr_success` 的**逐步 OR** 作为 episode success | 与官方 episode 判据不等价（M3.1 报告 §2 已警告）；应为「插入深度+保持步数」判据（需在服务器任务源码确认） |
| 其余 | 结果只写 `eval.json`（reward/steps/success） | 无图像、无 privileged_state、无逐帧标签 |

### 3.3 其他脚本

- `scripts/check_task.py`：`enable_cameras=True` 但同样不保存图像；任务名为 `Isaac-Factory-PegInsert-Direct-v0`。
- **任务名不一致（需先确认）**：`check_task.py` / `train_ppo.sh` / `eval_policy.sh` 用 `Isaac-Factory-PegInsert-Direct-v0`，而 `m3_1_collect.py` / `m3_1_eval.py` 用 `IsaacContrib-Factory-PegInsert-Direct`（M3.0 报告确认后者可训练）。采集前必须统一并记录实际注册名。
- `m3_1_eval.py` 的 `CFG` 是绝对路径 `/home/student4/IsaacLab/...`，collector 是相对路径 —— 两处不可移植，采集契约要求参数化。

---

## 4. 缺口汇总（不可伪造清单）

1. **没有目标 episode**：本地 0 条、0 帧；M3.1 的 5 条 `zero_action_debug` 也在远端，且非专家。
2. **没有相机注入**：任何脚本都未创建 TiledCamera，`--enable_cameras` / `--camera` 只是 AppLauncher 开关，属"打开了相机子系统但场景里没有相机"。
3. **没有 256+ 存储**：现有产物无图像；若继续用 current 脚本，永远得不到 RGB。
4. **没有同步**：无仿真时间、无相机时间戳、无帧↔动作索引关系。
5. **没有成功标签**：逐步 `logs_rew_curr_success` 未落盘，episode 判据未实现。
6. **没有 privileged_state**：peg/hole 位姿、深度、接触力全缺。
7. **本机不可执行**：无驱动/无 Isaac/无 SSH 目标（见 §1）。

---

## 5. 阻碍项与解除条件

| # | 阻碍 | 解除条件 |
|---|---|---|
| B1 | 本机无 NVIDIA 驱动、无 isaaclab/isaacsim、CPU-only torch | 在 GPU 服务器执行；或本机装驱动+CUDA+Isaac Lab（超出本任务范围，需用户批准） |
| B2 | 无 SSH 主机配置（`ssh_list` 为空）、无 GPU 服务器凭据 | 用户在 dsh-ssh 配置目标主机（或由用户在服务器侧执行并回传） |
| B3 | 采集脚本无相机/图像/同步/标签实现 | 按 §6 契约改造 `scripts/m3_1_collect.py`（新增参数与写入逻辑），在服务器上以 `--enable_cameras 1` 运行 |
| B4 | 任务注册名不一致、CFG 路径硬编码 | 统一 task id + 参数化配置路径，manifest 记录实际值 |
| B5 | 磁盘预算（本机 35 GB 可用；服务器 M3.1 记录 41 GB） | 先按 5 episode 校验体积（§6.7 估算），再决定全量规模与存放位置 |

> 说明：B1/B2 是本轮任务边界（"本机无 GPU/无 SSH 目标"）；B3–B5 是脚本层工作，可在服务器侧一次性完成。

---

## 6. 下一轮最小采集契约（GPU 服务器执行）

以下为**必须满足**的最小集合；未满足则产物不得标记为「目标 RGB 专家数据」。

### 6.1 分辨率与压缩（原始分辨率优先）

- 渲染分辨率：**256×256 或更高**（推荐渲染即 256×256；若用更高原生分辨率，**不得**降采样后再存，保存原生尺寸）。
- 存储：每帧独立 **JPEG，quality = 95**，`subsampling=0`（4:4:4，避免色度损失影响细小间隙），文件内记录 `jpeg_quality=95`。
- **禁止**：任何 64×64（或 <256）降采样写入数据集；模型侧如需 64×64，在 **DataLoader 内** resize，数据集文件保持 ≥256。
- 校验：`PIL.Image.open(...).size >= (256,256)` 对每一帧成立；manifest 里记录实际 W×H。

### 6.2 目录布局（每 episode 一个目录，原子写入）

    <out>/
      splits.json               # 推荐：{"train":["ep_000","ep_001"],"val":["ep_002"],"test":[]}（real_dataset.py 读取；缺失则警告并自动切分）
      ep_000/
        rgb/frame_000000.jpg    # **帧目录必须是 rgb/**（real_dataset.py 只扫描 rgb/），reset 后第一步起 0..T-1 连号
        rgb/frame_000001.jpg
        ...
        arrays.npz              # 逐 step 数值（见 6.3）
        meta.json               # episode 级元数据（见 6.4）
        manifest.json           # 可选：sha256 + 实际尺寸 + 采集参数快照

- 布局与 `models/real_dataset.py` 的读取契约一致：它只认 `rgb/frame_%06d.(png|jpg|jpeg)`（8-bit RGB、≥256、逐集尺寸一致）或 npz 内 `images` [T,H,W,3]/[T,3,H,W] 二者之一；同时出现两者直接报错；`frames/` 等其它目录名不会被识别。
- 先写 `*.tmp` 再 rename；失败残留 .tmp 不得计入 episode 数。
- 目录名与 episode id、seed、task id 一并记入 `meta.json`。

### 6.3 每步键（`arrays.npz`，长度必须全部 = 步数）

| 键 | 形状/类型 | 说明 |
|---|---|---|
| `frame_index` | (T,) int32 | 与 `rgb/frame_%06d.jpg` 编号一一对应 |
| `sim_step` | (T,) int64 | `common_step_counter`（含 episode 内计数），**同步主键** |
| `sim_time_s` | (T,) float32 | `sim_step × step_dt`（或 episode_length × dt），非墙钟 |
| `wall_time_ns` | (T,) int64 | 仅用于诊断，不参与对齐 |
| `obs_policy` | (T, 19) float32 | env 的 policy obs（dim 记录于 meta） |
| `proprio` | **(T, 30) float32** | 部署可观测 proprio，顺序固定为 §6.3.1 的 30-D 契约（Agent 4 集成要求） |
| `action` | (T, 6) float32 | **必填**：实际下发给 env 的**原始动作**（real_dataset.py 的必填键名，读取时不做任何归一化） |
| `action_norm` | (T, 6) float32 | 可选：仅在确实施加了归一化时保存，可为诊断用；real_dataset.py 不读取该键，**不得**用 raw 值重复填充 |
| `reward` | (T,) float32 | |
| `success` | (T,) bool 或 0/1 数值 | 逐步成功来自 `info["logs_rew_curr_success"] > 0`（real_dataset.py 的键名 `success`，接受标量或 [T]） |
| `terminated` / `truncated` | (T,) bool | |
| `step` | (T,) int64 | 可选；缺省时 real_dataset.py 用 0..T-1 |
| `privileged_state` | (T, K) float32 | peg 位姿(7)、hole 位姿(7)、插入深度(m)、xy 误差(m)、接触力等（K 与字段名在 meta 中列表化） |

（K 与字段名、以及任务源码中特权量/成功判据的确切 API，需在服务器上核对后固定；本机无 isaaclab，不臆造字段。）

> `privileged_state` 在 `models/real_dataset.py` 中只做 shape/finite 校验、**永不**由 `__getitem__` 返回（特权量禁止作为模型输入）；因此它只能用于离线诊断，proprio 绝不能从它派生。

### 6.3.1 proprio 30-D 契约（Agent 4 部署适配器对齐）

`proprio` 必须严格按下列顺序拼接为 **(T, 30)**；训练与部署共用同一顺序，**不得重排、不得增删维**：

| 切片 | 维度 | 字段 | 来源（均为可观测） |
|---|---|---|---|
| `proprio[:, 0:7]` | 7 | `joint_pos` | 机器人关节位置（articulation state） |
| `proprio[:, 7:14]` | 7 | `joint_vel` | 机器人关节速度 |
| `proprio[:, 14:18]` | 4 | `fingertip_quat` | 指尖姿态四元数（从 policy obs 的 fingertip_quat 段取；wxyz/xyzw 与切片位置以 env 源码为准，并写入 meta `obs_layout`） |
| `proprio[:, 18:21]` | 3 | `ee_linvel` | 末端线速度（policy obs 的 ee_linvel 段） |
| `proprio[:, 21:24]` | 3 | `ee_angvel` | 末端角速度（policy obs 的 ee_angvel 段） |
| `proprio[:, 24:30]` | 6 | `prev_actions` | **官方 env 的 EMA 平滑 prev_actions（policy obs[13:19]）**，非 raw action 移位 |

合计 7+7+4+3+3+6 = **30**。

**参考实现（服务器侧代码，本机只读核对）**：`models/isaac_deploy.py` 的 `PROPRIO_LAYOUT` 与本表逐项一致；`build_proprio_from_isaac(policy_obs, joint_pos, joint_vel)` 的切片为 `obs[:, 3:7]`(fingertip_quat)、`obs[:, 7:10]`(ee_linvel)、`obs[:, 10:13]`(ee_angvel)、`obs[:, 13:19]`(prev_actions，env EMA factor=0.2，见 `OFFICIAL_ACTION_CONTRACT`)，并显式不读 `obs[:, 0:3]`。`docs/DATA_CONTRACT.md` 已由 Agent 3 提供，且与本节 30-D 布局一致；本节即该 30-D 布局在本审计文档中的镜像。

**数据集侧已同步（Agent 3/4 最终状态）**：`models/real_dataset.py` 的 canonical 顺序已更新为 **30-D**——`[joint_pos(7), joint_vel(7), fingertip_quat(4), ee_linvel(3), ee_angvel(3), prev_action(6)]`，派生宽度 14/18/21/24/30；`fingertip_quat` 现在是显式支持的分组。采集可写显式 `proprio` [T, 30]（loader 原样保留列顺序），也可使用完整分组路径；train_real.py 会拒绝非 30-D，防止与部署侧错位。原 26-D 方案已废弃，不再并存。

- **必须排除（特权）**：`fingertip_pos_rel_fixed`（即 policy obs[0:3]）是**真值相对位姿**，属特权信息；**不得**进入 proprio，也不得作为任何部署输入，只允许出现在 `privileged_state`。
- **禁止切片替代**：不得用 `proprio = obs_policy[:, 0:19]` 之类的直接切片——前 3 维会混入特权量，且顺序与部署侧不一致。
- **prev_actions 语义**：必须取 env 侧 `prev_actions` 的 EMA 平滑量（policy obs[13:19]），与部署时策略看到的历史动作一致；**不得**用 `action[t-1]` 一类移位拼接冒充（数值分布不同，会造成训练/部署偏移）。实现时须在服务器源码确认 obs[13:19] 与 EMA 系数，并在 meta 记录 `prev_actions_source` 与 EMA 参数。
- **自检**：`proprio.shape == (T, 30)`；`proprio[:, 24:30]` 与 `obs_policy[:, 13:19]` 逐元素相等（同一 env 状态抽取时）；`proprio[:, 0:7]`/`[7:14]` 与 `joint_pos`/`joint_vel` 数组一致。
- **obs_policy 仍完整保存**（T,19）用于诊断与索引核对；但 proprio 必须按本表字段显式组装，不得依赖 obs 切片顺序。

### 6.4 success 标签来源（唯一权威）

- **逐步**：`info["logs_rew_curr_success"]`（M3.1 报告 §2 已确认为当前步成功标志）→ `arrays.npz` 的 `success` [T]（key 名与 `models/real_dataset.py` 一致，接受 bool 或 0/1）。
- **episode 级**：按官方判据（插入深度 ≥ 阈值且保持 N 步 / 任务终止时的 success 条件）计算，写入 `meta.json → success`（bool；这是 `models/real_dataset.py` **唯一**认可的 episode 标签键，`episode_success` 只能作别名补充，不能替代）；**不得**用逐步标志的 OR 代替（当前 `m3_1_eval.py` 的 OR 只可作为临时代理并显式标注）。
- `meta.json` 必含（**前两项是 `models/real_dataset.py` 的硬需求**）：`success`（bool，episode 级权威标签——loader 只认这个键，逐步标志不能替代）、`instruction_id`（非负整数；缺失时 loader 用 fallback 并警告）、`task_id`、`policy_kind`（专家 vs debug）、`ckpt`、`seed`、`steps`、`action_dim`、`image_size`、`jpeg_quality`、`camera_name`、`reward_sum`、`termination_reason`、`obs_layout`、`prev_actions_source`。

### 6.5 相机注入与时间同步（当前完全缺失，必须实现）

1. 在 scene cfg 中注入 TiledCamera（形态：`TiledCameraCfg`，固定工作区视角），`width=height=256`，`data_types=["rgb"]`，`update_period=0`（每步更新），`prim_path` 与视角在 meta 记录。
2. 每步顺序固定：`action` → `env.step` → 读取 `cam.data.output["rgb"]` → 与同一步的 `sim_step` 绑定 → 写 JPEG（去 alpha，确认 uint8 RGB）。
3. 若取图与 step 不同步（渲染滞后一帧），必须在 meta 记录 `frame_offset` 并做自检：相邻帧差分非零、且首帧对应 reset 后状态。
4. 记录相机内参/外参快照（可选但推荐），便于后续与世界模型/重投影一致。

> 上述 TiledCamera 字段名以服务器 Isaac Lab 3.0 源码为准（本机无法 import 验证）；实现后须用 1 episode 冒烟验证 `output["rgb"]` 的通道顺序与 shape，不得凭文档假设。

### 6.6 episode 重置边界（硬性）

- 每个 episode 独立 `env.reset()`，并**保存 reset 后的第一帧**（frame_000000）与对应 step（`sim_step=0`）。
- 终止/截断步的帧与数组都保留（含终止帧），保存完成后才 reset；**不得**把下一 episode 的首帧写进上一 episode。
- 每条 episode 的 `frame_index` 从 0 连续编号；数组长度必须等于帧数，否则该 episode 标记无效并重采。

### 6.7 规模与预算（估算，非实测）

- 单帧 256×256 JPEG q95 ≈ 15–35 KB（场景相关）；每 episode 200 步 ≈ 3–7 MB。
- 5 episode 校验集 ≈ 15–35 MB；500 episode 全量 ≈ 1.5–3.5 GB（需在服务器确认实际值后再定）。
- 本机可用 35 GB，服务器 M3.1 记录 41 GB —— 全量落地前先确认存放位置。

### 6.8 验收检查（机器可跑）

    # 在服务器采集目录执行；全部通过才算"目标数据"
    import glob, json, numpy as np
    from PIL import Image
    for ep in sorted(glob.glob("ep_*")):
        z = np.load(f"{ep}/arrays.npz"); m = json.load(open(f"{ep}/meta.json"))
        n = len(z["sim_step"])
        assert n == len(z["frame_index"]) == len(z["action"]) == len(z["success"]) == len(z["obs_policy"])
        assert z["sim_time_s"].shape == (n,) and np.isfinite(z["sim_time_s"]).all()
        assert z["action"].shape == (n, 6)
        assert m["image_size"] >= 256 and m["jpeg_quality"] >= 90
        assert isinstance(m["success"], bool) and isinstance(m["instruction_id"], int) and m["instruction_id"] >= 0
        assert set(m) >= {"success","instruction_id","task_id","steps","image_size","jpeg_quality","camera_name"}
        frames = sorted(glob.glob(f"{ep}/rgb/*.jpg"))          # 帧目录必须是 rgb/
        assert len(frames) == n, (ep, len(frames), n)
        for f in frames:
            with Image.open(f) as im:
                assert im.size[0] >= 256 and im.size[1] >= 256 and im.mode == "RGB"
        assert z["privileged_state"].shape[0] == n
        assert z["proprio"].shape == (n, 30), (ep, z["proprio"].shape)   # 30-D，Agent 4 部署契约
        assert np.allclose(z["proprio"][:, 24:30], z["obs_policy"][:, 13:19]), (ep, "prev_actions 必须是官方 EMA prev_actions")
        print(ep, "OK", n, "steps")

    # 加载器级验收（最终检验，在服务器 models/ 目录旁执行）
    from real_dataset import RealTrajectoryDataset
    ds = RealTrajectoryDataset("<out>", "train", image_size=256, require_images=True)
    assert ds.proprio_dim == 30, ds.proprio_dim

### 6.9 明确禁止项

1. 禁止把 64×64（或任何 <256）图像写入数据集；64 仅允许作为模型内部输入尺寸。
2. 禁止用 `precision_assembly` 真机 RGB、MuJoCo 160×160 帧、厂商 HDF5 冒充 Isaac Lab 目标数据。
3. 禁止把零动作/非专家轨迹标记为「专家」；`policy_kind` 必须如实写入。
4. 禁止用逐步 success 的 OR 直接报「成功率」；必须按 §6.4 判据。
5. 禁止墙钟时间作为同步主键；必须用 `sim_step`。
6. 禁止把 `fingertip_pos_rel_fixed`（policy obs[0:3]，真值相对位姿）写入 proprio 或任何部署输入；它只能出现在 `privileged_state`。
7. 禁止用移位 raw action 冒充 `prev_actions`；必须用官方 env 的 EMA 平滑 prev_actions（policy obs[13:19]）。
8. 禁止帧目录写成 `frames/`（loader 只认 `rgb/`）；禁止同一 episode 同时提供 rgb/ 文件与 npz `images` 两种图像源。
9. 禁止重排/增删 proprio 维度：必须 (T, 30) 且顺序与 §6.3.1 完全一致。
10. 禁止用 26-D（缺 fingertip_quat）的 proprio 冒充 30-D 部署契约；也禁止用 `fingertip_pos_rel_fixed` 补齐维度。

---

## 7. 与训练侧契约的对齐（现状说明）

- `models/vision_policy.py`：`image_size` 可配置，要求为 16 的倍数（64/128/256 均可），**拒绝**其他尺寸而非静默缩放（L50–51、L72–77）→ 256×256 数据集可直接喂入；若必须 64×64，训练侧 resize，不属于数据集存储。
- `models/train_il.py`：smoke 用 `torch.randn(8,3,64,64)` **合成**数据，仅验证前反向；`models/smoke_metrics.json` 的 `image_size=64` 属 smoke 配置，**不是数据集分辨率**。
- `models/vision_policy.py` 的 `proprio_dim` 默认 8、`models/train_il.py` 的 `--proprio-dim` 默认 8：数据集契约要求 **30-D proprio（§6.3.1）**，训练配置须显式设 `proprio_dim=30`（纯配置参数，无需改模型文件，本次亦未改）；smoke 仍可用 8，但不得用于真实数据训练。
- 结论：训练侧无需改模型即可接受 256×256 + 30-D proprio（配置即可）；数据侧当前没有任何真实视觉数据可供其训练。

---

## 8. 状态

| 项 | 状态 |
|---|---|
| 目标 RGB 专家 episode（本地） | **0**（blocked） |
| 目标 RGB 帧（本地） | **0**（blocked） |
| 采集脚本可用性 | 无相机/无图像/无同步/无标签 → 不可用 |
| 本机执行能力 | 不可执行（无 GPU/无 Isaac/无 SSH 目标） |
| 本文档 | 审计 + 契约完成；未产生任何数据伪造 |

**下一步（需 GPU 服务器或用户批准本机装 Isaac 环境）**：按 §6 改造 collector 并跑 1 episode 冒烟 → §6.8 验收 → 5 episode 校验 → 全量。

---

## 9. 审计复现命令（本机只读，已验证可跑）

    # 环境
    nvidia-smi; python3 -c "import torch"; ls ~/IsaacLab 2>/dev/null
    # 候选数据规模
    find precision_assembly zerith_h1_mujoco \( -name '*.jpg' -o -name '*.png' \) | wc -l
    python3 - <<'PY'
    from PIL import Image; import glob
    print(Image.open(glob.glob("zerith_h1_mujoco/logs/m2_2_1/episodes/L0_chamfer_s00/frames/*.jpg")[0]).size)  # (160,160)
    print(Image.open(glob.glob("precision_assembly/datasets/raw/episode_000001/rgb/*.png")[0]).size)      # (640,480)
    PY
    # 脚本中是否存在取图逻辑
    grep -n "image\|jpg\|camera\|success\|sim_time" adaptive_vla_assembly/scripts/m3_1_collect.py
