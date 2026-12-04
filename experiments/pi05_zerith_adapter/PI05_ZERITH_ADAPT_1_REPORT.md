# PI05-ZERITH-ADAPT-1 报告：存储准备、完整数据集构建、pi05_base 下载

工作目录（服务器）：`~/experiments/pi05_zerith_workspace/`
本地副本：`/srv/drone/Desktop/零次方/adaptive_vla_assembly/experiments/pi05_zerith_adapter/`（脚本与结果）与本文件
前置：PI0.5-BOOTSTRAP（`4c5c59f`）、PI05-ZERITH-ADAPT-0（`ee37dae`）

---

## 1. 实际使用的存储位置

### 1.1 审计结论（`results/storage_audit.json`）

`df -hT` / `findmnt` / `lsblk` 三条命令都执行了：

| 挂载点 | 类型 | 大小 | 可用 | 说明 |
|---|---|---|---|---|
| **`/`** | ext4 (`/dev/nvme0n1p2`) | 3.6 T | 审计时 **762 MB** | 唯一真实文件系统 |
| `/boot/efi` | vfat | 511 M | 505 M | 启动分区 |
| `/dev/shm` | tmpfs（内存） | 125 G | 117 G | 唯一 ≥25 GB 的空间，但**易失** |
| `/run`, `/run/lock`, `/run/user/*` | tmpfs | 25 G / 5 M / 25 G×5 | — | 其他用户会话，不属于本任务 |

- `lsblk`：**只有一个块设备 `nvme0n1`**（p1 `/boot/efi` + p2 `/`），无未挂载分区；其余 20 个 loop 均为只读 squashfs snap 包。
- `findmnt`：无 NFS / CIFS / 独立数据盘；4 个 overlay 属于 `/var/lib/docker`（root）。
- **结论：不存在可用的持久化 ≥25 GB 位置。** 我没有删除任何东西、没有清理缓存、没有动分区、没有用 sudo。

### 1.2 空间从哪里来（经用户明确授权，只删一项）

用户指示删除 `~/miniconda3`。删除前做了安全检查并留了清单：

| 检查项 | 结果 |
|---|---|
| 字面路径 `/miniconda3` | 不存在（用户指的是 `~/miniconda3`） |
| 是否有进程在用它 | **没有任何进程**（无 exe/cwd 指向它；`ps` 无匹配） |
| 项目是否依赖它 | 无（本项目统一用 `~/IsaacLab/env_isaaclab/bin/python` 与 `/dev/shm/pi05_venv`） |
| 唯一残留引用 | `~/.bashrc` 里有旧的 conda init 块（删除后新开 shell 会提示该路径不存在，需要用户自行清掉那几行；我未改动 `.bashrc`） |

删除清单（`results/deleted_miniconda3_manifest.json`，**这是不可逆操作，此处留档**）：

| conda 环境 | 大小 |
|---|---|
| lingbotvla | 8.92 GB |
| vlm | 9.20 GB |
| robotwin | 8.74 GB |
| flux2 | 8.23 GB |
| vllm | 8.04 GB |
| isaaclab310 | 6.82 GB |
| modelscope-download | 0.28 GB |
| comfyui-h3 | 0.21 GB |
| **合计（含 base/包缓存）** | **51.4 GB** |

删除前可用 **753 MB** → 删除后可用 **54 GB**。除此之外没有删除任何文件。

### 1.3 最终采用的位置

```
~/experiments/pi05_zerith_workspace/        <- 新增，全部在 / (ext4, 持久化)
  checkpoints/      pi05_base 权重（官方 GCS 下载，逐文件 MD5 校验）
  datasets/         LeRobot 数据集（79 集）
  cache/            （预留）
  logs/             转换、归一化、下载、校验日志
  results/          各类 JSON 结果与清单
```

现有 `pi05_droid` 权重**保持原位未动**：`~/experiments/pi05_bootstrap/model_cache/openpi-assets/checkpoints/pi05_droid`（12 GB）。

---

## 2. 磁盘使用变化

| 时刻 | 可用空间 | 事件 |
|---|---|---|
| 本阶段开始 | **762 MB** | 审计时，`/` 已 100% |
| 删除 `~/miniconda3` 后 | **54 GB** | +51.4 GB |
| 建 workspace + 转换 79 集（2.2 GB） | 51 GB | −2.2 GB |
| 下载 pi05_base 进行中 | 见第 5 节 | −11.6 GB（预计结束时约 39 GB） |

---

## 3. 完整数据集转换结果（Task 3）

用已验证的 `experiments/pi05_zerith_adapter/\` 管线，新增 `--from-splits` 参数按 `results/splits.json` 精确选取：

命令（一条）：
```bash
/dev/shm/pi05_venv/bin/python scripts/convert_m3_11_to_lerobot.py \
  --from-splits results/splits.json \
  --repo-id zerith/m3_11_0_peg_in_hole_full \
  --root ~/experiments/pi05_zerith_workspace/datasets --overwrite
```

| 项 | 结果 |
|---|---|
| 转换集数 | **79 / 79**（全部成功集） |
| 总帧数 | **11,771**（79 × 149，每集长度一致） |
| 磁盘占用 | **2.2 GB**（27.9 MB/集） |
| 数据格式 | LeRobot v2（`use_videos=False`：图像字节存于 parquet） |
| 每集长度 | 149 帧 @ 15 fps |
| prompt | `insert the peg into the hole`（唯一 task） |
| **原始 episode ID** | 保留：`lerobot_episode_index → source_episode`（如 0→ep_000） |
| **train/val/test 划分** | 保留：源索引里每集带 `split` 字段 |
| **block A/B** | 保留：A 40 集 / B 39 集（每集记录 `block`） |
| **倾角带** | 保留：12 带全在（0–7 带各 2–10 集，8–11 带各 2–4 集） |
| 相机映射 | 不变：`cam_a→base_0_rgb`、`cam_b→left_wrist_0_rgb`、第三槽补零 mask=False |
| 30-D state | 不变：与源 `arrays.npz:proprio` 逐位相等 |
| 6-D action | 不变：`action_policy`（专家策略输出，未过 EMA），与源逐位相等 |
| 溯源 | 每集记录 `arrays_sha256` + 首帧 JPEG `sha256` + seed/band/tilt/offset |

**原始数据未修改**：`data/m3_11_0` 只读访问（已用 mtime 与哈希复核，见第 6 节）。

### 3.1 归一化统计（只用训练集）

| 项 | 值 |
|---|---|
| 参与计算的集 | **train 32 集**（val/test/失败集被明确排除，脚本会打印被排除清单） |
| 帧数 | 4,768 |
| 计算方式 | 官方 `openpi.shared.normalize.RunningStats`（mean/std/q01/q99） |
| 输出 | `workspace/assets/pi05_zerith/zerith_m3_11_0/norm_stats.json` |
| action q01 | [-1.0, -1.0, -1.0, -1.0, **-0.42**, -1.0] |
| action q99 | [1.0, 1.0, **-0.637**, 1.0, 1.0, 1.0] |

两点值得注意（都是数据属性，不是 bug）：`pos_z` 的 q99 = −0.637，说明专家**始终下压**；`rot_pitch`（失效维）q01 = −0.42。DROID 的 8 维统计量自始至终未被使用。

### 3.2 全量校验（`scripts/validate_dataset.py`，19/19 PASS）

| 检查 | 结果 |
|---|---|
| 数据集可打开 | ✅ episodes=79, frames=11771, fps=15 |
| 帧数与源一致 | ✅ 11,771 = 11,771 |
| state / action 维度 | ✅ 30 / 6 |
| 图像尺寸 | ✅ (3,384,384) float32 ×2 |
| **图像与源 JPEG 逐像素一致** | ✅ max abs diff **0.0** |
| state 与源 proprio | ✅ 0.0 |
| action 与源 action_policy | ✅ 0.0（与 action_ema 差 1.0） |
| episode 边界 | ✅ 79 段全为 149，index 正确 |
| prompt | ✅ 正确 |
| action chunk | ✅ (15,6)，末帧 14 pad |
| 官方变换链 | ✅ state (32,) / actions (15,32) / 三图像 (224,224,3) / mask 正确 |
| padding 为零 | ✅ |
| **官方 DataLoader** | ✅ state `[32,32]`、images `[32,224,224,3]`、actions `[32,15,32]` |
| **真实 π0.5 推理** | ✅ `(15,6)`、无 NaN/Inf、范围 [−0.934, +0.330] |

---

## 4. train / val / test 数量

| 划分 | 集数 | 帧数 | block | 说明 |
|---|---|---|---|---|
| **train** | **32** | 4,768 | A | 成功集；归一化统计只来自这里 |
| **val** | **8** | 1,192 | A | 按倾角带交错抽取（覆盖带 0/1/2/3/5/6/7/9） |
| **test（held-out）** | **39** | 5,811 | **B** | 独立种子块，模型选择时不可见 |
| 合计 | 79 | 11,771 | A40+B39 | |
| 排除（失败集） | 41 | — | A20+B21 | 保留在 `splits.json` 清单，未删除、未混入第一轮 BC |

重叠检查：`train∩val = train∩test = val∩test = 0`（单元是集，帧不可能跨划分）。

---

## 5. pi05_base 权重校验与加载（Task 4 / Task 1）

### 5.1 下载与完整性

机制与 Bootstrap 完全一致（`fetch_checkpoint_robust.py`：每块先落临时文件校验长度再按下标写入，逐块标记可续传），
目标是 `workspace/checkpoints`，**`pi05_droid` 的缓存未被触碰**。

| 项 | 值 |
|---|---|
| 对象数 / 总字节 | **29 个 / 11.59 GB**（磁盘占用 12 GB） |
| 校验 | **23 个对象 MD5 == ETag**；**6 个对象 CRC32C == 官方元数据**（见下） |
| 结果 | **29/29 通过** |

**6 个"校验失败"其实是校验方法的问题，不是数据问题**：pi05_base 中 6 个最大的对象是 **CSEK/KMS 加密对象**，
GCS 对它们 **不提供 md5Hash**，ETag 是 base64（如 `CNP+nPveyY8DEAE=`）而非 MD5 十六进制。改用官方元数据里的
`crc32c` 后：

| 对象 | crc32c 本地/官方 | size 本地/官方 |
|---|---|---|
| 0832cad6… | `4YAIHA==` / `4YAIHA==` | 2240590484 / 2240590484 |
| 7bc9d329… | `R6AiOQ==` / `R6AiOQ==` | 2240315383 / 2240315383 |
| 8c5d7070… | `gQSvJQ==` / `gQSvJQ==` | 3077149148 / 3077149148 |
| b4349aaa… | `FlwBrA==` / `FlwBrA==` | 1120156687 / 1120156687 |
| deefd3c4… | `JyiHIA==` / `JyiHIA==` | 2393670849 / 2393670849 |
| ec484cf8… | `TP2sFA==` / `TP2sFA==` | 1234292390 / 1234292390 |

另有一次独立复核：对 b4349aa… 逐 4 MB 分块下载并与磁盘内容逐字节比对，**262 块全部一致**。

### 5.2 一个真实踩到的 bug（务必记录）

第一次加载 pi05_base 时 orbax 直接抛 `JSONDecodeError: Expecting value: line 1 column 1`。
原因**不是权重坏了**，而是我把下载器的**分块完成标记**（`process_0.c0.done`，内容 "ok"）写在了
`params/array_metadatas/` 目录里——orbax 会把该目录下**每个文件**当 JSON 元数据读取。
把 2,990 个 `.done` 标记移出 checkpoint 目录（移到 `results/chunk_markers/`）后立即加载成功。
**没有修改任何 checkpoint 数据文件**；这是下载器"把簿记文件写进数据目录"的设计缺陷，已在报告中如实记录。

### 5.3 加载结果（官方 `restore_params`，未复制/未覆盖/未修改权重）

| 项 | 值 |
|---|---|
| checkpoint | `workspace/checkpoints/openpi-assets/checkpoints/pi05_base` |
| 加载方式 | `policy_config.create_trained_policy(zerith_cfg, ckpt, norm_stats=<ZERITH stats>)` → 内部 `_model.restore_params(ckpt/"params", dtype=bfloat16)` |
| 加载耗时（热） | **5.06 s** |
| 张量数 / 参数量 / dtype | **51 / 3,353,433,872 / 全部 bfloat16** |
| 模型结构 | `Pi0Config(pi05=True, action_dim=32, action_horizon=15)`，PaliGemma gemma_2b + action expert gemma_300m |
| 归一化 | **ZERITH 训练集**统计（train 32 集 / 4,768 帧），DROID stats 未使用 |
| 首次推理 | 7.86 s（含 JIT 编译） |
| 稳定推理 | **0.053 s / 次（官方 `infer_ms` ≈ 35 ms）** |
| 显存 | 加载后 **9423 MiB**，推理中 **9497 MiB，利用率 79%**（仅 GPU 0） |
| 输出 | `(15, 6)`，无 NaN/Inf，范围 [−1.031, +1.238] |

---

## 6. pi05_base 与 pi05_droid 的对比（Task 2）

**控制变量**：同一批 8 个真实 ZERITH 观测（跨 train/val/test、跨倾角带）、**同一 ZERITH normalization stats**、
同一输入变换链、同一 prompt、**同一 flow-matching 噪声**（`infer(obs, noise=noise_i)`，种子固定为 12345+i）、
同一 `num_steps=10`、同一 `CUDA_VISIBLE_DEVICES=0`。每个模型单独一个进程，避免显存互相污染。

### 6.1 参数树结构、形状、数据类型

| 项 | pi05_base | pi05_droid | 结论 |
|---|---|---|---|
| 张量数 | 51 | 51 | 相同 |
| 张量名集合 | — | — | **完全一致**（无名只在一边的张量） |
| 形状不一致 | — | — | **0 个** |
| 参数量 | 3,353,433,872 | 3,353,433,872 | **相同** |
| dtype | bfloat16 | bfloat16 | 相同 |
| `_METADATA` / `_sharding` 文件 | — | — | **逐字节相同**（sha256 一致） |

→ **两者是同一架构**，可互相加载；差别只在数值。

### 6.2 PaliGemma 与 Action Expert 两部分的参数差异

相对 L2 差异 `‖θ_base − θ_droid‖ / ‖θ_base‖`：

| 模块 | 张量数 | 有变化的张量 | 数值个数 | **相对 L2 差异** | 平均绝对差 | 单张量最大相对差 |
|---|---|---|---|---|---|---|
| PaliGemma（视觉-语言主干） | 43 | **43 / 43** | 3,351,268,080 | **0.4428** | 0.0366 | 1.44 |
| Action Expert（动作专家） | 8 | **8 / 8** | 2,165,792 | **0.5339** | 0.0193 | **19.13** |

读法：**两块都被大改**（不是"只改了动作头"）；动作专家的相对差异更大（0.534 > 0.443），单张量最大相对差
19.1 说明个别动作专家张量的变化极剧烈。所以这不是"同一个模型微调了一点点"，而是两个明显不同的模型。

### 6.3 相同输入下的动作输出差异

| 项 | 值 |
|---|---|
| 全输出 RMSE（base vs droid，归一化单位） | **0.8221** |
| 首步 RMSE | **0.8707** |
| 首步数值相关系数 | **0.0975** |
| 逐维 RMSE | [1.1785, 0.8119, 0.1810, 0.8757, 0.5710, 0.9388] |
| 逐观测 RMSE | [0.9024, 0.5575, 0.7969, 0.8255, 1.2804, 0.5712, 0.8165, 0.5771] |

相关系数 0.098 ≈ 不相关：在**完全相同的输入和噪声**下，两个模型给出的是基本无关的动作。

### 6.4 输出幅度、时序平滑性、异常值

| 指标 | pi05_base | pi05_droid |
|---|---|---|
| 输出范围 | [−1.031, +1.238] | **[−1.410, +1.555]** |
| 均值 / 标准差 | −0.188 / 0.583 | −0.062 / 0.621 |
| 逐维均值 | [−0.214, −0.227, **−0.777**, −0.251, 0.211, 0.127] | [0.313, −0.039, **−0.883**, 0.064, 0.466, −0.296] |
| **段内相邻步平均 \|Δ\|** | **0.0104** | **0.0614**（≈6 倍） |
| **段内相邻步最大 \|Δ\|** | **0.0593** | **1.9109**（obs0, 维0, 第 13→14 步） |
| \|a\|>1 的个数（共 720） | 49（6.8%） | 82（**11.4%**） |
| **\|a\|>1.5 的个数** | **0** | **2**（1.507 @ obs4, 1.554 @ obs7） |
| 落在训练集 [q01,q99] 之外的比例 | **8.19%** | **11.39%** |

两者在 z 维（维 2）上都强烈下压（−0.78 / −0.88），与训练数据的 q99 = −0.637 一致——这是唯一两模型都"学到"的
ZERITH 特征（来自归一化统计，不是权重）。

### 6.5 与专家动作的距离（诊断，不是能力评价）

在同一帧上与记录的专家动作比较（归一化单位，首步）：

| 项 | pi05_base | pi05_droid |
|---|---|---|
| 平均首步 RMSE（8 个观测） | **0.6944** | 0.7599 |
| droid 相对 base | — | +9.4% |
| **base 更接近的观测数** | **4 / 8** | 4 / 8 |

**这是掷硬币**：平均值的 9% 差异由少数观测驱动，逐观测看两模型各赢一半。**8 个观测没有功效**去区分它们，
所以我不把这一项作为选择依据。

### 6.6 推理时间与显存

| 项 | pi05_base | pi05_droid |
|---|---|---|
| 加载（热） | 5.06 s | 5.00 s |
| 首次调用（含编译） | 7.86 s | 8.14 s |
| 稳定调用 | **0.0530 s** | **0.0523 s** |
| 官方 `infer_ms` | ≈ 35 ms | 35.34 ms |
| 加载后显存 | 9423 MiB | 9423 MiB |
| 推理中显存 / 利用率 | 9497 MiB / 79% | 9499 MiB / 59% |

**性能与显存不可区分**（差 < 2%）。

### 6.7 结论：证据支持的选择

**证据是**：

1. 架构与加载路径**完全相同**（51 张量、同形状同 dtype、同参数量），因此**任选其一都能直接开训**；
   ZERITH 的归一化统计在两处都必须是我们自己算的（DROID 的 8 维统计对 ZERITH 无意义，已实测两个 checkpoint
   自带的 droid stats 也不相同）。
2. 两个权重**数值上差异巨大**（主干相对 L2 0.44、动作专家 0.53），在同一输入同一噪声下输出**几乎不相关**
   （r = 0.098）。所以这是"两个不同模型的二选一"，不是"同模型的小扰动"。
3. 在"是否稳稳地落在 ZERITH 动作分布内"这件事上，**pi05_base 一致更好**：段内更平滑（0.010 vs 0.061，最大跳变
   0.059 vs 1.911）、没有超出 ±1.5 的值（0 vs 2）、离训练分位区间更远的值更少（8.2% vs 11.4%）。
4. 而"谁更像专家"这件事上**没有证据**（4/8 掷硬币，n=8 无功效）。
5. 两者速度与显存不可区分。

**因此**：**以 `pi05_base` 作为首选初始化**，理由是官方多具身基座 + 在 ZERITH 观测上更少病态产物；
但这只是"先验 + 弱证据"的选择，**不是被证明更优**。ZERITH 的动作是世界系增量、无夹爪，与 DROID 的
8 维关节速度+夹爪不同，droid 的动作专家被特化到了后者，这是先验层面的不利因素。

**什么会改变这个结论**（下一阶段必须先验的判据）：
- 用 train 32 集做**同样步数**的 LoRA/短程全参微调，用 **val 8 集**做模型选择，**test 39 集只看一次**；
- 若 droid 初始化的 val 曲线明显更好（例如同等步数下 val 动作 L1 误差低 ≥10% 且稳定），则以实测为准改用 droid；
- 若两者在 val 上不可区分，则取 base（更少病态输出、无 DROID 动作空间偏置）。

**明确不能声称**：以上任何数字都不代表模型具备 ZERITH 任务能力。两个模型都从未见过 ZERITH 数据，
输出与专家动作的距离（0.69–0.76 归一化单位）远大于训练数据内部的散布，z 维下压是归一化统计带来的先验而非习得。
"输出不同"本身也**不构成**优劣证据。

---

## 7. 后续训练所需资源评估

### 7.1 磁盘

| 项 | 当前 | 训练时 | 说明 |
|---|---|---|---|
| 数据集（79 集） | **2.2 GB** | 2.2 GB | 只读 |
| pi05_base / pi05_droid | **11.6 GB / 12 GB** | 各 11.6–12 GB | 只读（两个都在盘上） |
| 微调 checkpoint | — | 全参每个 **~7 GB**（3.35B×bf16）；LoRA ~0.1–0.5 GB | 官方默认每 1000 步存一次并自动删旧 |
| 日志/曲线/中间件 | < 100 MB | < 1 GB | |
| **建议预留** | — | **≥ 40 GB** | 当前可用 **27 GB**（下载两个权重与数据集之后） |

**结论**：**LoRA 微调完全宽裕**；**全参微调**在 27 GB 上可行但必须严格限制 checkpoint 保留数（否则 4 个 checkpoint
就会写满）。若要放开 checkpoint 保留，需要再腾出 ≥30 GB。

### 7.2 GPU

| 项 | 实测 / 评估 |
|---|---|
| 可用卡 | **仅 GPU 0**（97 GB，推理时 ~9.5 GB，利用率 79%）；GPU 1 被他人长期占用 78.8 GB，**本阶段全程未使用** |
| 推理显存 | 9423 MiB 加载后 / 9497 MiB 推理中 |
| 训练显存（估） | 全参 + batch 32 需 ~60–80 GB；单卡 97 GB 可行但余量小 → **建议 LoRA 或减小 batch + 梯度检查点** |
| 数据加载 | 11,771 帧，CPU 侧 `num_workers=2–8` 足够，无 I/O 瓶颈 |

**结论**：在 GPU 0 上 **LoRA（或冻结主干、只训动作专家）是首选**；全参微调需要小 batch，且要先与 GPU 1 的使用者协调。

### 7.3 时间

单卡上 30k 步全参微调属"数天"量级，LoRA 会快数倍。本阶段不做承诺；下一阶段先跑一次短程吞吐基准（几百步）再定步数预算。

---

## 8. 严格未做的事

- 没有启动训练、没有微调、没有修改任何权重；两个 checkpoint 只被读取（`restore_params` 只读）。
- 没有执行任何机器人动作、没有连接真机、没有改动 ZERITH-H1 控制接口。
- 没有修改 PPO / VLA-BC checkpoint、M3.8–M3.12 数据与报告、Isaac Lab 环境、OpenPI 源码。
- 除用户明确授权的 `~/miniconda3` 外**未删除任何文件**；删除清单留档于 `results/deleted_miniconda3_manifest.json`。
- 没有占用 GPU 1；没有 push（只做本地 commit）。

## 9. 交付物

```
~/experiments/pi05_zerith_workspace/          (ext4, 持久化)
  checkpoints/openpi-assets/checkpoints/pi05_base/   29 个对象，MD5+CRC32C 全通过
  datasets/zerith/m3_11_0_peg_in_hole_full/          79 集 / 11,771 帧 / 2.2 GB
  datasets/zerith/..._source_index.json              每集来源、划分、block/band、SHA-256
  assets/pi05_zerith/zerith_m3_11_0/norm_stats.json  train 32 集算出的统计量
  logs/{convert_full,norm_stats_full,download_pi05_base,repair,validate_full_dataset,cmp_base,cmp_droid,cmp_merge}.log
  results/{download_pi05_base_summary,validate_full_dataset,norm_stats_full_report,
           cmp_base,cmp_droid,init_comparison,expert_agreement_paired,workspace_manifest_summary}.json
  results/chunk_markers/                             2,990 个下载标记（移出 checkpoint 目录）
  SHA256SUMS.txt                                     数据集 + 权重 + 结果的完整哈希清单
PI05_ZERITH_ADAPT_1_REPORT.md                        本文件
experiments/pi05_zerith_adapter/scripts/{compare_inits,fetch_checkpoint_robust,repair_checkpoint}.py
experiments/pi05_zerith_adapter/results/{storage_audit,deleted_miniconda3_manifest}.json
```
