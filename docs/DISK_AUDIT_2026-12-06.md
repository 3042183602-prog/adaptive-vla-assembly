# 磁盘占用审计（2026-12-06）

目的：在推进 T2.0 Stage 0（多环境/多档间隙数据采集）前，查清"磁盘只剩 14 GB"到底是谁占的，
哪些能安全回收，哪些必须保留。**本文只做测量与分类，未删除任何文件。**

## 0. 结论先行

1. **14 GB 的紧张不是本项目造成的。**
   本项目相关、且属于"研究产物"的一共约 **15.7 GB**：
   `experiments/pi05_belief_adapt` 2.8 GB + `adaptive_vla_assembly/data` 8.9 GB + `IsaacLab/logs/rl_games/Factory` 4.0 GB。
   我账号里真正的大头是与 VLA 无关的生成式模型权重：`ComfyUI` 42 GB + `ComfyUI-MiniMaxH3` 40 GB + `models/` 45 GB = **127 GB**。
2. **3.4 TB 已用里约 3.1 TB 在其他 13 个用户的 home（以及 `/root`、`/lost+found`）里。**
   `student4` 无读权限、`sudo` 需要密码 → **不可测、不可清理、也不该由我处理**。
3. 我这个账号里**零风险可回收 ≈ 8.0 GB**（HF parquet 重复缓存 4.79 GiB + /tmp 陈旧目录 ~1.9 GB + 各类构建缓存 ~0.9 GB），
   **不需要碰任何研究数据、checkpoint、资产**。
4. 另有 **16 GB 需要你决策**才能动：PPO checkpoint 4.0 GB、`pi05_droid` 12 GB。
5. 本地机（GUI 所在）**没有压力**：`/` 有 32 GB 空闲。

## 1. 测量口径与不可测部分

| 项 | 值 | 说明 |
|---|---|---|
| 主机 | `m361-lab`（shanghai-System-Product-Name） | 研究机 |
| 文件系统 | `/dev/nvme0n1p2` → `/`，3.6 TB | 单一挂载点，无其他分区参与 |
| 已用 / 可用 | **3.4 TB / 14 GB（100%）** | `df -h` |
| inode | 8,151,155 / 244,162,560（4%） | **不是 inode 用尽**，是容量 |
| 可读账号 | 仅 `student4` | `sudo -n true` → 需要密码 |

**不可测（未测量，不猜）**：`/home/{shanghai,student1,student2,student3,student6,student8,stu1..stu5,student}`、
`/root`、`/lost+found`、`/var` 的 root-only 子目录（如 docker）。`du` 对它们返回 4 KB 并被 `sort` 排到末尾，
**不代表它们真的小**——3.4 TB 的差额就在这些地方。

可测账号之间的算术（单位 GiB，`du -x`，同一文件系统）：

```
3.4 TB 已用  =  /usr 37 + /var 13 + /opt 2.4 + /tmp 2.2 + /anythingllm 0.17 + /swapfile 2
               + /home/student4 230
               + 未测部分 ≈ 3.1 TB（其他用户 home / /root / /lost+found）
```

## 2. `/home/student4` = 230 GB 明细

| 目录 | 大小 | 内容 | 与本项目关系 |
|---|---|---|---|
| `models/` | 45 GB | Qwen3.5-35B-A3B-FP8 35 GB、Qwen3-VL-4B-Instruct 8.3 GB、DeepSeek-V4-Flash 1 GB | 无关 |
| `ComfyUI/` | 42 GB | gemma4_e4b_it_fp8 8.5 GB、HiDream-O1-Image-Dev 8×~4.5 GB 等 | 无关 |
| `ComfyUI-MiniMaxH3/` | 40 GB | 单文件 20 GB（diffusion）+ 15 GB（text encoder） | 无关 |
| `IsaacLab/` | 35 GB | `env_isaaclab` 30 GB（Isaac Sim venv，必需）；`logs` 4.0 GB；repo 0.6 GB | **必需** |
| `experiments/` | 32 GB | `pi05_zerith_workspace` 17 GB、`pi05_bootstrap` 12 GB、`pi05_belief_adapt` 2.8 GB | **必需** |
| `microduck_rl/` | 11 GB | 独立 RL 环境 | 无关 |
| `.cache/` | 11 GB | `huggingface/datasets/parquet` 9.75 GB、mathlib 440 MB、vllm 237 MB、pip 109 MB | 可再生 |
| `adaptive_vla_assembly/` | 8.9 GB | 全是 `data/`：m3_2_4 3.2 GB、m3_12_1 1.8 GB、m3_11_0 1.8 GB、m3_6_1 1.6 GB | **保留**（M3.11–12 数据禁删） |
| `.elan` / `.npm` / `.vscode-server` | 2.9 / 1.0 / 0.3 GB | 工具链 | 无关 |

### 单文件 Top（≥400 MB 共 73 个）

```
20 GiB  ComfyUI-MiniMaxH3/models/diffusion_models/minimax_h3_fl2va_pruned_int8_convrot.safetensors
15 GiB  ComfyUI-MiniMaxH3/models/text_encoders/qwen3vl_32b_minimax_h3_nvfp4_awq.safetensors
8.5 GiB ComfyUI/models/text_encoders/gemma4_e4b_it_fp8_scaled.safetensors
4.7×6 GiB  ComfyUI/models/diffusion_models/HiDream-O1-Image-Dev-2604-BF16/{1,2,3,4,5,6}-of-8
2.9 GiB experiments/pi05_zerith_workspace/.../pi05_base/params/ocdbt.process_0/d/8c5d7070…
2.7 GiB experiments/pi05_bootstrap/.../pi05_droid/params/ocdbt.process_0/d/b862fdd0…
```

## 3. 零风险可回收（≈ 8.0 GB，待授权）

### 3.1 HF parquet 缓存里**字节级完全重复**的 shard —— 4.79 GiB

`~/.cache/huggingface/datasets/parquet` 共 10,471,035,843 B（9.75 GiB）。
按文件大小分组后，**同一大小出现 ≥2 次**的组共多占 13 个文件、**5,147,488,816 B = 4.79 GiB**：

```
2x 84,617,480     2x 112,395,976    2x 225,375,032    2x 226,170,840
2x 410,329,896    2x 502,606,616    2x 502,670,912    2x 508,966,568
2x 514,023,968    4x 514,311,024    2x 518,398,456
```

已用 md5 验证 4×514,311,024 那组：四个文件 **md5 全部为 `1ee13f4e47e3657a60d12bd35218e678`** → 确认是同一份数据被
以不同 hash 目录重复落盘（HF datasets 的不同配置/版本转换缓存），**不是不同数据**。
删除后 HF 可从源重新生成，代价只是下载/转换时间。

### 3.2 `/tmp` 陈旧目录 —— ≈ 1.9 GB（全部属 `student4`）

| 路径 | 大小 | 最后修改 | 判断 |
|---|---|---|---|
| `/tmp/rh-first` | 1.4 GB | 11-21 | 陈旧 |
| `/tmp/wp_pch_*` ×5 | 5×70 MB | 11-27 ~ 12-05 | 陈旧（pch 临时文件） |
| `/tmp/https` | 91 MB | 11-27 | 陈旧 |
| `/tmp/lean-shadow`, `lean-shadow2` | 82 MB | 11-21 | 陈旧 |

### 3.3 构建缓存 —— ≈ 0.9 GB

`.cache/{mathlib 440 MB, vllm 237 MB, pip 109 MB, go-build 74 MB}`、`.triton` 52 MB、`.tilelang_cache` 5 MB。

## 4. 需要决策（我不动）

| 对象 | 大小 | 为什么不能自己决定 |
|---|---|---|
| `IsaacLab/logs/rl_games/Factory/2026-11-27_19-38-27/nn` | **3.4 GB / 17 个 PPO checkpoint** | 这是 `Factory.pth`（212,885,999 B，独立 20 集评测 19/20 = 95%）所在目录，是唯一的正式 PPO 结果，删了不可复现 |
| 同上 `2026-11-27_18-51-43/nn` | 0.6 GB | 早期中断 run，可删，但需你确认 |
| `pi05_bootstrap/model_cache/.../pi05_droid` | **12 GB** | 与 `pi05_base`（12 GB，A1 基线来源，必须留）是**两个不同 checkpoint**（29 vs 187 文件，12.44 vs 12.43 GB），不是简单副本。若 BOOTSTRAP 阶段已结束可整体删除 |
| `ComfyUI` + `ComfyUI-MiniMaxH3` + `models/` | **127 GB** | 与 VLA 项目无关，是否仍在使用只有你知道 |

## 5. 本地机（GUI 所在）

| 挂载点 | 大小 | 已用 | 可用 |
|---|---|---|---|
| `/` (`/dev/nvme0n1p6`) | 125 GB | 87 GB | **32 GB** |
| `/home` (`/dev/nvme0n1p8`) | 61 GB | 54 GB | 4.7 GB |

`/home` 的 54 GB 中 `/home/newyi` 占 50 GB，与本项目无关；本项目工作区 `零次方/` 共 9.7 GB
（`precision_assembly` 7.7 GB、`zerith_h1_mujoco` 1.4 GB、`adaptive_vla_assembly` 599 MB）。
**本地不是瓶颈。**

## 6. 对下一步的实际含义

- 清掉第 3 节共 **8 GB** 后，可用空间约 22 GB。这对"再跑一轮 T2.1.4 规模的 sweep"够用，
  但**对 T2.0 Stage 0 那种"多档 × 多环境 × 多 episode"的真实数据集不算宽裕**，
  必须在开跑前先测出单 episode 的落盘体积再定规模，而不是先跑再看。
- 真正决定上限的是**别人的 3.1 TB**，我这侧无法改变它。若后续仍不够，
  只能通过第 4 节的决策项（PPO checkpoint 4 GB、`pi05_droid` 12 GB）释放。

## 7. 原始测量命令（可复现）

```bash
df -h; df -i
du -x -d1 -h /home/student4 | sort -hr
for d in /usr /var /opt /tmp /anythingllm; do du -x -sh $d; done
find /home/student4 -xdev -type f -size +400M -printf '%s	%p
' | sort -rn
find ~/.cache/huggingface/datasets/parquet -name '*.arrow' -printf '%s
' | sort -n | uniq -c
find ~/.cache/huggingface/datasets/parquet -size 514311024c -print0 | xargs -0 md5sum | awk '{print $1}' | sort | uniq -c
```

## 8. 已执行（2026-12-06，经用户明确授权）

| 操作 | 结果 |
|---|---|
| 删除 `/home/student4/ComfyUI` | 释放 **44,446,220,288 B = 41.4 GiB** |
| 删除前保全 | `output/`（3 个文件）、`user/`（3）、`input/`（1）共 **7.9 MB** 已 `cp -a` 到 `/home/student4/comfyui_removed_2026-12-06/`，并用 `diff -r` 三目录逐一比对 **全部 OK** 后才删除 |
| 删除前确认 | 8188 端口无监听（未在运行）；`models/` 42 GB 中 HiDream 33 GB + text_encoders 8.5 GB 均为可重新下载的公开权重；`custom_nodes` 2.4 MB、`.git` 86 MB 可重新 clone |

磁盘状态：`14 GB 可用 → **55 GB 可用***（99%）。`/home/student4` 230 GB → **188 GB**。

**未执行**（等待授权）：第 3 节的 8.0 GB 零风险回收、第 4 节的全部决策项（PPO checkpoint 4 GB、`pi05_droid` 12 GB、
其余 127 GB 生成式权重——其中 `ComfyUI-MiniMaxH3` 40 GB 仍在）。

## 9. 空间预算：够不够（全部实测，不外推）

### 9.1 单 episode 落盘体积（三种模态，取自已有真实数据）

| 模态 | 来源 | 实测体积/episode |
|---|---|---|
| 仅数组（proprio/action/contact，`.npz`） | `data/m3_12_1/raw/formal/*/arrays.npz` = 55,795 B | **54.5 KB** |
| 接触事件 JSONL（T2.1.4 store 格式） | `results/t2_1_4/store` 65 MB / 45 集 | **1.44 MB** |
| RGB + depth（双相机逐步） | `data/m3_12_1/raw/formal` 1,378,611,913 B / 96 集（jpg 691 MB + png 616 MB，28,608×2 文件） | **13.70 MB** |

（顺带：T2.2.2 训练集 `dataset.npz` 7,508,509 B / 17,880 transitions = **420 B/transition**。）

### 9.2 候选规模的落盘量

| 规模 | episode 数 | 仅数组 | 接触 JSONL | +RGB+depth |
|---|---|---|---|---|
| A 3 档 × 5 环境 × 10 集 | 150 | 8 MB | 0.21 GB | **2.0 GB** |
| B 5 档 × 5 环境 × 10 集 | 250 | 13 MB | 0.35 GB | **3.3 GB** |
| C 8 档 × 6 环境 × 12 集 | 576 | 31 MB | 0.81 GB | **7.7 GB** |
| D 10 档 × 10 环境 × 20 集 | 2000 | 106 MB | 2.82 GB | **26.8 GB** |

### 9.3 结论

- 当前 **55 GB 可用**：对 **B/C 规模（含 RGB+depth）有 7–16 倍余量**，对刻意放大到 2000 集的 D 也有 2 倍余量。
  → **磁盘不是 T2.0 Stage 0 的瓶颈。**
- 真正的成本约束是 **GPU 墙钟时间**，不是字节：
  T2.1.4 的 45 集（12 集/档，41 个 5 µm hold）实测 **≈11 s/集**（`store` mtime：20:04:55→20:07:06 共 12 集），
  但那是**无渲染、无策略、准静态脚本扫掠**。M3.12.1 那种双相机 149 步策略 episode 的成本**未测量**，
  **不能用前者外推后者** —— 开跑前必须实测单集墙钟。
- 风险：这台机是 **99%、14 用户共享**的盘。我们的 55 GB 随时可能被别人吃掉，
  所以"够"不等于"稳"。若要让它稳，删 `ComfyUI-MiniMaxH3`（40 GB）→ **95 GB**，即对 D 规模也有 3.5 倍余量。

### 8.1 已执行（2026-12-06 第二轮，经用户明确授权）

| 操作 | 结果 |
|---|---|
| 删除 `/home/student4/ComfyUI-MiniMaxH3` | 释放 **42,122,989,568 B = 39.2 GiB** |
| 删除前保全 | `output/`（4 文件）、`input/`（1）、`user/`（2）、`custom_nodes/`（3）共 **7.5 MB / 10 文件** → `/home/student4/comfyui_minimaxh3_removed_2026-12-06/`，`diff -r` 四目录逐一比对 **全部 OK** 后才删除 |
| 删除前确认 | 无 8188 端口监听；`models/` 40 GB = diffusion 20 GB + text_encoders 15 GB + vae 3.2 GB + loras 1.9 GB，均为公开权重；`custom_nodes` 只有上游示例（`websocket_image_save.py`、`example_node.py.example`） |
| 未删除 | `/home/student4/comfyui-h3-venv`（803 MB，未获授权，仍然存在） |

**磁盘状态累计：14 GB → 55 GB → 94 GB 可用（98%）；`/home/student4` 230 GB → 148 GB。**
两轮合计释放 **83.0 GiB**。以第 9 节最激进的 D 规模（2000 集含 RGB+depth = 26.8 GB）计，仍有 **3.5 倍余量**。
