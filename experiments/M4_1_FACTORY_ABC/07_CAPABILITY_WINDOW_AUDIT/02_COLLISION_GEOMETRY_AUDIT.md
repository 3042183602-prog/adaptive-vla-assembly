# M4.1-07 / 02 — 碰撞几何联合审计（实测）

- 分支 `m4.1-factory-abc`（HEAD `b8eea2f`）。**本文件不修改任何资产**，只测量。
- 方法：`pxr` 直接打开原始 USD，取 `UsdGeom.Mesh` 的 points/faces，逐轴向切片做**从轴心向外的射线求交**
  （自写 Möller–Trumbore），因此每个半径都是**碰撞面**到轴的距离，不是文件名、不是 cfg、不是 visual 顶点的平均值。
  **不启动 Isaac / PhysX / GPU**。
- 代码：`experiments/M4_1_FACTORY_ABC/07_CAPABILITY_WINDOW_AUDIT/audit_collision_geometry.py`
- 数据：`results/M4_1/capability_window/geometry/`（`geometry_summary.json`、`hole_profile_coarse.csv`、
  `hole_profile_fine.csv`、`hole_profile_vertices.csv`、`peg_profile.csv`、`hole_meshes.json`、`peg_meshes.json`、`sha256_assets.json`）
- 状态口径：**PASS / FAIL / BLOCKED / NOT RUN**；MEASURED = 本次实测，DERIVED = 由实测按定义算出。

## 0. 结论摘要（先看这五条）

1. **孔口倒角 = 45.00° × 1.000 mm，是实测的，不是从名字推断的。** 轴向深度 **24.000 → 25.000 mm = 1.000000 mm**，
   径向 **4.500 → 5.500 mm = 1000.7 µm**，斜率 dr/dz = **0.99985**（角 44.9956°），线性拟合残差 rms **0.00025 µm**，
   交界是**尖边**（无圆角）。剖面表见 §2.3。
2. **圆柱段实际半径 4.49931 mm（中位）**，孔是 **144 边形**：内切 4.49897 mm、外接 4.50000 mm，同一切片圆度 1.034 µm。
   所以"D = 9.000 mm"只在**外接**（顶点）口径成立；物理**最紧**处是**内切**直径 **8.997937 mm**，外接直径 **9.000000 mm**。
3. **peg 直壁半径 3.99239 mm（中位）/ 3.99300 mm（外接）**，144 边形；**径向间隙 506.3–507.6 µm（中位 506.9 µm）**，
   直径间隙 1013.8 µm。**507 µm 是径向，不是直径**（与 M3.13 独立复现一致）。
4. **原始资产的 visual 与 collision 是同一个 prim**（`/Root/forge_hole_8mm/forge_hole_8mm/mesh`，
   `physics:collisionEnabled=True`，1 个 Mesh prim，无第二块网格）。"visual 永远 507 µm、collision 才是真实几何"
   这条**只对 30 个自建 Stage0 派生资产成立**，对原始资产**不成立**。§2.6 给数字。
5. **孔口碰撞面局部坐标系**：原点 = 孔轴 ∩ 孔口平面（asset 局部 z = 25.000 mm），ẑ = 孔轴指向孔外，
   环境里 `fixed_pos_obs_frame = fixed_pos + height·axis` **正好就是这个原点**（height=0.025, base_height=0），
   即动作参考系就是孔口中心。§2.7。

| 门 | 内容 | 状态 | 依据 |
|---|---|---|---|
| A1 | 倒角 45°×1 mm 由碰撞顶点实测 | **PASS** | §2.3、§2.4 |
| A2 | 圆柱段真实半径与多边形口径 | **PASS** | §2.2、§2.5 |
| A3 | peg 半径 / tip 定义 / 轴线 | **PASS** | §3 |
| A4 | collision vs visual 差异（原始资产） | **PASS** | §2.6 |
| A5 | 孔口碰撞面局部坐标系 | **PASS** | §2.7 |
| A6 | 块体外形（boss / 台肩）对"depth>25 mm 不算插入"的解释 | **PASS** | §2.8 |
| A7 | PhysX 真实 cooking 结果（SDF 网格分辨率下的实际接触面） | **BLOCKED** | 只能读 schema，不能读 cooker 输出；见 §2.9 |

## 1. 资产身份（SHA256 冻结）

| 资产 | 字节 | SHA256 | 出处 |
|---|---:|---|---|
| `factory_hole_8mm.usd` | 7,508,864 | `4bad48cde5a2e523454f9ed584023fae53d619a5ffb3d6ab08f29a6240014c28` | Isaac 6.0 Nucleus Factory 缓存 |
| `factory_peg_8mm.usd` | 1,690,754 | `b5040c8c639f3dc0731adfb6022c0d63383b7550354e413dc24e7417b600869d` | 同上 |

- 两者 `metersPerUnit = 0.01`、`upAxis = Y`，但点值按**米**书写（与 task cfg 的 peg 直径 7.986 mm 一致），
  所以本次不解算 metersPerUnit，与 M3.13 的处理一致。
- 碰撞几何哈希（点+三角面）：孔 `90fb83bb4744acf8f9ac02df73d914510479870a5b4d18bb41256a60df44a882`，
  peg `0383a3082cfb7e58091a282442ac867cbd8c342b2287a811b43b02c94cb7edb8`。

## 2. 孔：原始 `factory_hole_8mm.usd`

### 2.1 拓扑与碰撞 API（MEASURED）

| 项 | 值 |
|---|---|
| Mesh prim 数 | **1**（`/Root/forge_hole_8mm/forge_hole_8mm/mesh`） |
| `physics:collisionEnabled` | **True** |
| `physics:approximation` | `sdf` |
| `PhysxSDFMeshCollisionAPI` | **有** |
| `physxSDFMeshCollision:sdfResolution` | 未显式设置（None） |
| `physxCollision:contactOffset` / `restOffset` | **5.0 mm** / 0.0 mm |
| 点数 / 三角面 | 1897 / 3806 |
| z 范围 | **−3.000 … +25.000 mm** |
| 孔底 | **z = 0（盲孔）**，实测射线命中 6.9e−15 m |
| 有效孔深 | **25.000 mm** |

> `contactOffset = 5 mm` 是本次审计里一个关键物理事实：接触在**几何分离 5 mm 内就生成**。所以"1.4 mm 间隙却有 9 N 力"
> 不是传感器 bug，而是这个 offset 决定的（见 03 §4）。

### 2.2 圆柱段（MEASURED，z ∈ [1.000, 23.000] mm，360 条射线/切片）

| 量 | 值 |
|---|---|
| r 中位 | **4.49931 mm** |
| r 内切（最小） | **4.49897 mm** |
| r 外接（最大） | **4.50000 mm** |
| 同切片圆度跨度 | **1.034 µm** |
| 由圆度反推多边形边数 | **146.5**（顶点环实测 **144** 条/环，故为 144 边形） |
| 直径（中位/内切/外接） | 8.99863 / 8.99794 / 9.00000 mm |

### 2.3 倒角：轴向切片剖面表（MEASURED，步长 0.010 mm，360 条射线/切片）

完整 200 行在 `hole_profile_fine.csv`。节选（z 为 asset 局部 mm，r 为从孔轴测到的内壁半径）：

| z (mm) | r_min (mm) | r_med (mm) | r_max (mm) | 段 |
|---:|---:|---:|---:|---|
| 23.900 | 4.49897 | 4.49931 | 4.50000 | 直壁 |
| 24.000 | 4.49897 | 4.49931 | 4.50000 | **交界（尖边）** |
| 24.050 | 4.54896 | 4.54931 | 4.55000 | 倒角 |
| 24.100 | 4.59895 | 4.59930 | 4.60000 | 倒角 |
| 24.200 | 4.69892 | 4.69928 | 4.70000 | 倒角 |
| 24.300 | 4.79890 | 4.79927 | 4.80000 | 倒角 |
| 24.550 | 5.04884 | 5.04923 | 5.05000 | 倒角 |
| 24.800 | 5.29879 | 5.29919 | 5.30000 | 倒角 |
| 24.990 | — | 5.48916 | — | 倒角 |
| 25.000（孔口） | — | **5.50000**（顶点环） | — | 孔口 |

- 每一行的 r_med 与 `4.500 + (z − 24.000)` 的偏差 **< 0.5 µm**。
- 拟合：`dr/dz = 0.999847`，**倒角角 = 44.9956°（距轴）**，rms 残差 **0.00025 µm**，n = 99 个切片。
- 与直壁的交点由拟合外推 = **23.99999 mm**（实测交界 24.00000 mm，差 0.01 nm 级）。
- `has_fillet = False`：剖面在交界处是**尖角**，没有 R 圆角；`junction_is_sharp_edge = True`。

**由此反推的真实径向扩口曲线**（DERIVED）：
```
R(z) = 4.49931 mm                        z <= 24.000 mm      (直壁, 144 边形)
R(z) = 4.49931 + (z - 24.000) mm         24.000 < z <= 25.000 (45° 倒角)
R(25.000) = 5.50000 mm                   (孔口, 顶点环 144 点)
```
轴向深度 **1.000000 mm**，径向扩口 **1000.69 µm**（顶点口径 5.50000 − 4.49931）。

### 2.4 顶点环（MEASURED，与射线法独立）

| z (mm) | r (mm) | 顶点数 | 含义 |
|---:|---:|---:|---|
| 0.000 | 4.50000 | 144 | 孔底边缘 |
| 24.000 | 4.50000 | 144 | **倒角起点** |
| 25.000 | 5.50000 | 144 | **孔口边缘** |

孔壁只有 4 个环（含 z=0 的 1 个中心点），所以**孔是"圆柱 + 45° 锥"的精确旋转体**，没有任何自由曲面。
这与"倒角是 45°×1 mm"完全一致，但结论是**测出来的**：三个环的半径差正好 1.000 mm，z 差正好 1.000 mm。

### 2.5 孔径口径（重要，别混）

| 口径 | 值 | 用途 |
|---|---|---|
| cfg `Hole8mm.diameter` | 0.0081 m | 标称，**不是几何** |
| 碰撞外接直径 | 9.00000 mm | "D=9" |
| 碰撞内切直径 | 8.99794 mm | 物理最紧处 |
| **径向间隙（对 peg）** | **506.3–507.6 µm** | **决定对中精度** |
| 直径间隙 | 1013.8 µm | = 2 × 径向 |

### 2.6 collision vs visual（独立复核，**修正继承说法**）

| 资产 | Mesh prim 数 | collisionEnabled | visual 与 collision 是否同一 prim | 视觉/碰撞差异 |
|---|---:|---|---|---|
| **原始 `factory_hole_8mm`** | **1** | True | **是（同一 prim）** | **0**（同一块网格同时充当渲染与碰撞） |
| 30 个自建 Stage0 派生资产（M3.13 数据） | 2 | True(1) | 否 | 视觉恒 507 µm / 碰撞 18–708 µm |

**结论**：在**本轮 A1 审计所用的原始资产**上，"visual 永远是 507 µm，collision 才是真实几何"**不成立**——
视觉网格就是碰撞网格，507 µm 既是视觉也是碰撞。那句话只对自建派生族成立（它们的 collision mesh 被替换而 visual 没换）。
所以 M4.1-07 的所有几何结论**不受 visual/collision 不一致问题影响**；反过来说，视觉通道看到的孔口倒角
（1 mm×45°）与物理倒角**是一致的**，这解释了为什么基于视觉的 π0.5 至少能把 peg 送到孔口附近。

### 2.7 孔口碰撞面局部坐标系（MEASURED 变换链）

| prim | local_to_world（本资产内） |
|---|---|
| `/Root` | 单位矩阵 |
| `/Root/forge_hole_8mm` | 单位矩阵 |
| `/Root/forge_hole_8mm/forge_hole_8mm` | 单位矩阵 |
| `/Root/forge_hole_8mm/forge_hole_8mm/mesh` | 单位矩阵 |

- 定义（DERIVED）：原点 = 孔轴 ∩ 孔口平面 = asset 局部 (0, 0, **25.000 mm**)；ẑ = 孔轴指向孔外 = asset 局部 +Z；
  x̂/ŷ = 孔口平面内任意正交对。变换矩阵在本资产内是单位阵，所以**孔体坐标系 = 资产坐标系**。
- 世界系：`factory_env.randomize_initial_state` 只给 FixedAsset **平移 + 绕 z 的 yaw**（`fixed_asset_init_orn_range_deg=360`，
  `fixed_orn_euler[:,0:2]=0`），**roll/pitch 恒为 0**，所以世界系孔轴恒为 +Z。
- 环境侧交叉验证：`fixed_pos_obs_frame = fixed_pos + (height + base_height)·axis = fixed_pos + 0.025·axis`
  = 孔口中心。Stage-1 实测（ep000 初始）：`fixed_pos.z = 0.061054`，`hole_entrance.z = 0.086054`，差 **25.000 mm** ✅。

### 2.8 块体外形（解释"depth > 25 mm 却不是插入"）

对块体从上向下打竖直射线（6 个方位），得到顶面高度 vs 半径（MEASURED）：

| r (mm) | 上表面 z (mm) | 说明 |
|---:|---:|---|
| 4.6 / 4.9 / 5.1 / 5.4 | 24.10 / 24.40 / 24.60 / 24.90 | 落在 **45° 倒角面**上 |
| 5.6 … 12.0 | 25.00 | 凸台顶面 |
| 14.0 / 14.2 / 14.4 | 0.00 | 已越过凸台外缘 |
| 16.0 … 28.0 | 0.00 | 底板台肩 |

- 凸台外半径 **14.3265 mm**，台肩外半径 **20.8751 mm**（底板四角到 28.2843 mm）。
- **这解释了 M4.0-R/Stage-1 的"depth 达 24.99–94.7 mm 但 lateral 14–20 mm"**：peg 若横向 > 14.33 mm，
  它**根本不在凸台上方**，会一路下到 z = 0 的台肩（对应"深度 25 mm"）甚至更低。**depth 不是插入证据**（与本轮 01 一致）。

### 2.9 PhysX cooking（BLOCKED）

- 可读：`approximation = sdf` + `PhysxSDFMeshCollisionAPI` 存在（所以网格会按 SDF 烹饪，不会被凸包填死）。
- 不可读：cooker 实际输出的 SDF 分辨率、margin、以及**接触生成时的等效表面**（SDF 会在 1 mm 倒角上做体素化近似）。
  `sdfResolution` 未显式设置 → 用默认值，但默认值由 Isaac Sim 内部决定，本次**无法从资产读出**。
- 因此：**"倒角在 PhysX 里是否被体素化抹平"这一项 BLOCKED**。替代证据：本轮所有几何结论都用 authored 三角形，
  且 03 的扫掠结果与**实测物理**（Stage-1 的 peg 只能到叉口深度 0.234 mm 就被顶回，见 03 §5）在量级上一致，
  说明 authored 几何是对物理的有效近似。

## 3. Peg：`factory_peg_8mm.usd`（MEASURED）

| 量 | 值 |
|---|---|
| Mesh prim | `/Root/forge_round_peg_8mm/mesh`（1 个，collisionEnabled=True，approximation=sdf，有 SDF API） |
| 点 / 三角面 | 1154 / 1152 |
| 长度 | **50.000000 mm**（z = 0 … 50.0000007） |
| 直壁半径 中位/外接 | **3.99239 / 3.99300 mm** → 直径 7.98478 / 7.98601 mm（cfg 0.007986 ✅） |
| 圆度 → 边数 | 144 边形（1 − 3.99239/3.99300 = 1.5e−4 ⇒ n ≈ 145） |
| 端面圆缘半径 | **3.49297 mm**（z = 0 与 z = 50 两端相同） |
| tip 倒角 | 轴向 **0.5005 mm**，径向 **499.4 µm**，**44.94°（距轴）** |
| 同心度 | 四环中心相对局部 z 轴 1e−13 µm 级 |
| contactOffset / restOffset | 5.0 mm / 0.0 mm |

- **peg tip 定义（这是口径问题的根）**：peg 资产局部 z=0 的面是**下端面（tip face）**，半径 3.493 mm；
  z=0.5 mm 处到达全半径 3.993 mm。环境里 `held_pos`（HeldAsset 的 root）**就是**这个 z=0 面
  （`factory_utils.get_held_base_pos_local`：peg_insert 的 `held_base_z_offset = 0`），
  而 fingertip_midpoint 在 peg root 上方 **0.032307 m**（Stage-1 实测 `fingertip_to_peg_offset = 0.0323065`，
  设计值 = `held_asset.height(0.050) − franka_fingerpad_length(0.017608)` = **0.032392 m**）。
  **用 fingertip 当 peg tip 会把所有深度与横向读数整体错位 32.3 mm 与最多 ±3 mm 的抓取偏置。**
- peg 轴线：Stage-1 实测 `peg_axis ≈ +Z`（held_quat 的局部 +Z ≈ 世界 +Z），倾角用 `arccos|u_p·u_h|` 计算。

## 4. 间隙与捕获（DERIVED，供 03/05 使用）

| 量 | 值 | 公式 |
|---|---:|---|
| 径向间隙（最紧/中位/最松） | 506.3 / 506.9 / 507.6 µm | `r_hole − r_peg` |
| peg tip 圆缘到孔口的径向余量 | **2007.03 µm** | `r_mouth − r_tip_rim = 5.500 − 3.493` |
| 倒角轴向深度 | 1000.0 µm | z(孔口) − z(交界) |
| 倒角径向扩口 | 1000.7 µm | R(孔口) − R(交界) |
| 倒角角（距轴） | **44.9956°** | atan(dr/dz) |

**捕获半径 = 2.007 mm** 的推导在 03 §2，它的物理含义是：peg 的 tip 圆缘必须落在孔口半径以内才会被倒角接住；
超过这个值，peg 的 tip 圆缘落在**平的凸台顶面**上，那里**没有任何横向力**。

## 5. 本轮不能声称的事

1. 不能声称"507 µm 是直径间隙"（是径向）。
2. 不能声称原始资产的 visual 与 collision 不一致（它们是同一 prim）。
3. 不能声称倒角在 PhysX 中的等效面与 authored 三角形完全一致（BLOCKED，§2.9）。
4. 不能声称 `sdfResolution` 的具体值（资产未写，未读）。
5. 不能声称任何**修改后**的几何会怎样 —— 本文件没有、也不会创建或修改资产（见 05）。
