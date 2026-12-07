# M4.1 07 — Capability Window Audit 协议

**目的**：确认当前 A1 失败是「基础精度不足」还是「碰撞几何没给足接触容差」，并判断能否构造出
`P(S|μ_low, A1) > P(S|μ_high, A1)`（几何全同、只有摩擦不同）的能力窗口。

**禁止**：改原始 Factory Benchmark、改 Peg/圆柱孔内径/孔底、改官方 success、改 A1、任意扩大倒角、
用 visual mesh 代替 collision geometry、用 fingertip 当 peg tip、把 lateral 与 tilt 标量相加、
把 IK 收敛或 action target 变化当成功、挑种子、未批准就改正式资产。
**不得中断**正在跑的 Stage 1（A1 20 Episode）与 Stage 2（摩擦变体）。

## 六份交付（缺一不可）

| 文件 | 内容 | 依赖 |
|---|---|---|
| `01_A1_CAPABILITY_AUDIT.md` | 20 Episode 逐条：初始位姿、首触 TCP/peg tip 位姿、首触横向误差、轴线夹角、最大穿透、末横向误差、力、**实际关节位移 vs 实际 TCP 位移**、五级失败阶段 | 等 Stage 1 |
| `02_COLLISION_GEOMETRY_AUDIT.md` | **从 collision 顶点实测**：倒角真实径向扩口量、轴向深度、倒角-圆柱交界位置、圆柱段实际半径、peg 半径、peg tip 与轴线、collision vs visual 差异、孔口碰撞面局部坐标系 | 独立 |
| `03_CONTACT_AND_POSE_ANALYSIS.md` | 三维扫掠：把 A1 失败位姿放进真实 collision 几何，判断能否进倒角/是否卡在交界/是否圆柱段干涉/倾角在有效插入长度内是否碰撞；补 `contact_pos_w` | 半独立 |
| `04_CONTROL_AUTHORITY_AUDIT.md` | roll/pitch 是否仍被覆盖；接触后横向纠偏能力；柔顺性；关节是否被锁；EMA 是否使纠偏过慢 | 独立 |
| `05_CHAMFER_MODIFICATION_PROPOSAL.md` | 仅当"情况 B"成立时给**最小**倒角、径向扩口变化、轴向深度变化、对有效圆柱段影响、对任务难度影响 | 依赖 02/03 |
| `06_CAPABILITY_WINDOW_VERDICT.md` | 八问直答 + DECISION A/B/C/D/E | 全部 |

## 关键方法约束（这几条最容易做错）

1. **45°×1 mm 不能从文件名推断**，必须读 collision mesh 顶点，算每个轴向切片的**内壁半径**，再反推径向扩口曲线。
2. **横向误差与倾角不能相加**：设 peg 轴 `u_p`、hole 轴 `u_h`、夹角 θ、初始相对位置 `r_0`，
   沿 peg 轴进入深度 `s` 处的横向偏移必须用真实三维向量算：`r(s) = r_0 + s·(u_p − (u_p·u_h)u_h)` 之类的实际投影，
   然后与真实 collision 内壁半径逐切片比较。
3. **必须区分五种失败**：(i) 几何上无法进入 (ii) 几何可进但缺姿态精度 (iii) 能触倒角但无法自定心
   (iv) 能进孔但无法继续插入 (v) 物理可行但控制器执行失败。
4. **如果 A1 失败是因为控制器无法利用倒角自定心，单纯扩大倒角不一定解决** —— 这一条必须显式检查。
5. 资产版本命名：`Factory-Benchmark-v1`（原始，只读冻结）/ `Factory-Window-v2`（待批准的能力窗口）。

## 八问（必须逐条回答，带证据）

1. A1 主要失败是基础策略精度不足，还是几何捕获范围不足？
2. 原始 45°×1 mm 倒角是否已足以容纳 A1 的典型接触误差？
3. 若不足，最小需扩大到多少？
4. 扩大倒角能否真正解决，还是会掩盖姿态控制缺陷？
5. 当前机器人是否具备接触后必要的纠偏权限？
6. 能否在几何不变的条件下，仅靠摩擦变化形成 A1 的性能差异？
7. 当前 Physical Belief 是否具备识别摩擦的能力？（已知输出只有 `[clearance, tilt, contact_level]`；
   friction 在 M4.0 Track B 被标 NOT IDENTIFIABLE —— 必须用数据确认，不能直接推断）
8. 是否已具备启动正式 A/B/C 的条件？

## DECISION（必须选一个）

- **A**：不修改几何，主要问题在策略或控制。
- **B**：批准提出最小倒角修改，**等待用户确认**（本阶段不得直接改资产）。
- **C**：倒角不是主要瓶颈，转向姿态或接触控制问题。
- **D**：几何与控制已具备基础条件，但摩擦信念能力不足。
- **E**：已形成有效能力窗口，可申请放行正式 A/B/C。
