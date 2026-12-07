# M4.1 00 Inventory — 冻结与继承（先读这份再动手）

## 分支与保护
- 仓库 `/srv/drone/Desktop/零次方/adaptive_vla_assembly`，分支 **m4.1-factory-abc**（从 M4.0-R 末 `006c053` 建立）。
- 冻结：A1 checkpoint（`lora_a1_best`，restored step 750，tree SHA `19edef33…`）、原始 Factory 资产、官方 success 判据、reward、机器人、控制配置。
- **禁止**：重训/改 A1；改 success 判据或 reward；换原始 Factory 几何；用 Stage 0 v1 通孔资产；用测试环境真值或未来观测；挑种子；删失败 Episode；用 Oracle 冒充 Belief；用动作改变冒充任务改善；超过 80 Episode。

## 唯一基础资产（M4.0-R 已实测）
- 原始孔 `factory_hole_8mm.usd`：**盲孔、径向 505.9–507.0 µm、孔口 45°×1 mm 倒角、孔底 z=0**，collision SHA `4bad48cd…`；peg `b5040c8c…`。
- 冻结 PPO `Factory.pth`（SHA `6c0a3602…`，212,885,999 B）在该资产上 **10/10 成功**（max depth 24.92 mm，lateral 0.247 mm）。
- **注意**：cfg 里的 `Hole8mm.diameter=0.0081`（57 µm）是**标称值**，不是原始物理间隙；实测以 collision geometry 为准。

## 必须继承的四条硬结论（M4.0-R，不要重测）
1. **A1（π0.5）在原始孔上也是 0/3**：最好一次孔口 lateral **0.4866 mm**、tilt **0.314°**、峰值 **9.33 N** 卡住（即"到达接触但未进入"）；另两次是孔外下移（depth 46–59 mm 但 lateral 11–17 mm）。
2. **Stage 0 L700 孔口几何本身不可插入**：诊断控制器把 lateral 压到 **0.018 mm**、tilt 0.131°，仍 **0.485 mm 硬停**。所以**禁止**用 Stage 0 v1 通孔资产（与任务要求一致）。
3. **109.79 N 是真实孔外接触**（首触 lateral 18.15 mm），不是传感器 bug；**`depth>25 mm` 不能判插入**（横向最小 49.3 mm）。
4. **两个 A3 测量 bug 必须修**：`measure()` 把 fingertip 当 peg tip（depth 起点错 −44 mm）；success 多传 `check_rot=True`（额外 yaw<0 条件会把官方 true 翻 false）。**本轮所有指标必须用真实 peg tip 与官方 success。**

## C 组的先决条件风险（必须第一步就查）
按 M4.1 §4.1：现有 Physical Belief 只有在 `[clearance_um, tilt_deg, contact_level]` 三个输出，**friction / taper / chamfer 在 M4.0 Track B 已被标 NOT IDENTIFIABLE**。
- 若不做 Factory 分布适配 → **C 组必须标 BLOCKED**，不得把间隙信念当摩擦信念用。
- 允许且唯一允许的修复路径：用**我们自建的、摩擦已知的 Factory 派生环境**在自己的训练环境里采交互数据，做**一次**有限适配，产出**独立新 checkpoint**（不覆盖 Stage 0 原 checkpoint，记录 SHA256）。
- 本轮**最多一次**有诊断依据的 Belief 修复，禁止反复调归一化/阈值直到测试集变好。

## 环境差异化策略（按 M4.1 §4）
- **只改摩擦**（决策审计已证 friction 改变最优动作 argmin；tilt 有决策价值但 roll/pitch 无权限；**gap 尚未证明改变最优动作**）。
- 派生环境**必须保留**盲孔、45°×1 mm 倒角、孔底 z=0、peg 几何、机器人、控制配置、success 判据。
- 环境划分按**物理环境身份**，优先 18 train / 6 val / 6 test；若摩擦范围撑不起该规模就用更小规模并说明原因。
- **必须验证运行时实际生效的摩擦**（不是只写 cfg）：读 PhysX material 或在同动作下比较接触响应。
