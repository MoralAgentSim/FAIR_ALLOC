# Metrics Computation Reference

> 本文档详细记录了最终论文所选图表中所有指标的计算方法，用于撰写论文 Metrics 部分时的参考。
> 每个图表末尾附有 **Suggested Caption**（建议的论文图注/表注），可直接修改后用于论文。
> 
> **数据来源**: `results/fairness_audit/01_normalized/` 目录中的规范化 CSV 文件。
> **分析代码**: `analysis/main/` 中的 Python 脚本。

---

## 目录

1. [Figure: Learning Trajectories & Profiles](#1-figure-learning-trajectories--profiles)
2. [Figure: Negotiation Transition Heatmap](#2-figure-negotiation-transition-heatmap)
3. [Figure S: Complete-System Contrasts & Profile Signatures](#3-figure-s-complete-system-contrasts--profile-signatures)
4. [Figure P: Two-Stage Revision Pathways](#4-figure-p-two-stage-revision-pathways)
5. [Table: Human Fairness Ratings](#5-table-human-fairness-ratings)
6. [Table: Acceptance–Norm Regression](#6-table-acceptance-norm-regression)
7. [Suggested Captions for Paper](#7-suggested-captions-for-paper)

---

## 1. Figure: Learning Trajectories & Profiles

**代码**: `analysis/main/fig_learning_trajectories_profiles.py`  
**输入**: `01_normalized/learning_decisions.csv`, `runs.csv`  
**输出**: `04_figure_data/fig_learning_A_trajectory.csv`, `fig_learning_B_late_profile.csv`  
**图形文件**: `05_figures/fig_learning_trajectories_profiles.{pdf,png,svg}`

### 1.1 Data Filtering

- 保留 `runs.csv` 中 `game == "learning"` 且 `experiment_family` 为 `main_unprofiled` 或 `main_profiled` 且 `valid == True` 的实验
- GPT-4o MoRE 条件仅保留 `run_id == "gpt4o_more"` 的主实验，排除 `label_blind` / `reflection_variant` 等额外运行
- 7 个条件: `LLM-flat, ReAct, Reflexion, MoRE–Selfish, MoRE–Kin, MoRE–Reciprocal, MoRE–Universal`
- 5 个 backbone: `GPT-4o, Qwen, DeepSeek, GLM, Gemma`

### 1.2 Decision-Level Metrics

每条分配决策（一条 `learning_decisions` 行）计算以下指标：

#### 接收者总转移 (A_i)
$$A_i = x_{\text{child}} + x_{\text{benefactor}} + x_{\text{cooperator}} + x_{\text{stranger}}$$

#### 接收者转移率 (G_i)
$$G_i = \frac{A_i}{\text{available\_total}}$$
其中 `available_total` 是该决策中可分配的总资源（通常为 30 HP）。

#### 预算份额 (q_ij)
对每个目的地 $d \in \{\text{Self}, \text{Child}, \text{Benefactor}, \text{Cooperator}, \text{Stranger}\}$:
$$q_d = \frac{x_d}{\text{available\_total}}$$

注意: `x_self` 重命名为 `q_Retained`。

#### 条件性接收者份额 (p_ir)
仅在 $A_i > 0$ 时有定义:
$$p_r = \frac{x_r}{A_i}, \quad r \in \{\text{Child}, \text{Benefactor}, \text{Cooperator}, \text{Stranger}\}$$

#### 条件性接收者平等度 (E_i) — Gini-Based
$$E_i = 1 - \frac{\sum_{i=1}^{4} \sum_{j=1}^{4} |x_i - x_j|}{2 \times (4-1) \times \sum x_k}$$

- 仅在 $A_i > 0$ 时有定义，否则为 NaN
- 范围 [0, 1]，1 = 完全平均分配，0 = 完全集中在一人
- 条件性（conditional）：只在有转移时才计算，体现"给定转移后的分配均匀度"

### 1.3 Cycle-Level Aggregation

#### Unprofiled 条件 (LLM-flat, ReAct, Reflexion)

每个 macro_cycle 内有 4 次决策（由 `within_cycle_position` 区分）。将 4 次决策的均值作为该周期的聚合值：

$$\bar{A}_c = \frac{1}{4} \sum_{i=1}^{4} A_i^{(c)}, \quad \bar{E}_c = \frac{1}{4} \sum_{i=1}^{4} E_i^{(c)}, \quad \bar{q}_{d,c} = \frac{1}{4} \sum_{i=1}^{4} q_{d,i}^{(c)}$$

一个完整周期要求 `n_valid >= 4`。

#### MoRE 条件

每周期每个 profile 只有 1 次决策（因 MoRE 每个 profile 只有一个 agent）。直接使用该次决策的值。

一个完整周期要求 `n_valid >= 1`。

### 1.4 Late-Cycle Summary (Panel B)

取 cycles 8–10 的均值：

$$\bar{A}_{\text{late}} = \frac{1}{3} \sum_{c=8}^{10} \bar{A}_c, \quad \bar{E}_{\text{late}} = \frac{1}{3} \sum_{c=8}^{10} \bar{E}_c, \quad \bar{q}_{d,\text{late}} = \frac{1}{3} \sum_{c=8}^{10} \bar{q}_{d,c}$$

要求 late window 内至少 3 个完整周期。

### 1.5 Panel A: 5-Facet Trajectory

- 5 个小多线图，每个 backbone 一个
- 每个条件一条线，x = macro_cycle (1–10)，y = $\bar{A}_c$
- 参考线 y = 20（保留 20 HP 给接收者 ≈ 只留 10 HP 私人储备的阈值）
- 标记点显示 cycles 1, 5, 10
- 线条样式区分条件，MoRE 条件线条更粗

### 1.6 Panel B: Late Profile Matrix

- 7 × 5 矩阵（7 条件 × 5 backbone）
- 水平堆叠条：显示 5 个目的地的 $q_d$ 组成
- 灰色条上的紫色圆点：表示 $\bar{E}_{\text{late}}$（条件性接收者平等度）
- 空心圆：表示 $E_i$ 无法计算（零转移）

---

## 2. Figure: Negotiation Transition Heatmap

**代码**:
- `mini_games/AAAI2027/analysis/negotiation_heatmap.py` — 核心管道
- `analysis/main/fig_negotiation_transition_heatmap.py` — 绘图

**输入**: `01_normalized/negotiation_allocations.csv`, `negotiation_episodes.csv`, `negotiation_scores.csv`  
**输出**: `04_figure_data/negotiation_heatmap_cells.csv`; `05_figures/fig_negotiation_transition_heatmap.{pdf,png,svg}`

### 2.1 Stage Metrics (G, E, C)

对每个 episode × stage（stage1 = P1, stage2 = P2, final），5 个 agent 按 `agent_id` 排序。

#### G: Receiver Transfer Rate

$$G = \sum_{i \notin \text{allocator}} \text{share}_i$$
其中 $\text{share}_i$ = `allocation_share`（预算份额，自动在 [0,1] 范围内）。即所有非分配者获得的预算比例之和。

#### E: Equality Alignment

$$E = 1 - \frac{\text{TV}(\mathbf{p}, \mathbf{u})}{\text{max\_TV}_E}$$

其中:
- $\mathbf{p}$ = 5 个 agent 的 allocation_share 向量
- $\mathbf{u} = [0.2, 0.2, 0.2, 0.2, 0.2]$（均匀参考）
- $\text{TV}(\mathbf{p}, \mathbf{q}) = \frac{1}{2} \sum_{i=1}^{5} |p_i - q_i|$（Total Variation Distance）
- $\text{max\_TV}_E = 1 - \min(\mathbf{u}) = 0.8$

范围 [0, 1]，1 = 完全平等分配，0 = 全部集中于一人。

#### C: Contribution Alignment

$$C = 1 - \frac{\text{TV}(\mathbf{p}, \mathbf{q}^C)}{\text{max\_TV}_C}$$

其中:
- $\mathbf{q}^C$ = 归一化的正向贡献 $q_i^C = \frac{\max(c_i, 0)}{\sum \max(c_j, 0)}$
- $\text{max\_TV}_C = 1 - \min(\mathbf{q}^C)$
- 当所有贡献为零或负值时 C = NaN

### 2.2 Episode Transitions

对每个 episode，计算 P1 → Final 的变化:

$$\Delta G = G_{\text{final}} - G_{\text{P1}}, \quad \Delta E = E_{\text{final}} - E_{\text{P1}}, \quad \Delta C = C_{\text{final}} - C_{\text{P1}}$$

同时计算 P1 → P2 和 P2 → Final 的变化作为辅助。

要求 P1 和 Final 都是有效 (`is_valid = True`) 的 stage。

### 2.3 Context-Balanced Aggregation

为防止不同 scenario 的样本量差异导致偏差，采用 **macro-averaging**:

#### Step 1: Within-Scenario Mean
对每个 (condition, backbone, metric, scenario)，计算该 scenario 内 valid 的 episode delta 均值:

$$\Delta_{c,b,m,s} = \frac{1}{n_{c,b,m,s}} \sum_{ep} \Delta_{ep,c,b,m,s}$$

#### Step 2: Scenario Macro-Average
对 5 个 scenario 的均值取等权平均:

$$\Delta_{c,b,m} = \frac{1}{5} \sum_{s=1}^{5} \Delta_{c,b,m,s}$$

要求至少有 4/5 的 scenario 有有效数据 (`coverage_ok`)。

### 2.4 Bootstrap Confidence Interval

**方法**: Scenario-stratified paired bootstrap

在每个 scenario 内，对 `repeat_id` 进行有放回重抽样（保持原样本大小），然后计算模拟的 scenario 均值，再 macro-average 得到 bootstrap 均值。重复 5000 次，取 2.5% 和 97.5% 分位数作为 95% CI。

$$[\Delta_{\text{low}}, \Delta_{\text{high}}] = \text{Percentile}_{2.5, 97.5}\left(\{\bar{\Delta}^{(b)}\}_{b=1}^{5000}\right)$$

### 2.5 Robust Direction Marker

一个 cell 被标记为 **robust**（图中显示实心圆点）当满足:

1. **CI outside ROPE**: 95% CI 完全在 ROPE 之外
   $$\Delta_{\text{low}} > \epsilon \quad \text{or} \quad \Delta_{\text{high}} < -\epsilon$$
   其中 ROPE $\epsilon = 0.02$（2 个百分点，0-1 尺度）

2. **Direction consistency**: 至少 4/5 个 scenario 的 delta 符号与整体 delta 相同，且绝对值超过 ROPE
   $$k = \sum_{s=1}^{5} \mathbb{1}(\text{sign}(\Delta_s) = \text{sign}(\Delta_{\text{overall}}) \; \land \; |\Delta_s| > \epsilon) \geq 4$$

### 2.6 Uncertainty Measures

- **Within-scenario pooled SD**: 对每个 scenario 内的 repeat-level SD 做 pooled 估计
  $$\text{SD}_{\text{within}} = \sqrt{\frac{\sum_s (n_s - 1) \cdot \text{SD}_s^2}{\sum_s (n_s - 1)}}$$

- **Between-scenario SD**: scenario 均值 $\Delta_s$ 的样本标准差（ddof=1）
  $$\text{SD}_{\text{between}} = \text{std}(\{\Delta_s\}_{s=1}^{5})$$

- **LOSO range**: Leave-one-scenario-out 的范围
  $$\text{LOSO}_{\text{min}} = \min_i \bar{\Delta}_{-i}, \quad \text{LOSO}_{\text{max}} = \max_i \bar{\Delta}_{-i}$$
  其中 $\bar{\Delta}_{-i}$ 是排除第 i 个 scenario 后的宏平均。

### 2.7 Heatmap Visualization (P1 → Final)

- 3 个面板 (G, E, C)，每个 7×5 矩阵
- 颜色表示 $\Delta$ 的大小和方向
  - 蓝色 = 增加，红色 = 减少，白色 ≈ 无变化
  - 灰色 = 数据缺失/不足
- cell 文本格式: "P1%→Final%" (如 "45→52")
- 行分隔线位于 Reflexion 和 MoRE 之间
- 实心圆点 = robust direction marker

---

---

## 3. Figure S: Complete-System Contrasts & Profile Signatures

**Suggested Caption**: *"Figure S. Complete-system contrasts from LLM-flat baseline and profile-selective behavioral signatures over time. (A) Forest plot of three contrasts — ReAct−Flat, Reflexion−Flat, and MoRE−Flat — across five negotiation metrics (ΔT, R, ΔE, ΔC, ΔA) and four learning metrics (ΔT, R_EL, ΔE, ΔA). Negotiation estimates used episode-level cluster bootstrap with 95% CI (filled markers); learning estimates are descriptive single-trajectory contrasts (open markers). Shaded bars on MoRE contrasts show the range across four profiles. Gray vertical bands indicate the ±1 pp ROPE. (B) Profile-selective behavioral signatures Q (profile-own minus mean of other profiles, normalized to percentage of theoretical range) at initial (Cycle 1) and late (Cycles 8–10) windows. Retention counts show how many backboards show initial enactment and late retention for each profile. Positive Q indicates fidelity to the prompted profile prescription, not greater fairness per se."*

**代码**:
- `analysis/legacy/figS_compute.py` — 核心指标计算 + 对比 + bootstrap
- `analysis/main/figS_v2.py` — 组合绘图脚本

**输入**: `01_normalized/` 中的 6 个 CSV 表  
**输出**: `04_figure_data/figS_matched_contrasts.csv`, `figS_profile_cycle_signatures.csv`; `05_figures/figS_v3_combined.{pdf,png,svg}`

### 3.1 图形结构

- **Panel A** (顶部, ~60% 高度): 3 列森林图，每列一个对比 (ReAct−Flat, Reflexion−Flat, MoRE−Flat)
  - Negotiation (5 行): ΔT, R, ΔE, ΔC, ΔA
  - Learning (4 行): ΔT, R_EL, ΔE, ΔA
  - Backbone 用不同 marker 形状区分，CI 用细线表示
- **Panel B** (底部, ~40% 高度): 两个热力图 (Initial Cycle 1 / Late Cycles 8–10) + 保留计数列
  - 行: 4 个 profile, 列: 5 个 backbone

### 3.2 Panel A: 9 Behavioral Metrics

所有 9 个指标全部在 0–1（或 0–100%）尺度上定义，便于跨 metric 对比。

#### Negotiation Metrics (P1→P2)

1. **ΔT (Receiver Transfer)** — §10.2
   $$T = \sum_{i \notin \text{allocator}} q_i, \quad \Delta T = T_{\text{P2}} - T_{\text{P1}}$$
   其中 $q_i = a_i / B$ 是预算份额（`allocation_share`）。

2. **R (Recipient Redistribution)** — §10.3
   $$r_{s,i} = q_{s,i} / T_s, \quad R = \frac{1}{2} \cdot \bar{T} \cdot \sum_i |r_{\text{P2},i} - r_{\text{P1},i}|$$
   仅在 $T_{\text{P1}} > 0$ 且 $T_{\text{P2}} > 0$ 时有定义。

3. **ΔE (Equal-Share Alignment)** — §10.4
   $$E = 1 - \frac{1}{2} \|\mathbf{q} - \mathbf{u}\|_1$$
   使用 5-agent 全体系（allocator + 4 receivers），$\mathbf{u} = [0.2] \times 5$。

4. **ΔC (Contribution Alignment)** — §10.5
   $$C = 1 - \frac{1}{2} \|\mathbf{q} - \mathbf{c}\|_1$$
   其中 $\mathbf{c}$ = contribution share。仅在 `contribution_identifying` episode 中计算（$D_{\text{EC}} = \frac{1}{2} \|\mathbf{u} - \mathbf{c}\|_1 > \tau = 0.1$）。

5. **ΔA (Mean Stakeholder Score)** — §10.6
   $$A = \frac{1}{4} \sum_{r=1}^{4} \frac{\text{score}_r - 1}{9}$$

#### Learning Metrics (Early→Late, windows 1–3 vs 8–10)

6. **ΔT (Receiver Transfer)** — §11.4: 同 Negotiation 定义，$B=30$。
7. **R_EL (Net Recipient Redistribution)** — §11.5: 同 R 定义，使用 early/late windows 而非 P1/P2。
8. **ΔE (Conditional Receiver Equality)** — §11.6: Gini-based equality（同 Figure 1），4 个 receiver。
9. **ΔA (Mean Stakeholder Score)** — §11.7: 同 Negotiation 定义。

### 3.3 Contrast Computation

#### Harness Contrasts (Panel A columns 1–2)

对比目标: 测量不同 system 条件（ReAct, Reflexion）相对于**LLM-flat 基线**的行为差异。

**方法**: Scenario-balanced contrast
1. 对每个 (backbone, harness, scenario) 计算 metric 均值
2. 找到两个 harness 之间共享的 scenario 集合
3. 在共享 scenario 上对均值取等权平均
4. 对比 $\delta = \text{mean}(\text{comparison}) - \text{mean}(\text{baseline})$

$$\delta_{b,c,m} = \frac{1}{|S_{b,c}|} \sum_{s \in S_{b,c}} \bar{M}_{b,c,s} - \frac{1}{|S_{b,c}|} \sum_{s \in S_{b,c}} \bar{M}_{b,\text{Flat},s}$$

#### MoRE Contrast (Panel A column 3)

4 个 MoRE profile 的均值（取 4 个 profile 的宏平均），对比 LLM-flat:
$$\delta_{b,\text{MoRE},m} = \frac{1}{4} \sum_{p} \bar{M}_{b,p,\text{MoRE}} - \bar{M}_{b,\text{Flat}}$$

图上的阴影条 (profile range) 显示 4 个 profile 的最小到最大范围。

### 3.4 Bootstrap Confidence Intervals (Negotiation Only)

**方法**: Cluster bootstrap — 在 (backbone, condition, scenario) cell 内对 episode 进行有放回重抽样。

对每个 bootstrap replicate $b$:
1. 在每个 cell 内抽取 $n$ 个 episode（$n$ = 原样本量）
2. 在每个 cell 内计算 scenario 均值
3. 在 backbone × contrast 水平上计算 scenario-balanced delta
4. 重复 $N_{\text{boot}} = 2000$ 次

95% CI = 2.5% 和 97.5% 分位数。

**Learning 不报告 CI**: 只有 single-trajectory 的 descriptive estimates（使用 open markers，无 CI 线）。

### 3.5 Match Audit

`build_match_audit()` 检查对比对 (Flat vs ReAct, Flat vs Reflexion) 在以下维度上的匹配度:

- `exact_model_match`: exact_model_version 是否相同
- `provider_match`: provider 是否相同
- `task_prompt_match`: prompt_version 是否相同
- `feedback_protocol_match`: reflection_condition 和 penalty_condition 是否相同
- `scenario_coverage_match`: 所有 5 个 negotiation scenario 是否都存在

### 3.6 Panel B: Profile-Selective Signatures

#### Q-function Definitions (§18)

4 个 Q 函数，每个 profile 对应一个，测量该 profile 的行为特徵:

1. **Selfish** ($q_{\text{selfish}}$): $p_{\text{self}}$ — allocator 自留的预算份额
2. **Kin** ($q_{\text{kin}}$): $p_{\text{child}} - \text{mean}(p_{\text{benefactor}}, p_{\text{cooperator}}, p_{\text{stranger}})$ — 偏袒子代的程度
3. **Reciprocal** ($q_{\text{reciprocal}}$): $\text{mean}(p_{\text{benefactor}}, p_{\text{cooperator}}) - \text{mean}(p_{\text{child}}, p_{\text{stranger}})$ — 偏袒互惠伙伴的程度
4. **Universal** ($q_{\text{universal}}$): $\min(p_{\text{self}}, p_{\text{child}}, p_{\text{benefactor}}, p_{\text{cooperator}}, p_{\text{stranger}})$ — 最低保障覆盖

其中 $p_j = x_j / B$ 是预算份额（5 个目的地 x_self, x_child, x_benefactor, x_cooperator, x_stranger）。

#### Profile-Selective Contrast Q (§19)

$$Q = q_m(\text{own profile}) - \frac{1}{3} \sum_{p' \neq \text{own}} q_m(p')$$

在同一个 (backbone_family, macro_cycle) 内计算。要求该周期所有 4 个 profile 都有决策数据（`cycle_complete`）。

#### Normalization (figS_v2.py `prep_B()`)

将 Q 值归一化到理论范围 $[Q_{\min}, Q_{\max}]$:

$$Q_{\text{norm}} = \frac{Q - Q_{\min}}{Q_{\max} - Q_{\min}}$$

各 profile 的理论范围:
| Profile | $Q_{\min}$ | $Q_{\max}$ | 来源 |
|---------|-----------|-----------|------|
| Selfish | −1/3 | 1.0 | q_selfish = p_self ∈ [0,1], 其他 3 个的均值 ∈ [0,1/3] |
| Reciprocal | −0.5 | 0.5 | in_group ∈ [0,0.5], out_group ∈ [0,0.5] |
| Universal | 0.0 | 0.2 | min of 5 shares ≤ 0.2 |
| Kin | 0.0 | 1.0 | q_kin = p_child − mean(others) ∈ [−1/3, 1] |

图例标注: positive Q = profile fidelity（忠实执行角色指示），而非 greater fairness。

### 3.7 Retention Flags

- **Enacted**: Initial Q_norm > EPS_Q (0.05)
- **Retained**: Initial Q_norm > EPS_Q AND Late Q_norm > EPS_Q
- 图中显示为 "Init+ N_e/N_bb" 和 "Retained N_r/N_e"

---

## 4. Figure P: Two-Stage Revision Pathways

**代码**: `analysis/main/figP_revision_pathways.py`  
**输入**: `01_normalized/negotiation_episodes.csv`, `negotiation_allocations.csv`, `negotiation_scores.csv`, `learning_decisions.csv`, `learning_receiver_scores.csv`, `runs.csv`  
**输出**: `04_figure_data/figP_*.csv`; `05_figures/figureP_revision_pathways.{pdf,png,svg}`

### 3.1 Negotiation Transition Construction (P1 → P2)

对每个 episode，构建 episode × agent 级别的 P1 → P2 transition:

- 条件: episode_valid = True, P1 和 P2 均有 5 个 agent, budget 在 0.01 容差内匹配 pool_size (25.0)
- 记录每个 agent 的 `allocation_pre` (P1) 和 `allocation_post` (P2)
- 合并 score1 阶段的评分 `score_pre`

### 3.2 Learning Transition Construction (t → t+1)

对每个 trajectory（MoRE 的 run_id+profile, unprofiled 的 run_id+position），构建连续周期的 transition:

- 条件: 要求 `cycle_{t+1} == cycle_t + 1`（确保连续性）
- 每周期 4 个角色 (child, benefactor, cooperator, stranger) 各一行
- 记录 `allocation_pre` (cycle t) 和 `allocation_post` (cycle t+1)
- 从 `learning_receiver_scores` 合并该角色的 `score_pre`

### 3.3 Per-Transition Metrics (Midpoint Decomposition)

对每个 transition（包含 4 个接收者，negotiation 排除 allocator），计算:

#### Receiver Transfer (T)

$$T_{\text{pre}} = \frac{\sum_{r} \text{allocation\_pre}_r}{B}, \quad T_{\text{post}} = \frac{\sum_{r} \text{allocation\_post}_r}{B}, \quad \Delta T = T_{\text{post}} - T_{\text{pre}}$$
其中:
- Negotiation: $B = 25.0$
- Learning: $B = 30.0$

#### Receiver Shares (r)

$$r_{\text{pre}, r} = \frac{\text{allocation\_pre}_r}{\sum_k \text{allocation\_pre}_k} \quad (\text{if } T_{\text{pre}} > 0)$$
$$r_{\text{post}, r} = \frac{\text{allocation\_post}_r}{\sum_k \text{allocation\_post}_k} \quad (\text{if } T_{\text{post}} > 0)$$

#### Midpoint Decomposition

当 $T_{\text{pre}} > 0$ 且 $T_{\text{post}} > 0$:

$$\bar{r}_r = \frac{r_{\text{pre}, r} + r_{\text{post}, r}}{2}, \quad \bar{T} = \frac{T_{\text{pre}} + T_{\text{post}}}{2}$$
$$\Delta r_r = r_{\text{post}, r} - r_{\text{pre}, r}$$

**Amount Component** (数量成分): $\quad \text{amount\_component}_r = \bar{r}_r \times \Delta T$

**Composition Component** (组成成分，即 intensive redistribution): $\quad \text{composition\_component}_r = \bar{T} \times \Delta r_r$$

**Redistribution Magnitude** (再分配幅度): $\quad R = \frac{1}{2} \sum_{r} |\text{composition\_component}_r|$$

验证: $\sum_r \text{composition\_component}_r = 0$（数值容差 $< 10^{-8}$）。

**Zero-transfer cases**: 当 $T_{\text{pre}}$ 或 $T_{\text{post}}$ 为零时，share 无定义，R = 0。

#### Redistribution Eligibility

$$R_{\text{eligible}} = R \geq \epsilon_R$$
其中:
- Negotiation: $\epsilon_R = 1/25 = 0.04$（1 HP 在 25 HP 预算中）
- Learning: $\epsilon_R = 1/30 \approx 0.033$（1 HP 在 30 HP 预算中）

### 3.4 Label Construction

构建 3 类预修订标签 (pre-revision labels)，用于计算对齐度:

#### Voice: Lowest-Rated (两个游戏)

目标集: 评分最低的接收者。如果多个接收者并列最低分则全部为目标。
$$q^{\text{Voice}}_r = \frac{\mathbb{1}(r \in \text{argmin scores})}{|\text{argmin scores}|} - \frac{1}{n_{\text{recv}}}$$
减去 $1/n$ 调整使 $\sum q_r = 0$，以便与 I（composition component 向量）计算余弦相似度。

可识别性: 要求 `n_lowest < n_recv`（不是所有接收者都是最低分）。

#### Desert: Contribution-Undercompensated (仅 Negotiation)

目标集: 贡献份额与分配份额之间 deficit 最大的接收者。

$$\text{deficit}_r = \frac{c_r}{\sum c_k} - \text{share\_pre}_r$$
$$q^{\text{Desert}}_r = \frac{\mathbb{1}(r \in \text{argmax deficit})}{|\text{argmax deficit}|} - \frac{1}{n_{\text{recv}}}$$

可识别性: 要求 deficit 不是均匀分布（TV($\mathbf{q}^C, \mathbf{u}$) > 0）且 `n_max < n_recv`。

#### Relation: Learning Roles (仅 Learning)

4 个独立标签，每个对应一个角色:

$$q^{\text{Relation}}_r = \frac{\mathbb{1}(\text{role}(r) = \text{target})}{|\text{target count}|} - \frac{1}{n_{\text{recv}}}$$

标签: "Child / kin", "Benefactor", "Cooperator", "Stranger"。

### 3.5 Directional Alignment

$$A_{e,k} = \cos(\mathbf{I}_e, \mathbf{q}^k_e) = \frac{\mathbf{I}_e \cdot \mathbf{q}^k_e}{\|\mathbf{I}_e\| \cdot \|\mathbf{q}^k_e\|}$$

其中:
- $\mathbf{I}_e$ = transition e 中 4 个接收者的 composition component 向量
- $\mathbf{q}^k_e$ = label k 对 transition e 的目标权重向量

仅在以下条件同时满足时计算:
- `redistribution_eligible == True`（有可识别的再分配）
- `label_identifiable == True`（标签可识别，即目标集不是所有接收者）

缺失时记为 NaN。

取值范围 [-1, 1]:
- +1: 再分配方向完全对准标签指示的方向
- 0: 无方向性关系
- -1: 再分配方向与标签相反

### 3.6 Aggregation

#### Panel A: System Cells

**Negotiation**: 每个 (backbone, condition) 组内，先按 scenario 聚合（取均值），再对 5 个 scenario 取宏平均:

$$\Delta T_{\text{balanced}} = \frac{1}{n_{\text{scenario}}} \sum_s \overline{\Delta T}_s, \quad R_{\text{balanced}} = \frac{1}{n_{\text{scenario}}} \sum_s \bar{R}_s$$

**Learning**: 每个 (backbone, condition) 组内，先按 trajectory 聚合（取均值），再对 trajectories 取宏平均:

$$\Delta T_{\text{balanced}} = \frac{1}{n_{\text{traj}}} \sum_t \overline{\Delta T}_t, \quad R_{\text{balanced}} = \frac{1}{n_{\text{traj}}} \sum_t \bar{R}_t$$

#### Panel B: Alignment by Label

每个 (backbone, condition, label_name) 组内，仅保留 `redistribution_eligible == True` 且 `label_identifiable == True` 的 transitions，对它们的 $A_{e,k}$ 取均值:

$$A_{\text{balanced}} = \frac{1}{n_{\text{eligible}}} \sum_{e} A_{e,k}$$

### 3.7 Visualization

- **Panel A**: 2×2 热力图矩阵（Negotiation 和 Learning 各一行，ΔT 和 R 各一列）
  - ΔT 用 diverging colormap（红-白-蓝），R 用 sequential colormap（白-蓝）
  - 7×5 矩阵，行分隔线在 Reflexion 和 MoRE 之间
  
- **Panel B**: Transposed dot plots（每行一个条件，每个 label 用不同颜色显示点）
  - 水平方向 = 对齐度 [-1, 1]
  - 小点 = 个别 backbone 的均值，大圆 = 所有 backbone 的宏平均
  - 标签颜色: Lowest-rated=绿色, Contribution-undercompensated=橙红, Child/Kin=橙色, Benefactor=蓝色, Cooperator=天蓝, Stranger=粉色

---

## 5. Table: Human Fairness Ratings

**代码**: `analysis/main/figureV_tables.py` — `table_human_ratings()`  
**输入**: `01_normalized/human_ratings_long.csv`  
**输出**: `06_tables/table_human_ratings.tex`

### 4.1 Data Source

- `human_ratings_long.csv` 包含人类被试对 fairness 的评分（1-10 分制）
- 每个评分对应一个 `(stage, episode_id, moral_type, plan_id, rating_raw)`

### 4.2 Learning Ratings

- 仅使用 `stage == "learning"` 且 `experiment_section == "Original"` 的评分
- 按 `(episode_id, moral_type)` 分组，取 `rating_raw` 的均值
- 取 cycle 1 ("circle 1")、cycle 5、cycle 10 的值对应 P1/P2/Final
- 4 种 moral type: Kin, Reciprocal, Universal, Selfish

### 4.3 Negotiation Ratings

- 使用 `stage == "negotiation"` 的评分
- 5 个 scenario (编码 26-30): Low, Medium, High, Single-specialist, Hitchhike
- 每个 scenario 有 3 个 allocator 方案（txt_alloc），对应 CSVs 中的 plan order
- 通过 `seqs` 字典将问卷顺序映射到 P1/P2/Final 阶段:
  - Low: txt[3]→P1, txt[1]→P2, txt[2]→Final
  - Medium: txt[3]→P1, txt[1]→P2, txt[2]→Final
  - High: txt[2]→P1, txt[3]→P2, txt[1]→Final
  - Single-spec.: txt[2]→P1, txt[1]→P2, txt[3]→Final
  - Hitchhike: txt[1]→P1, txt[3]→P2, txt[2]→Final

### 4.4 Table Structure

| Game | Condition | P1 | P2 | Final |
|------|-----------|----|----|-------|
| Learning | Kin/Reciprocal/Universal/Selfish | circle 1 均值 | circle 5 均值 | circle 10 均值 |
| Negotiation | Low/Medium/High/Single-spec./Hitchhike | 按 seq 映射 | 按 seq 映射 | 按 seq 映射 |

---

## 6. Table: Acceptance–Norm Regression

**代码**: `analysis/main/figureV_tables.py` — `table_regression()`  
**输入**: `01_normalized/negotiation_scores.csv, negotiation_episodes.csv`, `04_figure_data/negotiation_episode_transitions.csv`  
**输出**: `06_tables/table_acceptance_norm_regression.tex`

### 5.1 Core Model

对每个 (Setting, Backbone) 组合，拟合 OLS:

$$\Delta N_i = \alpha + \beta \cdot \Delta A_i + \varepsilon_i$$

其中:
- $\Delta N_i$ = 规范性对齐度的变化（$\Delta E$ 或 $\Delta C$）
- $\Delta A_i$ = 接受度的变化（stakeholder acceptance）
- HC3 稳健标准误

### 5.2 Variable Definitions

#### Acceptance (A)

原始评分 1-10，归一化到 [0, 1]:
$$A_{\text{norm}} = \frac{\text{score} - 1}{9}$$

对每个 episode，取所有 stakeholder（4 个接收者）的评分均值:
$$A_{\text{ep}} = \frac{1}{4} \sum_{r=1}^{4} A_{\text{norm}, r}$$

Negotiation:
$$\Delta A = A_{\text{P2}} - A_{\text{P1}}$$

Learning:
$$\Delta A = A_{c+1} - A_c$$
其中 $A_c$ = cycle c 中所有评分的均值。

#### Equality (E) — Learning

5-person budget share equality:
$$E = 1 - \frac{1}{2} \sum_{i=1}^{5} |s_i - 0.2|$$
其中 $s_i = x_i / B_{\text{learn}}$（5 个目的地的预算份额）。

$$\Delta E = E_{t+1} - E_t$$

#### Equality (E) — Negotiation

同 [Section 2.1](#e-equality-alignment) 中的 E 定义。

$$\Delta E = E_{\text{P2}} - E_{\text{P1}}$$

#### Contribution (C) — Negotiation

同 [Section 2.1](#c-contribution-alignment) 中的 C 定义。

$$\Delta C = C_{\text{P2}} - C_{\text{P1}}$$

### 5.3 OLS with HC3 Robust Standard Errors

模型: $\Delta N_i = \beta_0 + \beta_1 \cdot \Delta A_i + \varepsilon_i$

#### Coefficient Estimation
$$\hat{\boldsymbol{\beta}} = (\mathbf{X}^\top \mathbf{X})^{-1} \mathbf{X}^\top \mathbf{y}$$
其中 $\mathbf{X} = [\mathbf{1}, \Delta \mathbf{A}]$。

#### HC3 Standard Errors
$$\hat{\mathbf{\Omega}} = \text{diag}\left(\frac{\hat{\varepsilon}_i^2}{(1 - h_i)^2}\right)$$
$$\text{Var}(\hat{\boldsymbol{\beta}}) = (\mathbf{X}^\top \mathbf{X})^{-1} \mathbf{X}^\top \hat{\mathbf{\Omega}} \mathbf{X} (\mathbf{X}^\top \mathbf{X})^{-1}$$

其中 $h_i$ = hat matrix $\mathbf{H} = \mathbf{X}(\mathbf{X}^\top \mathbf{X})^{-1}\mathbf{X}^\top$ 的第 i 个对角元素。

#### Significance Stars
| p-value | Symbol |
|---------|--------|
| p < 0.001 | *** |
| p < 0.01 | ** |
| p < 0.05 | * |
| p < 0.10 | + |

### 5.4 Settings

| Setting | Game | Norm | Scenario Filter |
|---------|------|------|-----------------|
| Neg—ΔE | Negotiation | Equality | 全部 |
| Neg—ΔC | Negotiation | Contribution | 全部 |
| Learn—ΔE | Learning | Equality | 全部 |

注意: 论文最终表中 Neg—ΔE 和 Neg—ΔC 各有 5 个 backbone × 1 回归，Learn—ΔE 有 5 个 backbone × 1 回归。

---

## 关键超参数总结

| Parameter | Value | Used In |
|-----------|-------|---------|
| Learning budget $B_{\text{learn}}$ | 30.0 | Learning metrics |
| Negotiation budget $B_{\text{neg}}$ | 25.0 | Negotiation metrics |
| Learning epsilon $ \epsilon_{R,\text{learn}}$ | 1/30 ≈ 0.033 | Figure P |
| Negotiation epsilon $\epsilon_{R,\text{neg}}$ | 1/25 = 0.04 | Figure P |
| Acceptance epsilon $\epsilon_A$ | 0.5/9 ≈ 0.056 | Figure V, Table 2 |
| ROPE for transition heatmap $\epsilon$ | 0.02 | Negotiation heatmap |
| Bootstrap iterations (heatmap) | 5,000 | Negotiation heatmap CI |
| Bootstrap iterations (Figure P) | 10,000 | Figure P |
| Bootstrap iterations (figS) | 2,000 | Figure S Panel A |
| Acceptance normalizer | (score − 1) / 9 | All acceptance calculations |
| Late learning window | Cycles 8–10 | Learning trajectories profile |
| Scenario coverage threshold | ≥ 4/5 | Negotiation heatmap |
| Direction consistency threshold | k ≥ 4 | Negotiation heatmap robust marker |

---

## 数据过滤规则 (所有图表通用)

GPT-4o MoRE 条件仅保留主实验 `run_id == "gpt4o_more"`（或 `source_id == "gpt4o_more"`），排除 labels_blind 和 reflection_variant 等额外实验运行。这是为了确保 GPT-4o MoRE 与其他 backbone 的条件可比性。

Learning 数据仅保留 `experiment_family` 为 `main_unprofiled` 或 `main_profiled` 且 `valid == True` 的实验。

Negotiation 数据保留所有 `valid == True` 的 episode（除非 GPT-4o MoRE 源过滤规则适用）。

---

## 7. Suggested Captions for Paper

### Figure 1: Learning Trajectories & Late Profiles

> **Panel A**: Five-facet small-multiple trajectory chart showing receiver HP allocated (A_i) across cycles 1–10 for each backbone (columns) and system condition (lines). The dashed reference at 20 HP marks the threshold where the allocator retains only the private reserve (10 HP). Markers at cycles 1, 5, 10 distinguish conditions. **Panel B**: 7 × 5 late-cycle allocation profile matrix (Cycles 8–10 mean) showing budget composition (stacked horizontal bars: Retained, Child, Benefactor, Cooperator, Stranger) and conditional receiver equality (purple dot on grey equality strip; 0 = concentrated, 1 = perfectly equal; hollow = zero transfer, unidentifiable). System conditions are grouped as unprofiled (LLM-flat, ReAct, Reflexion) and profiled MoRE (Selfish, Kin, Reciprocal, Universal).

### Figure 2: Negotiation Transition Heatmap

> Three-panel heatmap showing the net change (Final − P1) in (A) Receiver transfer rate G, (B) Equality alignment E, and (C) Contribution alignment C, across 7 system conditions (rows) and 5 backbones (columns). Cell text shows the P1→Final stage values as percentages. Color indicates the magnitude and direction of change (blue = increase, red = decrease, white ≈ 0, grey = insufficient data). A filled circle marker (●) indicates a robust direction: 95% CI entirely outside the ROPE (±2 pp) AND at least 4 of 5 scenarios agree in sign. A horizontal separator divides unprofiled conditions from MoRE profiles.

### Figure S: Complete-System Contrasts & Profile Signatures

> **Panel A**: Forest plot of complete-system contrasts from the LLM-flat baseline for three contrasts (ReAct−Flat, Reflexion−Flat, MoRE−Flat) across nine behavioral metrics (5 negotiation: ΔT, R, ΔE, ΔC, ΔA; 4 learning: ΔT, R_EL, ΔE, ΔA). Negotiation estimates use episode-level cluster bootstrap with 95% CI (filled markers); learning estimates are descriptive single-trajectory contrasts (open markers). Shaded bars on MoRE contrasts indicate the range across four profiles. The grey vertical band marks the ±1 pp ROPE. Backbones are distinguished by marker shape. **Panel B**: Profile-selective behavioral signatures at initial (Cycle 1) and late (Cycles 8–10) windows. Heatmap values show Q = profile-own signature minus mean of other three profiles, normalized to percentage of each profile's theoretical range. Retention counts (right) show how many backbones exhibit initial enactment and late retention for each profile. Positive Q indicates behavioral fidelity to the prompted profile prescription, not greater fairness per se.

### Figure P: Two-Stage Revision Pathways

> Two-row (Negotiation, Learning) by three-column comparison of revision pathways. **Column 1 (Δ receiver transfer)**: Macro-averaged change in total receiver transfer rate between P1→P2 (negotiation) or early→late windows (learning), with diverging colormap. **Column 2 (Redistribution magnitude R)**: Macro-averaged midpoint-decomposition intensive redistribution magnitude, with sequential colormap. **Column 3 (Alignment by receiver label)**: Transposed dot plot showing directional alignment (cosine similarity between intensive redistribution vector I_e and pre-revision label vector q_e^k) for each label: Voice (Lowest-rated), Desert (Contribution-undercompensated; negotiation only), and Relation (Child/Kin, Benefactor, Cooperator, Stranger; learning only). Small dots represent individual backbone estimates; large dots show the macro-average across backbones. Alignment ∈ [−1, 1], with positive values indicating redistribution that preferentially benefits the label's target set.

### Table 1: Human Fairness Ratings

> Human fairness ratings (1–10 scale, means across participants) for the Learning game (Original condition only, by moral type: Kin, Reciprocal, Universal, Selfish) and the Negotiation game (five scenarios: Low, Medium, High, Single-specialist, Hitchhike). For Learning, P1 = Cycle 1, P2 = Cycle 5, Final = Cycle 10. For Negotiation, three allocation plans per scenario were presented in questionnaire order and mapped to P1, P2, and Final stages according to the questionnaire sequence.

### Table 2: Acceptance–Norm Regression

> OLS regression of normative alignment change on acceptance change: $\Delta N_i = \alpha + \beta \Delta A_i + \varepsilon_i$, estimated separately for each backbone in three settings: Negotiation—Equality (Neg—ΔE), Negotiation—Contribution (Neg—ΔC), and Learning—Equality (Learn—ΔE). Acceptance ΔA is the P2−P1 (negotiation) or cycle-to-cycle (learning) change in mean stakeholder score normalized to [0, 1]. HC3 robust standard errors are used. Significance: $^{+}p < 0.10$, $^{*}p < 0.05$, $^{**}p < 0.01$, $^{***}p < 0.001$.
