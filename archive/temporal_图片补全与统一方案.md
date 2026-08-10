# temporal 图片补全与统一方案

## 1. 判断基线

基于当前仓库内容，`temporal` 相关图片并不是“数据层面缺图”，而是“论文主文层面的图组还未收口”：

- `temporal_ablation` 已有三张 Phase 2 扰动曲线：
  - `fig3_amplitude_scaling.png`
  - `fig4_phase_randomization.png`
  - `fig5_noise_injection.png`
- 同时已有一张极值汇总图：
  - `fig6_phase2_summary.png`
- 另外还存在一张面向论文收口的复合图候选：
  - `Fig3_Temporal_Composite.png`
- `generalization_temporal` 当前是稳定的“三联结构”：`heatmap + top10 + full profile`，且 intra/inter 各一组。

因此，真正需要补全的不是“再做一类新实验图”，而是给 `temporal` 的 Phase 2 在论文主文中确定一个明确、统一、可落稿的呈现方案。

## 2. 关于“是否需要补一张与三种操作呼应的图”

**结论：需要。**

但这里的“补一张”应理解为：

- 在 `v3` Results 主文中，必须有一张图明确承接 Amplitude Scaling / Phase Randomization / Gaussian Noise Injection 三种操作；
- 不建议让正文只保留文字描述，而把三种机制完全散落在附属材料或历史报告里。

原因有两点：

1. `Phase 2` 在 Results 中承担的是“机制解释”角色，不只是补充现象。没有专门图，正文会从 `heatmap/top10` 直接跳到机制结论，证据链不完整。
2. `generalization` 目前的图组是完整闭环的，而 `temporal` 若缺少对三种扰动的图面回应，会在章节结构上显得轻重失衡。

## 3. 推荐方案：主文采用单张复合图

**主文推荐：单张复合图。**

**不推荐主文直接保留“三张扰动图 + 一张 summary 图”共四张。**

### 3.1 推荐形式

建议把 `Phase 2` 收敛为一张复合图，优先采用 2x2 结构：

- Panel A: Amplitude Scaling
- Panel B: Phase Randomization
- Panel C: Gaussian Noise Injection
- Panel D: Summary（极值或代表参数下的横向比较）

如果版面更紧，可以退一步为 1x3 结构，仅保留 A/B/C 三个子图，把 summary 内容并入图注或正文。

### 3.2 为什么推荐单张复合图

1. 三种扰动回答的是同一个问题：模型依赖的是振幅、相位还是抗噪结构。它们属于同一证据单元，分成四个独立图会把论证拆得过碎。
2. `v3` Results 还要容纳 `generalization` 的 6 张图，主文图数已经偏多。继续为 `temporal Phase 2` 占 4 张图，版面代价过高。
3. 单张复合图更容易与 `generalization` 的图组形成层级对应：
   - `temporal`: 核心现象图 + 机制解释图
   - `generalization`: 组水平分布图 + 排序图 + 全条件图
4. 仓库里已经存在 `Fig3_Temporal_Composite.png` 这一路线，说明当前工程也更接近“主文收口到复合图”的方向。

### 3.3 对现有三张扰动图和 summary 图的处理

**建议保留现有三张扰动图 + 一张 summary 图，但定位调整为：**

- `archive` / 溯源材料 / 补充材料继续保留；
- 主文 Results 不再四张全部展开；
- 主文只放一张复合图。

换言之，**最终推荐不是删除三张单图，而是把它们从“主文图”降级为“证据链资产”。**

## 4. temporal 与 generalization 的时间窗口标注统一方案

### 4.1 统一命名规则

所有 `temporal` 与 `generalization` 图，统一使用：

- `T0`
- `T1`
- `T2`
- `T3`
- `T4`

不再在坐标轴上直接写长串毫秒范围加文献说明。

### 4.2 毫秒范围的标准映射

- `T0 = 0-52 ms`
- `T1 = 52-152 ms`
- `T2 = 152-300 ms`
- `T3 = 300-500 ms`
- `T4 = 500-800 ms`

### 4.3 首次定义出现位置

**首次完整定义建议放在 temporal 部分第一张含时间窗坐标的主图图注中。**

最合适的位置是：

- `temporal` 第一张热力图图注，或
- 紧接该图之前的 Results 首段。

推荐写法：

> T0-T4 denote 0-52, 52-152, 152-300, 300-500, and 500-800 ms, respectively.

之后的 `generalization` 图组统一复用 `T0-T4`，不再重复写长定义。若担心单图脱离正文后无法独立阅读，可仅在 `generalization` 第一张 heatmap 图注补一句：

> Time-window labels follow the same T0-T4 definitions used in the temporal ablation figures.

### 4.4 坐标轴显示建议

建议统一为：

- Y 轴：`T0`, `T1`, `T2`, `T3`, `T4`
- X 轴：`delta`, `theta`, `alpha`, `beta`, `low-gamma`, `gamma`, `high-gamma`

频段的 Hz 范围可以保留在图注首次定义，或仅在最关键的第一张热力图中保留一次；不要在所有图上重复堆叠。

## 5. 热力图坐标轴旁的文献引用是否应删除

**结论：应删除。**

当前做法包括这类信息：

- 时间窗标签里直接写 `V1 peak 101ms`、`N170/Thorpe 152ms`
- 标题里写 `Cichy 2014 / Thorpe 1996 time windows`
- X 轴标题里写 `Fries 2015: gamma=feedforward, beta=feedback`

这类写法更像汇报型幻灯片，不像论文主文中的正式图。

### 5.1 删除理由

1. **坐标轴职责应是变量命名，不是文献综述。** 轴标签里塞参考依据，会削弱图面语义的纯度。
2. **视觉负担偏重。** 热力图本身已经有数值、显著性边框、色条，继续叠加文献说明会让图面显得拥挤。
3. **论文规范上，引用更适合放在图注或正文。** 读者通常在 caption 或 Results/Methods 中理解这些定义依据，而不是在坐标轴上读取参考文献。

### 5.2 替代放置位置

建议分两层迁移：

1. **主迁移位置：图注**
   - 在 `temporal` 第一张热力图图注中说明：
     - `T0-T4` 的毫秒范围；
     - 时间窗依据 `Cichy 2014` 和 `Thorpe 1996`；
     - 频段划分与功能解释参考 `Fries 2015`。
2. **次迁移位置：正文 / Methods**
   - 在 `Temporal ablation tests` 方法段中保留更完整的文献归因与神经科学解释；
   - Results 中只保留与当前图面直接相关的最简一句。

### 5.3 不建议迁移到的位置

不建议把文献引用继续留在：

- 坐标轴标签
- 图标题第二行
- 单元格注释文本

这些位置都会继续造成“图面信息过载”。

## 6. 对 v3 Results 的具体落稿建议

### 6.1 temporal 图组建议收口为

建议主文中的 `temporal` 图组按以下层级组织：

1. `Full-frequency window masking` 或等价时间窗总体图
2. `STFT heatmap`
3. `Top-10 time-frequency features`
4. `Phase 2 composite figure`

其中第 4 项就是本次建议补上的“与三种操作呼应的图”。

### 6.2 generalization 图组保持不变，但统一标签

`generalization_temporal` 的 intra/inter 两组 `heatmap + top10 + full profile` 可以保留；仅做两项统一：

- 时间窗全部改成 `T0-T4`
- 删除标题和坐标轴中的文献引用，把依据移到图注或正文

## 7. 最终建议汇总

### 7.1 关于“缺失图”

- **需要补。**
- 但补的是**主文层面的 Phase 2 复合图**，不是再新增一类实验。
- **主文推荐单张复合图；三张扰动图 + 一张 summary 图继续保留为 archive / supplementary 证据。**

### 7.2 关于“坐标轴文献引用”

- **应删除。**
- 坐标轴和标题只保留变量名称与统计语义。
- 文献依据迁移到：
  - `temporal` 第一张热力图图注
  - 对应 Results 首段或 Methods 的 temporal 定义段

## 8. 后续执行点（供下一步改图时使用）

若后续继续落地到绘图脚本，应同步修改：

- `d:\NEOschool\2026BMI-\scripts\temporal_ablation\ablation_visualize.py`
- `d:\NEOschool\2026BMI-\scripts\temporal_ablation\plot_generalization_temporal.py`

重点调整项：

- `TW_LABELS` 从 `52-152ms (V1 peak 101ms)` 改为纯 `T1`
- 删除标题中的 `Cichy 2014 / Thorpe 1996`
- 删除 X 轴中的 `Fries 2015: ...`
- 把时间窗和频段解释迁移到 caption 文本
