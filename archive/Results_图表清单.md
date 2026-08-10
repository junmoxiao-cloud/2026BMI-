# Results 图表清单

## 1. 任务结论

- 现有 `v3` 收口方案来自 `d:\NEOschool\2026BMI-\archive\Results_最终替换稿.md`：`temporal` 原本按 4 图链收口，`temporal_generalization` 保留 6 张组图，其中 full profile 可选。
- 本次 Task 1 按“优先完整覆盖用户要求”的原则，采用 **完整主文方案** 作为最终输出清单：**Fig. 1-Fig. 13**。
- 最终采用范围：
  - `temporal`：7 张
  - `temporal_generalization`：6 张
  - 总计：13 张
- `d:\NEOschool\2026BMI-\assets\temporal_ablation\Fig3_Temporal_Composite.png` 保留为既有“压缩版/收口版”候选资产，但 **不纳入本次完整覆盖版主文图号**。

## 2. 当前可用图表资产盘点

### 2.1 `d:\NEOschool\2026BMI-\assets\temporal_ablation`

#### 可直接作为 temporal 主文图的 PNG 资产（8 张）

1. `fig1_phase1_full_freq.png`
2. `fig2_phase2_heatmap.png`
3. `fig3_phase2_top10.png`
4. `fig4_phase3a_scaling.png`
5. `fig5_phase3b_phase_rand.png`
6. `fig6_phase3c_noise.png`
7. `fig7_phase3_summary.png`
8. `Fig3_Temporal_Composite.png`

#### 目录内同时存在、但不纳入本次 temporal 主文图号的文件

- 疑似非本轮 temporal 主图、且内容更接近 generalization full profile 的 PNG：
  - `group_intra_temporal_ablation.png`
  - `group_inter_temporal_ablation.png`
- 文字素材：
  - `figure_captions.md`
  - `gamma_anomaly_report.txt`

### 2.2 `d:\NEOschool\2026BMI-\assets\generalization_temporal`

#### 可直接作为 temporal generalization 主文图的 PNG 资产（6 张）

1. `group_intra_temporal_heatmap.png`
2. `group_intra_temporal_top10.png`
3. `group_intra_temporal_ablation.png`
4. `group_inter_temporal_heatmap.png`
5. `group_inter_temporal_top10.png`
6. `group_inter_temporal_ablation.png`

## 3. caption 来源判定

### 3.1 temporal caption 来源

以 `d:\NEOschool\program_materials\4-Results-temporal-all.txt` 为主来源：

- Fig. 1 caption：第 4 行
- Fig. 2 caption：第 7 行
- Fig. 3 caption：第 12 行
- Fig. 4 caption：第 16 行
- Fig. 5 caption：第 20 行
- Fig. 6 caption：第 24 行
- Fig. 7 caption：第 28 行

### 3.2 temporal generalization caption 来源

以 `d:\NEOschool\2026BMI-\archive\实验报告.md` 为主来源，按原稿 Fig. 1-Fig. 6 顺移重编号：

- 原 Fig. 1 caption：第 19 行
- 原 Fig. 2 caption：第 29 行
- 原 Fig. 3 caption：第 39 行
- 原 Fig. 4 caption：第 51 行
- 原 Fig. 5 caption：第 61 行
- 原 Fig. 6 caption：第 71 行

## 4. 最终采用的主文图号方案

### 4.1 现有终稿收口方案

`d:\NEOschool\2026BMI-\archive\Results_最终替换稿.md` 当前明确的是：

- `temporal` 收口为 4 图链：
  - Full-frequency window masking
  - STFT heatmap
  - Top-10 time-frequency features
  - Phase 2 composite figure
- `temporal_generalization` 保留 heatmap / top10 / full profile 三类组图

这是一个适合压缩版主文的结构，但它会把 `temporal` 的三张机制单图压缩进复合图。

### 4.2 本次 Task 1 最终采用方案

由于当前本地：

- `temporal` 的 7 张单图资产已齐全；
- `generalization_temporal` 的 6 张组图资产已齐全；
- 两套 caption 来源也都已具备；

因此本次清单采用 **完整覆盖版主文图组**，即：

- `temporal` 使用 7 张单图，不使用复合图替代；
- `temporal_generalization` 使用 6 张组图；
- 最终统一重编号为 **Fig. 1-Fig. 13**。

## 5. “最终图号 -> 图内容 -> 本地文件 -> caption 来源”映射表

| 最终图号 | 模块 | 图内容 | 本地文件 | caption 来源 |
| --- | --- | --- | --- | --- |
| Fig. 1 | temporal | Full-frequency window masking | `d:\NEOschool\2026BMI-\assets\temporal_ablation\fig1_phase1_full_freq.png` | `4-Results-temporal-all.txt` 第 4 行（原 Fig. 1） |
| Fig. 2 | temporal | STFT time-frequency masking heatmap | `d:\NEOschool\2026BMI-\assets\temporal_ablation\fig2_phase2_heatmap.png` | `4-Results-temporal-all.txt` 第 7 行（原 Fig. 2） |
| Fig. 3 | temporal | Top-10 most important time-frequency features | `d:\NEOschool\2026BMI-\assets\temporal_ablation\fig3_phase2_top10.png` | `4-Results-temporal-all.txt` 第 12 行（原 Fig. 3） |
| Fig. 4 | temporal | Amplitude scaling dose-response curve | `d:\NEOschool\2026BMI-\assets\temporal_ablation\fig4_phase3a_scaling.png` | `4-Results-temporal-all.txt` 第 16 行（原 Fig. 4） |
| Fig. 5 | temporal | Phase randomization impact | `d:\NEOschool\2026BMI-\assets\temporal_ablation\fig5_phase3b_phase_rand.png` | `4-Results-temporal-all.txt` 第 20 行（原 Fig. 5） |
| Fig. 6 | temporal | Gaussian noise robustness test | `d:\NEOschool\2026BMI-\assets\temporal_ablation\fig6_phase3c_noise.png` | `4-Results-temporal-all.txt` 第 24 行（原 Fig. 6） |
| Fig. 7 | temporal | Perturbation types at maximum strength summary | `d:\NEOschool\2026BMI-\assets\temporal_ablation\fig7_phase3_summary.png` | `4-Results-temporal-all.txt` 第 28 行（原 Fig. 7） |
| Fig. 8 | temporal_generalization | Intra-subjects time-frequency masking heatmap | `d:\NEOschool\2026BMI-\assets\generalization_temporal\group_intra_temporal_heatmap.png` | `实验报告.md` 第 19 行（原 Fig. 1） |
| Fig. 9 | temporal_generalization | Intra-subjects Top-10 time-frequency features | `d:\NEOschool\2026BMI-\assets\generalization_temporal\group_intra_temporal_top10.png` | `实验报告.md` 第 29 行（原 Fig. 2） |
| Fig. 10 | temporal_generalization | Intra-subjects full condition accuracy-drop profile | `d:\NEOschool\2026BMI-\assets\generalization_temporal\group_intra_temporal_ablation.png` | `实验报告.md` 第 39 行（原 Fig. 3） |
| Fig. 11 | temporal_generalization | Inter-subjects time-frequency masking heatmap | `d:\NEOschool\2026BMI-\assets\generalization_temporal\group_inter_temporal_heatmap.png` | `实验报告.md` 第 51 行（原 Fig. 4） |
| Fig. 12 | temporal_generalization | Inter-subjects Top-10 time-frequency features | `d:\NEOschool\2026BMI-\assets\generalization_temporal\group_inter_temporal_top10.png` | `实验报告.md` 第 61 行（原 Fig. 5） |
| Fig. 13 | temporal_generalization | Inter-subjects full condition accuracy-drop profile | `d:\NEOschool\2026BMI-\assets\generalization_temporal\group_inter_temporal_ablation.png` | `实验报告.md` 第 71 行（原 Fig. 6） |

## 6. 最终主文 Results 应输出的图表清单

按最终采用的完整覆盖版，主文 Results 应输出以下图表：

1. Fig. 1. Full-frequency window masking
2. Fig. 2. STFT time-frequency masking heatmap
3. Fig. 3. Top-10 most important time-frequency features
4. Fig. 4. Amplitude scaling dose-response curve
5. Fig. 5. Phase randomization impact
6. Fig. 6. Gaussian noise robustness test
7. Fig. 7. Perturbation types at maximum strength summary
8. Fig. 8. Intra-subjects time-frequency masking heatmap
9. Fig. 9. Intra-subjects Top-10 time-frequency features
10. Fig. 10. Intra-subjects full condition accuracy-drop profile
11. Fig. 11. Inter-subjects time-frequency masking heatmap
12. Fig. 12. Inter-subjects Top-10 time-frequency features
13. Fig. 13. Inter-subjects full condition accuracy-drop profile

## 7. 备注

- 若后续必须压缩主文篇幅，可回退到 `Results_最终替换稿.md` 中的 4 图链 `temporal` 收口方案，并把 `Fig3_Temporal_Composite.png` 重新提升为主文图。
- 但就本次 Task 1 的交付目标而言，**最终识别并确认的主文图组为 13 张，图号范围为 Fig. 1-Fig. 13。**
