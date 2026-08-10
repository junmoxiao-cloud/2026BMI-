# Results 最终交付

## 1. 最终图号清单

| 最终图号 | 模块 | 图内容 | 图片文件 |
| --- | --- | --- | --- |
| Fig. 1 | temporal | Full-frequency temporal window masking | `results_final_figures/fig1_phase1_full_freq.png` |
| Fig. 2 | temporal | STFT time-frequency masking heatmap | `results_final_figures/fig2_phase2_heatmap.png` |
| Fig. 3 | temporal | Top-10 most important time-frequency features | `results_final_figures/fig3_phase2_top10.png` |
| Fig. 4 | temporal | Amplitude scaling dose-response curve | `results_final_figures/fig4_phase3a_scaling.png` |
| Fig. 5 | temporal | Phase randomization impact | `results_final_figures/fig5_phase3b_phase_rand.png` |
| Fig. 6 | temporal | Gaussian noise robustness test | `results_final_figures/fig6_phase3c_noise.png` |
| Fig. 7 | temporal | Perturbation comparison at maximum strength | `results_final_figures/fig7_phase3_summary.png` |
| Fig. 8 | temporal_generalization | Intra-subject time-frequency masking heatmap | `results_final_figures/group_intra_temporal_heatmap.png` |
| Fig. 9 | temporal_generalization | Intra-subject Top-10 time-frequency features | `results_final_figures/group_intra_temporal_top10.png` |
| Fig. 10 | temporal_generalization | Intra-subject full condition accuracy-drop profile | `results_final_figures/group_intra_temporal_ablation.png` |
| Fig. 11 | temporal_generalization | Inter-subject time-frequency masking heatmap | `results_final_figures/group_inter_temporal_heatmap.png` |
| Fig. 12 | temporal_generalization | Inter-subject Top-10 time-frequency features | `results_final_figures/group_inter_temporal_top10.png` |
| Fig. 13 | temporal_generalization | Inter-subject full condition accuracy-drop profile | `results_final_figures/group_inter_temporal_ablation.png` |

## 2. 最终版 Results 正文

## 1. Temporal

### 1.1 Full-frequency temporal masking identifies an early processing bottleneck

Full-frequency window masking first established a clear temporal hierarchy for NeuroBridge decoding (Fig. 1). Masking the earliest visual window `T1` (52-152 ms) produced the largest performance loss (`ΔTop-1 = 0.190`), followed by the object-recognition window `T2` (152-300 ms, `Δ = 0.140`), whereas later windows contributed substantially less. This pattern indicates that the model relies primarily on the first 300 ms of post-stimulus processing, with the earliest visual stage acting as the dominant temporal bottleneck and later cognitive-stage activity providing only limited incremental decoding value.

### 1.2 STFT masking localizes the dominant time-frequency bins

The finer-grained STFT masking analysis showed that this temporal dependence was not broadly distributed across the full `5 x 7` time-frequency grid. In the heatmap view (Fig. 2), the largest impairments were concentrated in `T1 x alpha` and `T2 x beta`, while most other bins remained comparatively weak. The same pattern is reinforced by the ranked Top-10 view (Fig. 3), in which `T1 x alpha` and `T2 x beta` emerged as the two dominant conditions and were also the only combinations that survived the stricter FDR-corrected threshold. By contrast, all three gamma sub-bands stayed near zero across time windows, arguing against a broadband or gamma-dominant decoding strategy.

Read together, Figs. 2-3 support a sparse temporal-frequency interpretation rather than a diffuse one. The model appears to depend on an early alpha-related component followed by a later beta-related component, with a sharp falloff outside these leading bins. This evidence narrows the mechanism from a general early-window effect to a specific early-to-mid latency sequence carried by a limited set of low-frequency features.

### 1.3 Targeted perturbations distinguish amplitude, phase, and noise sensitivity

Targeted perturbation analyses then clarified the functional role of these dominant bins. In the amplitude-scaling experiment (Fig. 4), suppressing `T1 x alpha` did not damage performance and could even produce a slight improvement, whereas artificial enhancement degraded accuracy. This pattern suggests that the early alpha component behaves less like a directly beneficial power source and more like an inhibitory gate or removable noise floor in the present task setting.

The phase-randomization analysis revealed a different mechanism for the later beta-sensitive component (Fig. 5). Progressively destroying temporal phase structure in `T2 x beta` caused a steep performance collapse, even though the power spectrum was preserved. This result indicates that the model does not rely on beta-band energy alone, but on temporally ordered beta dynamics whose phase structure is essential for successful decoding.

Noise-injection results further showed that the same `T2 x beta` feature was comparatively robust to moderate corruption but not to severe degradation (Fig. 6). Accuracy remained relatively stable until the signal-to-noise ratio dropped sufficiently low, after which impairment became pronounced. The model therefore tolerates limited perturbation of this feature so long as the underlying temporal structure remains recoverable.

The cross-perturbation summary at maximum strength integrates these mechanism-level observations (Fig. 7). Across the strongest tested manipulations, phase disruption consistently produced the most substantial impairment, whereas amplitude suppression and additive noise showed more selective effects depending on the target bin. Taken together, Figs. 4-7 indicate that temporal decoding is driven by a sparse early-to-mid latency feature set in which `T1 x alpha` acts as a suppressive component, while `T2 x beta` carries ordered temporal dynamics that are necessary for accurate classification.

## 2. Temporal Generalization

### 2.1 Group-level generalization preserves the same early-alpha anchor

To test whether the temporal signature identified above generalized beyond the anchor model, we repeated the temporal ablation analysis under both intra-subject and inter-subject settings. For each subject and setting, ablation results were first obtained from five independent seed checkpoints and then averaged at the result level before group statistics and plotting. Under this pipeline, the dominant feature remained anchored in the early `T1 x alpha` bin in both settings, indicating that the earliest alpha-related component is the most stable and transferable temporal feature of the model.

### 2.2 Intra-subject generalization shows a concentrated hierarchy

Within the intra-subject setting, the heatmap-level pattern remained strongly concentrated (Fig. 8). The largest hotspot again appeared at `T1 x alpha`, with a clear secondary elevation at `T2 x beta`, while most other conditions produced materially smaller effects. Additional delta- and theta-related contributions were present but limited, and gamma-related bins remained near zero. This pattern indicates that intra-subject generalization preserves a compact early-to-mid latency scaffold rather than distributing importance broadly across the entire grid.

The ranked Top-10 view further supports this concentration profile (Fig. 9). `T1 x alpha` remained the dominant feature by a clear margin, and `T2 x beta` formed the most prominent secondary contributor. Below these leading conditions, the remaining entries fell into a lower tier composed mainly of smaller low-frequency effects. Thus, intra-subject transfer retained a relatively sharp hierarchy of dominant time-frequency features.

The full ordered profile makes the same point at the distribution level (Fig. 10). The curve is characterized by a steep head followed by a rapid decline toward near-zero conditions, showing that only a limited subset of bins carries substantial weight in the intra-subject setting. Read together, Figs. 8-10 indicate that intra-subject temporal generalization depends on a relatively small set of high-value temporal-frequency features centered on early alpha and supported by a narrower mid-latency low-frequency component.

### 2.3 Inter-subject generalization retains the scaffold but becomes more diffuse

The inter-subject setting preserved the same leading feature but with weaker separation among secondary conditions. In the heatmap view (Fig. 11), `T1 x alpha` remained the dominant hotspot, indicating that the earliest alpha-related component was also the most transferable feature across subjects. However, the surrounding pattern became flatter and more diffuse than in the intra-subject case, with secondary contributions spread across multiple `T2`/`T3` low-frequency bins rather than concentrated in a single sharply defined region.

This flattening is also visible in the ranked Top-10 profile (Fig. 12). Although `T1 x alpha` still occupied the first position, the remaining high-impact conditions were more compressed and less clearly separated than in the intra-subject setting. Instead of one isolated secondary peak, several mid-latency low-frequency bins contributed at comparable levels, suggesting that cross-subject transfer relies on the same early anchor feature while distributing the secondary contribution across a broader low-frequency set.

The full ordered profile confirms this weaker concentration (Fig. 13). Compared with the intra-subject curve, the inter-subject distribution is flatter and spends more of the ranking near low but nonzero effect sizes, indicating reduced contrast between critical and non-critical bins. Accordingly, Figs. 11-13 show that cross-subject generalization preserves the same early-alpha-centered temporal scaffold observed within subjects, but expresses it in a more diffuse and less sharply separated form.

### 2.4 Integrated interpretation across generalization settings

Taken together, the six generalization figures support a consistent conclusion. Both intra-subject and inter-subject decoding preserve an early-alpha-centered temporal scaffold, demonstrating that the principal temporal feature identified in the main temporal analysis is not specific to a single model instance. At the same time, the two settings differ in concentration: intra-subject generalization remains sharper and more localized (Figs. 8-10), whereas inter-subject generalization is flatter and more distributed across secondary low-frequency bins (Figs. 11-13). This combination of stability and diffusion suggests that the earliest alpha-sensitive component constitutes the most transferable part of the learned temporal code, while finer-grained secondary structure is more vulnerable to cross-subject variability.

## 3. Fig. 1-Fig. 13 图片与 Caption 集合

### Fig. 1

<img src="./results_final_figures/fig1_phase1_full_freq.png" alt="Fig. 1. Full-frequency temporal window masking." style="max-width: 100%; height: auto;">

Fig. 1. Phase 1: Full-Frequency Window Masking. Displays the impact of entirely masking all frequency components within defined temporal windows. The extreme accuracy drop ( Δ = 0.190) during the V1 peak window ( 52 - 152 ms), followed by the N170/Thorpe window (152 - 300 ms, Δ = 0.140), validates classic visual evoked potential (VEP) timelines. It demonstrates that early visual processing stages are the absolute bottleneck for the deep learning model's classification capability, whereas late cognitive processing (500 - 800 ms) provides marginal decoding value.

### Fig. 2

<img src="./results_final_figures/fig2_phase2_heatmap.png" alt="Fig. 2. STFT time-frequency masking heatmap." style="max-width: 100%; height: auto;">

Fig. 2. Time-Frequency Masking Heatmap. Illustrates the Top-1 accuracy drop (Δ Drop) after masking 7 frequency bands across 5 time windows (35 conditions in total). Red cells indicate high impairment (high importance for decoding), while green/white cells indicate low impact. Statistical significance is annotated with asterisks (* p < 0.05 uncorrected, ** q < 0.05 FDR corrected). Inhibitory gating (T1 × alpha,  Δ = +0.185) and top-down feedback (T2 × beta, Δ = +0.110) dominate the decoding process, whereas all three gamma sub-bands remain near zero across all time windows, indicating they do not contribute meaningful task-relevant information.

### Fig. 3

<img src="./results_final_figures/fig3_phase2_top10.png" alt="Fig. 3. Top-10 most important time-frequency features." style="max-width: 100%; height: auto;">

Fig. 3. Top-10 Most Important Time-Frequency Features. Displays the top 10 time-frequency conditions that caused the most severe accuracy drop when ablated. The red and blue bars represent the Top-1 and Top-5 accuracy drops, respectively. The T1 × alpha and T2 × beta combinations stand out as the only strictly significant features (** q < 0.05). This confirms that the model's visual decoding heavily relies on a highly specific spatiotemporal pattern—early alpha synchronization followed by delayed beta desynchronization—rather than broadband power shifts.

### Fig. 4

<img src="./results_final_figures/fig4_phase3a_scaling.png" alt="Fig. 4. Amplitude scaling dose-response curve." style="max-width: 100%; height: auto;">

Fig. 4. Phase 3: Amplitude Scaling Dose-Response Curve. Shows the accuracy variations under different amplitude scaling factors (α : 0 → 2.0). A paradoxical effect is observed for T1 × alpha: as the scaling factor α approaches 0 (suppression), accuracy actually increases slightly, whereas artificial enhancement (α > 1) degrades performance. This indicates that the early alpha band primarily acts as an inhibitory gate (a distractor or noise floor for this specific visual task), and suppressing its amplitude is functionally equivalent to denoising.

### Fig. 5

<img src="./results_final_figures/fig5_phase3b_phase_rand.png" alt="Fig. 5. Phase randomization impact." style="max-width: 100%; height: auto;">

Fig. 5. Phase 3: Phase Randomization Impact. Plots the Top-1 accuracy drop as the temporal phase structure is progressively destroyed (randomization ratio 0.0 → 1.0) while strictly preserving the power spectral density. The steep performance collapse at ratio 1.0 for T2 × beta reveals that the model does not merely rely on the gross energy of the beta band. Instead, it extracts fine-grained, phase-locked temporal dynamics, underscoring the necessity of precise temporal alignment for successful decoding.

### Fig. 6

<img src="./results_final_figures/fig6_phase3c_noise.png" alt="Fig. 6. Gaussian noise robustness test." style="max-width: 100%; height: auto;">

Fig. 6. Phase 3: Gaussian Noise Robustness Test. Illustrates the model's resilience to additive white Gaussian noise injected into specific time-frequency bins, mapped across varying Signal-to-Noise Ratios (SNR). The accuracy for T2 × beta remains relatively stable until the SNR drops below 0 dB, after which it deteriorates rapidly. This suggests that the learned representations are robust to moderate environmental or background noise, provided the core signal topology remains discernible.

### Fig. 7

<img src="./results_final_figures/fig7_phase3_summary.png" alt="Fig. 7. Perturbation comparison at maximum strength." style="max-width: 100%; height: auto;">

Fig. 7. Phase 3: Perturbation Types at Maximum Strength. Provides a comparative summary of the Top-1 accuracy drop across three distinct perturbation strategies—Amplitude Scaling (α = 0), Phase Randomization (ratio = 1.0), and Noise Injection (SNR = -10 dB)—applied to key conditions. The consistently high impairment caused by phase randomization across both T1× alpha and T1× beta confirms that temporal phase structure encodes more critical discriminative information than pure amplitude modulation.

### Fig. 8

<img src="./results_final_figures/group_intra_temporal_heatmap.png" alt="Fig. 8. Intra-subject time-frequency masking heatmap." style="max-width: 100%; height: auto;">

Fig. 8. Intra-subjects time-frequency masking heatmap. Group-level Top-1 accuracy drop under 35 masking conditions. Warmer cells indicate larger impairment after masking; asterisks denote significance (`* p < 0.05`, `** q < 0.05`, FDR-corrected).

### Fig. 9

<img src="./results_final_figures/group_intra_temporal_top10.png" alt="Fig. 9. Intra-subject Top-10 time-frequency features." style="max-width: 100%; height: auto;">

Fig. 9. Intra-subjects Top-10 time-frequency features. Top-ranked masking conditions ordered by group-level mean performance decrease, with paired Top-1 and Top-5 drops and the same significance convention as Fig. 8.

### Fig. 10

<img src="./results_final_figures/group_intra_temporal_ablation.png" alt="Fig. 10. Intra-subject full condition accuracy-drop profile." style="max-width: 100%; height: auto;">

Fig. 10. Intra-subjects full condition accuracy-drop profile. Ordered Top-1 and Top-5 accuracy drops across all masking conditions, showing a concentrated high-impact head followed by a rapid decline.

### Fig. 11

<img src="./results_final_figures/group_inter_temporal_heatmap.png" alt="Fig. 11. Inter-subject time-frequency masking heatmap." style="max-width: 100%; height: auto;">

Fig. 11. Inter-subjects time-frequency masking heatmap. Group-level Top-1 accuracy drop for the same 35 masking conditions under cross-subject generalization. Significance markers follow the same convention as Fig. 8.

### Fig. 12

<img src="./results_final_figures/group_inter_temporal_top10.png" alt="Fig. 12. Inter-subject Top-10 time-frequency features." style="max-width: 100%; height: auto;">

Fig. 12. Inter-subjects Top-10 time-frequency features. Top-ranked cross-subject masking conditions ordered by mean performance decrease, with paired Top-1 and Top-5 drops.

### Fig. 13

<img src="./results_final_figures/group_inter_temporal_ablation.png" alt="Fig. 13. Inter-subject full condition accuracy-drop profile." style="max-width: 100%; height: auto;">

Fig. 13. Inter-subjects full condition accuracy-drop profile. Ordered Top-1 and Top-5 accuracy drops across all masking conditions, showing retention of the early-alpha and mid-latency low-frequency structure with reduced separation.

## 4. 一致性核对

| 图号 | 正文引用 | 图片文件 | Caption | 结论 |
| --- | --- | --- | --- | --- |
| Fig. 1 | 是 | 是 | 是 | 一致 |
| Fig. 2 | 是 | 是 | 是 | 一致 |
| Fig. 3 | 是 | 是 | 是 | 一致 |
| Fig. 4 | 是 | 是 | 是 | 一致 |
| Fig. 5 | 是 | 是 | 是 | 一致 |
| Fig. 6 | 是 | 是 | 是 | 一致 |
| Fig. 7 | 是 | 是 | 是 | 一致 |
| Fig. 8 | 是 | 是 | 是 | 一致 |
| Fig. 9 | 是 | 是 | 是 | 一致 |
| Fig. 10 | 是 | 是 | 是 | 一致 |
| Fig. 11 | 是 | 是 | 是 | 一致 |
| Fig. 12 | 是 | 是 | 是 | 一致 |
| Fig. 13 | 是 | 是 | 是 | 一致 |

核对结论：

- 最终主文图号固定为 `Fig. 1-Fig. 13`。
- `Results_论文终稿.md` 正文已经引用 `Fig. 1` 到 `Fig. 13`，且未引用不存在图号。
- `results_final_figures` 目录下存在 13 张对应 PNG 图片，均已在本交付中以 HTML `<img>` 方式引用。
- `Fig. 1-Fig. 7` 图注已按 `d:\NEOschool\program_materials\4-Results-temporal-all.txt` 对齐，`Fig. 8-Fig. 13` 图注已按 `d:\NEOschool\2026BMI-\archive\实验报告.md` 对齐，并与最终图号顺序一致。

## 5. 写入 v3 文档的图表顺序说明

1. 在 `Results` 章节下先写入 `Temporal` 小节，再写入 `Temporal Generalization` 小节。
2. `Temporal` 小节正文按现有终稿顺序写入，并依次插入 `Fig. 1` 到 `Fig. 7`。
3. `Fig. 1` 对应 1.1 小节；`Fig. 2-Fig. 3` 对应 1.2 小节；`Fig. 4-Fig. 7` 对应 1.3 小节。
4. `Temporal Generalization` 小节正文随后写入，并依次插入 `Fig. 8` 到 `Fig. 13`。
5. `Fig. 8-Fig. 10` 对应 2.2 小节；`Fig. 11-Fig. 13` 对应 2.3 小节；2.1 与 2.4 作为总述和整合解释，不新增独立图号。
6. 所有图片下方使用本文件第 3 节中的对应 caption，图号与 caption 不再重排。
7. 写入 `4-paper=0809-3_updated_v3.docx` 时，按 `Fig. 1` 到 `Fig. 13` 的全局顺序保持唯一编号，不在子章节内重新编号。
