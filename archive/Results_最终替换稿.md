# Results 最终替换稿

> 说明：以下正文按当前 `v3` 的证据层级组织。其中 `temporal` 已统一收口为 4 图链：`Fig. 4 = Full-frequency window masking`、`Fig. 5 = STFT heatmap`、`Fig. 6 = Top-10 time-frequency features`、`Fig. 7 = Phase 2 composite figure`；`temporal_generalization` 仍保留 `Fig. 10 = full profile` 的“推荐主版本 + 删除后收缩句”写法。若后续仅发生整体重编号，可顺移图号而不改论证层级。

## 1. Temporal

### 推荐主版本

Full-frequency window masking first established a clear temporal hierarchy for NeuroBridge decoding. As shown in Fig. 4, masking the early visual window `T1` (52-152 ms) produced the largest performance loss (`ΔTop-1 = 0.190`), followed by the object-recognition window `T2` (152-300 ms, `Δ = 0.140`), whereas later windows contributed much less. This pattern indicates that the model relies primarily on the first 300 ms of post-stimulus processing, with the earliest visual stage acting as the main temporal bottleneck.

The finer-grained STFT masking analysis further showed that this dependence was not broadly distributed across the full 5 x 7 time-frequency grid. In the heatmap and Top-10 ranking (Figs. 5-6), `T1 x alpha` and `T2 x beta` emerged as the two dominant conditions, and they were also the only combinations that survived the stricter FDR-corrected significance threshold. By contrast, the three gamma sub-bands remained close to zero across time windows, arguing against a broadband or gamma-dominant decoding strategy and instead supporting a sparse dependence on an early alpha-related component followed by a later beta-related component.

Targeted perturbation analyses then clarified the mechanism behind these two dominant bins, and the three operations are now explicitly collected in the Phase 2 composite figure (Fig. 7). In Fig. 7A, suppressing `T1 x alpha` amplitude did not damage performance and could even produce a slight improvement, suggesting that this early alpha component behaves more like an inhibitory gate or removable noise floor than a purely beneficial power source. In Fig. 7B, progressively randomizing the temporal phase of `T2 x beta` caused a steep accuracy collapse, indicating that the model depends on preserved temporal ordering rather than beta-band power alone. In Fig. 7C, Gaussian noise injection became clearly harmful only at sufficiently low SNR, showing that the same `T2 x beta` feature is comparatively robust to moderate corruption but not to severe degradation. Read together with the cross-condition summary in Fig. 7D, these perturbations close the mechanism argument by showing that temporal decoding is driven by a sparse early-to-mid latency feature set in which `T1 x alpha` acts as a suppressive component, whereas `T2 x beta` carries ordered beta dynamics that are essential for accurate decoding.

## 2. Temporal Generalization

### 推荐主版本

To test whether the temporal signature identified above generalized beyond the anchor model, we repeated the temporal ablation analysis across both intra-subject and inter-subject settings. For each subject and setting, ablation results were first obtained from five independent seed checkpoints and then averaged at the result level before group statistics and plotting. Under this pipeline, the group-level results show that the dominant feature remained anchored in the early `T1 x alpha` bin in both settings, indicating that the earliest alpha-related component is the most stable and transferable temporal feature of the model.

The heatmap-level comparison shows a clear difference in concentration between the two settings (Fig. 8). In the intra-subject condition, impairment was concentrated in a limited subset of early and mid-latency bins, with the strongest hotspot at `T1 x alpha` and a clear secondary elevation at `T2 x beta`. In the inter-subject condition, the same early-to-mid temporal ordering was preserved, but the surrounding pattern became flatter and more diffuse, with secondary contributions spread across several `T2`/`T3` low-frequency bins. Thus, cross-subject transfer preserved the same core temporal scaffold while weakening the separation among non-leading conditions.

The ranked view is consistent with this picture (Fig. 9). Intra-subject generalization retained a sharper hierarchy, where `T1 x alpha` remained the dominant feature and `T2 x beta` formed the clearest secondary contributor. Inter-subject generalization still placed `T1 x alpha` first, but the remaining high-impact conditions were more compressed and less clearly separated, suggesting that transfer across subjects relies on the same early anchor feature while distributing the secondary contribution across a broader low-frequency set.

When the full ordered profiles are retained (Fig. 10), the difference between the two settings becomes clearer at the distribution level. The intra-subject profile shows a steeper head and a faster decay toward near-zero conditions, whereas the inter-subject profile is flatter and more weakly separated. Read together with Figs. 8-9, this indicates that temporal generalization preserves the same early-alpha-centered scaffold in both settings, but intra-subject decoding is more concentrated while inter-subject decoding is more diffuse.

### 若删除 Fig. 10 的收缩版替换句

将上一段替换为：

Taken together, Figs. 8-9 indicate that both generalization settings preserve an early-alpha-centered temporal scaffold, while the intra-subject condition remains more concentrated and the inter-subject condition becomes flatter. Without the full ordered profile figure, this conclusion should be kept at the level of relative concentration and transferability, rather than extended to a stronger claim about the complete rank ordering of all masking conditions.

## 3. 结构说明

- `Temporal`：按 4 图链收口为 `Full-frequency window masking -> STFT heatmap -> Top-10 -> Phase 2 composite figure`；先写时间层级，再写主效应定位，最后用 `Fig. 7` 对三种 Phase 2 扰动操作完成机制收口。
- `Temporal Generalization`：先交代 5-seed result-level average 的统计口径，再写 intra/inter 的共同主效应与差异，最后才使用 full profile 做“集中度/扩散度”的加强论证。
- `收缩版替换句`：当前仅保留 `temporal_generalization` 对 `Fig. 10` 的可选收缩句；`temporal` 主文不再将 `Fig. 7` 视为 full profile。
