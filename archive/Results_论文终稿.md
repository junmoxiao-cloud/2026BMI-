# Results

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
