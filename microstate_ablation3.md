已创建批量运行脚本：

[run_microstate_ablation_intra_batch.ps1](D:/shenni/交大/论文/EEG2Image/NeuroBridge/scripts/things_eeg/run_microstate_ablation_intra_batch.ps1)

默认处理：

```text
sub-03、sub-04、sub-05、sub-06、sub-07、sub-09、sub-10
```

每个被试都会使用自己的：

- no-MVNN train/test EEG
- train EEG 聚类得到的 microstate templates
- test EEG backfit labels
- session-wise MVNN 矩阵
- intra-subject seed-2025 checkpoint
- 官方 MVNN test EEG

建议分阶段运行，方便检查。

1. 数据准备、聚类与 MVNN

```powershell
.\scripts\things_eeg\run_microstate_ablation_intra_batch.ps1 `
  -Stage Prepare
```

该阶段执行：

```text
raw EEG
→ no-MVNN train/test
→ 每个 sub 独立 K=4 聚类
→ backfit train/test
→ 绘制模板
→ 导出每个 session 的 MVNN 矩阵
```

默认统一聚类参数为：

```text
max_fit_trials       = 5000
max_peaks_per_trial  = 12
min_peak_distance_ms = 10
min_segment_ms       = 10
n_init               = 50
random_state         = 2025
```

2. Clean reconstruction 检查

```powershell
.\scripts\things_eeg\run_microstate_ablation_intra_batch.ps1 `
  -Stage Clean
```

脚本会检查每个被试的：

```text
relative_rmse <= 1e-5
```

如果 clean 重建误差超限，脚本会立即停止，不继续消融。

3. Topography 消融

```powershell
.\scripts\things_eeg\run_microstate_ablation_intra_batch.ps1 `
  -Stage Topography
```

默认运行：

- 4 个 state：`0,1,2,3`
- 5 个 seed：`2025..2029`
- target condition：`control none`
- matched control：`control random-segment`
- alternative：`random`

即每个被试共运行：

```text
4 states × 5 seeds × 2 controls = 40 次
```

4. Duration 与 occurrence 消融

```powershell
.\scripts\things_eeg\run_microstate_ablation_intra_batch.ps1 `
  -Stage Features
```

默认按照文档运行：

```text
state = 1（零起始，对应图中的 State 2）
condition = duration, occurrence
ratio = 0.1, 0.25, 0.5, 0.75
seed = 2025..2029
```

每个被试共 40 次。

如果希望对全部 4 个状态运行 feature ablation：

```powershell
.\scripts\things_eeg\run_microstate_ablation_intra_batch.ps1 `
  -Stage Features `
  -FeatureStates 0,1,2,3
```

5. 一次运行全部阶段

```powershell
.\scripts\things_eeg\run_microstate_ablation_intra_batch.ps1 `
  -Stage All
```

不太建议第一次直接运行 `All`，因为 7 个被试的聚类和数百次模型评估耗时会非常长。

脚本支持断点重跑：已有结果会自动跳过。例如只运行 sub-03：

```powershell
.\scripts\things_eeg\run_microstate_ablation_intra_batch.ps1 `
  -Subjects 3 `
  -Stage All
```

运行 sub-03、04：

```powershell
.\scripts\things_eeg\run_microstate_ablation_intra_batch.ps1 `
  -Subjects 3,4 `
  -Stage Prepare
```

结果分别保存在：

```text
results_sub03/
results_sub04/
...
results_sub10/
```

PowerShell 语法检查和 `git diff --check` 均已通过；没有实际启动耗时的数据处理任务。