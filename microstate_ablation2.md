已将 [microstate_ablation_reference.py](D:/shenni/交大/论文/EEG2Image/NeuroBridge/microstate_ablation_reference.py) 改成新的随机非目标模板替换方案。

现在默认：

```text
--alternative-selection random
```

具体行为是：

- 在目标 STATE 的每个连续、同状态片段中；
- 从剩余 \(K-1\) 个模板中均匀随机选择一个；
- 整个连续片段使用同一个替代模板；
- 保证不会选回该片段原来的 STATE；
- 自动进行模板极性对齐；
- 保留每个时间点的通道均值；
- 保留每个时间点的中心化空间范数，因此保持 GFP；
- `--random-state` 控制随机模板和随机对照位置，可复现。

验证结果：

```text
相同 seed 可复现：通过
不同 seed 改变替代模板：通过
不会选回原 STATE：通过
GFP 最大误差：2.98e-08
```

也保留了旧方法：

```powershell
--alternative-selection best
```

用于选择空间相关最高的非目标模板。

### 从raw eeg中提取模板
利用preprocess eeg 得到no mvnn的train.npy 和test.npy

之后进行聚类：
python microstate_clustering_reference.py `
  --fit-eeg "data\things_eeg\preprocessed_eeg_no_mvnn\sub-01\train.npy" `
  --apply-eeg "data\things_eeg\preprocessed_eeg_no_mvnn\sub-01\test.npy" `
  --output-dir "results\microstate_sub01_no_mvnn_k4" `
  --n-states 4 `
  --max-fit-trials 5000 `
  --max-peaks-per-trial 12 `
  --min-peak-distance-ms 10 `
  --min-segment-ms 10 `
  --n-init 10 `
  --backfit-batch-size 256 `
  --backfit-train `
  --random-state 2025

绘制聚类后的STATE模板：
python plot_microstate_topographies.py `
   --templates "results\microstate_parameter_search_k4\k4_trials5000_peaks12_distance10ms_segment10ms_init50_seed2025\microstate_templates.npy" `       
   --info "data\things_eeg\preprocessed_eeg_no_mvnn\info.json" `
   --output "results\microstate_sub08_no_mvnn_k4_new\microstate_topographies.png"

获得mvnn处理的数据
python export_mvnn_matrices.py `
  --subject 1 `
  --raw-data-dir "data\things_eeg\raw_eeg" `
  --pre-mvnn-info "data\things_eeg\preprocessed_eeg_no_mvnn\info.json" `
  --output-dir "results_sub01\mvnn_matrices_sub01" `
  --sessions 4 `
  --rfreq 250

### 目标 STATE 随机模板消融

例如 State 1：

```powershell
python microstate_ablation_reference.py `
  --condition topography `
  --state 0 `
  --control none `
  --alternative-selection random `
  --random-state 2025 `
  --output-dir "results\microstate_ablation_sub01_sub08templates"
```

### 匹配随机片段对照

推荐使用 `random-segment`，因为它比 `random-time` 更好地保持连续片段结构：

```powershell
python microstate_ablation_reference.py `
  --condition topography `
  --state 0 `
  --control random-segment `
  --alternative-selection random `
  --random-state 2025 `
  --output-dir "results\microstate_ablation_sub01_sub08templates"
```

随机片段对照现在：

- 保持修改采样点数；
- 保持每个 trial 的目标 mask 结构；
- 优先寻找与原目标位置完全不重叠的循环平移；
- 如果目标 STATE coverage 太高而无法完全避开，则选择重叠最少的位置；
- 在新位置根据当地原 STATE 随机选择非当前模板。

### 多 seed 重复

建议至少运行 10–20 个 seed。PowerShell 示例：

```powershell
$seeds = 2025..2029
$states = 0..3

foreach ($seed in $seeds) {
  foreach ($state in $states) {
    python microstate_ablation_reference.py `
      --condition topography `
      --state $state `
      --control none `
      --alternative-selection random `
      --random-state $seed `
      --output-dir "results\microstate_ablation"

    python microstate_ablation_reference.py `
      --condition topography `
      --state $state `
      --control random-segment `
      --alternative-selection random `
      --random-state $seed `
      --output-dir "results\microstate_ablation"
  }
}
```

新结果写入独立 CSV：

```text
microstate_random_alternative_ablation_results.csv
```

不会和之前最佳模板替换实验的 CSV 混在一起。

每个 seed 的 STATE 特异效应计算为：

\[
E_s
=
\Delta Acc_{\mathrm{target},s}
-
\Delta Acc_{\mathrm{random-segment},s}
\]

等价于：

\[
E_s
=
Acc_{\mathrm{random-segment},s}
-
Acc_{\mathrm{target},s}
\]

最后报告所有 \(E_s\) 的均值、标准差和置信区间。对于正式结果，建议使用 reconstructed clean accuracy 计算下降量，Official accuracy 用于验证预处理重建是否正确。

``` powershell
$conditions = @("duration", "occurrence")
$ratios = @(0.1, 0.25, 0.5, 0.75)
$seeds = @(2025, 2026, 2027, 2028, 2029)

foreach ($condition in $conditions) {
    foreach ($ratio in $ratios) {
        foreach ($seed in $seeds) {
            python microstate_ablation_reference.py `
              --condition $condition `
              --state 0 `
              --ratio $ratio `
              --control none `
              --random-state $seed `
              --output-dir "results\microstate_feature"
        }
    }
}
```