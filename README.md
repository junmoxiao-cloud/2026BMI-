# 2026BMI-

Contact Email: dou12345622@qq.com

## NeuroBridge frequency-band ablation (sub-01–10)

### Intra-subject

See [`results/band_ablation_ori_zero_noise/`](./results/band_ablation_ori_zero_noise/) for:

- band zero / amp-phase / power-matched Gaussian noise-replace scripts
- Top-1 / Top-5: original vs zero vs noise-replace (CSV + figures)
- Protocol: **intra** seed42, EEGProject + 17 O+P channels

### Inter-subject (leave-one-out)

See [`results/band_ablation_inter_ori_zero_noise/`](./results/band_ablation_inter_ori_zero_noise/) for:

- inter training shell (`inter-subjects.sh`) + `train.py`
- batch eval / plotting scripts for ori vs zero vs noise
- Top-1 / Top-5 for all subjects (CSV + figures)
- Protocol: **inter** seed42, TSConv + all channels

Large EEG `.npy` packs and full checkpoints are **not** stored in these ablation folders; use `results/inter-subjects-seed42/` (LFS) and regenerate EEG with the included scripts.

Older sub-08-only package: [`NeuroBridge_freq_band_zero/`](./NeuroBridge_freq_band_zero/).
