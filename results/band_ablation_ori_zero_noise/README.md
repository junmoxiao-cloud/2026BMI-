# Band ablation: original vs zero vs Gaussian noise (sub-01–10)

Things-EEG **intra-subject** EEG-to-image Top-1 / Top-5 for each subject:

1. **original** EEG  
2. **band zero** (Fourier mask)  
3. **power-matched Gaussian noise** replacement of the same band  

Repo: [junmoxiao-cloud/2026BMI-](https://github.com/junmoxiao-cloud/2026BMI-)

## Eval protocol

- Checkpoint: `results/intra-subjects-seed42/sub-XX-seed42/checkpoint_test_best.pth` (per subject)
- Seed: **42**
- `image_test_aug=True`, RN50 fused aug features, `img_l2norm=True`
- Device: CPU

Bands (Hz, left-closed right-open):  
delta 0.5–4, theta 4–8, alpha 8–13, beta 13–30, low_gamma 30–45, gamma 45–70, high_gamma 70–100.

## Accuracy results

| File | Description |
|------|-------------|
| `acc_results/sub-XX_ori_zero_noise_acc.csv` | Per-subject original / zero / noise Top-1 & Top-5 |
| `acc_results/sub-XX_ori_zero_noise_acc.png` | Per-subject bar figure |
| `acc_results/all_subs_ori_zero_noise_summary.csv` | All subjects stacked |
| `acc_results/all_subs_original_vs_zero_top1.csv` | Compact original vs zero Top-1 table |

### Original Top-1 / Top-5

| sub | Top-1 (%) | Top-5 (%) |
|-----|-----------|-----------|
| 01 | 50.0 | 84.5 |
| 02 | 68.0 | 94.5 |
| 03 | 59.0 | 90.5 |
| 04 | 58.5 | 90.0 |
| 05 | 55.5 | 83.5 |
| 06 | 70.0 | 91.5 |
| 07 | 65.0 | 88.5 |
| 08 | 68.0 | 94.0 |
| 09 | 60.5 | 93.0 |
| 10 | 71.0 | 97.0 |

Across subjects, low bands (especially **theta / beta / delta**) hurt most when zeroed or noise-replaced; **gamma** bands stay near original.

## Code

| File | Role |
|------|------|
| `code/zero_bands_subjects` | Fourier-mask zero 7 bands for one or more subjects |
| `code/simply_erase_the_band.py` | Single-subject band-zero utility |
| `code/amplitude_and_phase_original` | Extract per-band amplitude & phase (`rFFT`) |
| `code/gaussian-noise` | Replace zeroed bins with power-matched complex Gaussian noise |
| `code/acc_ori_zero_noise` | Eval original vs zero vs noise-replace (one subject) |
| `code/acc_zero-bands` | Eval original vs zero only |
| `code/eval_all_subs_ori_zero_noise.py` | Batch wrapper for sub-01…10 |

Noise power match: \(N = N_0\sqrt{P_S / P_{N_0}}\) with \(P=\mathrm{mean}(|\cdot|^2)\), and \(\mathrm{Re}/\mathrm{Im}(N_0)\sim\mathcal N(\mu,\sigma)\) from original \(S=A e^{j\phi}\).

## Large EEG `.npy` not included

Zeroed / noise-replaced trains & tests are tens of GB and are **not** stored here. Regenerate with the scripts above against local Things-EEG `preprocessed_eeg`.

Older sub-08-only package (different checkpoint / seed): [`NeuroBridge_freq_band_zero/`](../../NeuroBridge_freq_band_zero/).
