# Inter-subject band ablation: original vs zero vs Gaussian noise (sub-01–10)

Things-EEG **leave-one-out inter-subject** EEG-to-image Top-1 / Top-5:

1. **original** EEG  
2. **band zero** (Fourier mask)  
3. **power-matched Gaussian noise** replacement  

Repo: [junmoxiao-cloud/2026BMI-](https://github.com/junmoxiao-cloud/2026BMI-)

## Eval protocol

- Checkpoint: `results/inter-subjects-seed42/sub-XX-seed42/checkpoint_test_best.pth`  
  (train on the other 9 subjects, test on held-out `sub-XX`)
- Seed: **42**
- Encoder: **TSConv**, **all EEG channels**
- `image_test_aug=True`, RN50 fused aug features, `img_l2norm=True`
- Device: CPU (for this upload)

Bands (Hz): delta 0.5–4, theta 4–8, alpha 8–13, beta 13–30, low_gamma 30–45, gamma 45–70, high_gamma 70–100.

Related intra package: [`../band_ablation_ori_zero_noise/`](../band_ablation_ori_zero_noise/)

## Accuracy results

| File | Description |
|------|-------------|
| `acc_results/sub-XX_ori_zero_noise_acc.csv` | Per-subject original / zero / noise |
| `acc_results/sub-XX_ori_zero_noise_acc.png` | Per-subject bar figure |
| `acc_results/all_subs_*.csv` | Summaries |
| `acc_results/inter_all_subs_*.png` | All-subject comparison figures |

### Original Top-1 / Top-5

| sub | Top-1 (%) | Top-5 (%) |
|-----|-----------|-----------|
| 01 | 24.0 | 52.5 |
| 02 | 22.5 | 50.0 |
| 03 | 11.5 | 34.0 |
| 04 | 20.5 | 51.0 |
| 05 | 20.5 | 46.5 |
| 06 | 26.0 | 57.0 |
| 07 | 17.0 | 47.0 |
| 08 | 22.0 | 49.0 |
| 09 | 18.5 | 55.0 |
| 10 | 31.0 | 65.0 |

Low bands (especially **delta**) drop most when zeroed / noise-replaced; **gamma** bands stay near original.

## Code

| File | Role |
|------|------|
| `code/inter-subjects.sh` | Official NeuroBridge leave-one-out **training** shell (TSConv, all channels) |
| `code/train.py` | Training entrypoint used by the shell |
| `code/acc_ori_zero_noise` | Eval original vs zero vs noise (supports `--eeg_encoder_type TSConv --all_channels`) |
| `code/eval_inter_seed42_ori_zero_noise.py` | Batch eval wrapper for sub-01…10 |
| `code/plot_all_subs_acc.py` | Plot all-subject figures (`--title_prefix "Inter seed42" --file_prefix inter`) |

Example eval (one subject):

```bash
python code/acc_ori_zero_noise \
  --sub_id 1 --seed 42 \
  --checkpoint_path /path/to/inter-subjects-seed42/sub-01-seed42/checkpoint_test_best.pth \
  --eeg_encoder_type TSConv --all_channels \
  --out_dir ./acc_results
```

## Large EEG `.npy` / checkpoints not included

Zeroed / noise-replaced EEG and full `.pth` weights are **not** stored here (size). Use GitHub LFS checkpoints under `results/inter-subjects-seed42/` and regenerate EEG with the scripts in `band_ablation_ori_zero_noise/code/`.
