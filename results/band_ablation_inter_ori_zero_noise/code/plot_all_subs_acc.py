"""Plot all-subject INTRA ori / zero / noise accuracy comparisons.

Reads: data/acc_ori_zero_noise_results/sub-XX_ori_zero_noise_acc.csv
Writes figures under the same folder (or --out_dir).

Run:
  python scripts/plot_intra_all_subs_acc.py
"""

from __future__ import annotations

import argparse
import csv
import os

import matplotlib.pyplot as plt
import numpy as np

_REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
BANDS = [
    "delta",
    "theta",
    "alpha",
    "beta",
    "low_gamma",
    "gamma",
    "high_gamma",
]
BAND_LABELS = {
    "delta": "delta",
    "theta": "theta",
    "alpha": "alpha",
    "beta": "beta",
    "low_gamma": "low-γ",
    "gamma": "γ",
    "high_gamma": "high-γ",
}


def load_all(results_dir: str) -> dict[str, dict[str, dict[str, float]]]:
    """sub_id -> condition -> {top1, top5}."""
    out: dict[str, dict[str, dict[str, float]]] = {}
    for sid in range(1, 11):
        path = os.path.join(results_dir, f"sub-{sid:02d}_ori_zero_noise_acc.csv")
        if not os.path.isfile(path):
            continue
        rows: dict[str, dict[str, float]] = {}
        with open(path, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                rows[r["condition"]] = {
                    "top1": float(r["top1"]),
                    "top5": float(r["top5"]),
                }
        out[f"{sid:02d}"] = rows
    return out


def matrix(data, condition_prefix: str, metric: str = "top1") -> tuple[np.ndarray, list[str]]:
    subs = sorted(data.keys())
    mat = np.full((len(subs), len(BANDS)), np.nan)
    for i, sid in enumerate(subs):
        for j, b in enumerate(BANDS):
            key = f"{condition_prefix}_{b}"
            if key in data[sid]:
                mat[i, j] = data[sid][key][metric]
    return mat, subs


def plot_heatmap_delta(data, out_path: str, metric: str = "top1", title_prefix: str = "Intra seed42") -> None:
    """Subject × band heatmap of (zero - original)."""
    zero, subs = matrix(data, "zero", metric)
    ori = np.array([data[s]["original"][metric] for s in subs])[:, None]
    delta = zero - ori

    fig, ax = plt.subplots(figsize=(10, 5.5))
    vmax = np.nanmax(np.abs(delta))
    vmax = max(vmax, 1.0)
    im = ax.imshow(delta, cmap="RdBu", vmin=-vmax, vmax=vmax, aspect="auto")
    ax.set_xticks(range(len(BANDS)))
    ax.set_xticklabels([BAND_LABELS[b] for b in BANDS], rotation=25, ha="right")
    ax.set_yticks(range(len(subs)))
    ax.set_yticklabels([f"sub-{s}" for s in subs])
    ax.set_title(f"{title_prefix}: Δ{metric.upper()} (zero − original)")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label(f"Δ {metric.upper()} (pp)")
    for i in range(delta.shape[0]):
        for j in range(delta.shape[1]):
            v = delta[i, j]
            if np.isfinite(v):
                ax.text(j, i, f"{v:+.1f}", ha="center", va="center", fontsize=7, color="black")
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}")


def plot_heatmap_abs(
    data,
    out_path: str,
    condition: str = "zero",
    metric: str = "top1",
    title_prefix: str = "Intra seed42",
) -> None:
    mat, subs = matrix(data, condition, metric)
    ori = np.array([data[s]["original"][metric] for s in subs])[:, None]
    mat_full = np.concatenate([ori, mat], axis=1)
    labels = ["original"] + [BAND_LABELS[b] for b in BANDS]

    fig, ax = plt.subplots(figsize=(11, 5.5))
    im = ax.imshow(mat_full, cmap="viridis", aspect="auto", vmin=0, vmax=100)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=25, ha="right")
    ax.set_yticks(range(len(subs)))
    ax.set_yticklabels([f"sub-{s}" for s in subs])
    ax.set_title(f"{title_prefix}: {metric.upper()} (%) — original vs {condition} bands")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label(f"{metric.upper()} (%)")
    for i in range(mat_full.shape[0]):
        for j in range(mat_full.shape[1]):
            v = mat_full[i, j]
            if np.isfinite(v):
                ax.text(
                    j,
                    i,
                    f"{v:.0f}",
                    ha="center",
                    va="center",
                    fontsize=7,
                    color="white" if v < 45 else "black",
                )
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}")


def plot_mean_bars(data, out_path: str, title_prefix: str = "Intra seed42") -> None:
    """Mean±SEM across subjects: original line + zero/noise bars per band."""
    subs = sorted(data.keys())
    ori_t1 = np.array([data[s]["original"]["top1"] for s in subs])
    ori_t5 = np.array([data[s]["original"]["top5"] for s in subs])

    def band_stats(prefix: str, metric: str):
        vals = []
        for b in BANDS:
            col = [data[s][f"{prefix}_{b}"][metric] for s in subs]
            vals.append(col)
        arr = np.array(vals)  # (bands, subs)
        return arr.mean(axis=1), arr.std(axis=1, ddof=1) / np.sqrt(arr.shape[1])

    z1_m, z1_e = band_stats("zero", "top1")
    n1_m, n1_e = band_stats("noise", "top1")
    z5_m, z5_e = band_stats("zero", "top5")
    n5_m, n5_e = band_stats("noise", "top5")

    x = np.arange(len(BANDS))
    width = 0.35
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    for ax, zm, ze, nm, ne, ori, ylabel, title in (
        (axes[0], z1_m, z1_e, n1_m, n1_e, ori_t1, "Top-1 Acc (%)", "Top-1"),
        (axes[1], z5_m, z5_e, n5_m, n5_e, ori_t5, "Top-5 Acc (%)", "Top-5"),
    ):
        ax.bar(x - width / 2, zm, width, yerr=ze, capsize=3, label="zero", color="#4C72B0")
        ax.bar(x + width / 2, nm, width, yerr=ne, capsize=3, label="noise", color="#C44E52")
        ax.axhline(
            ori.mean(),
            color="#55A868",
            linestyle="--",
            linewidth=1.8,
            label=f"original mean ({ori.mean():.1f})",
        )
        ax.fill_between(
            [-0.5, len(BANDS) - 0.5],
            ori.mean() - ori.std(ddof=1) / np.sqrt(len(ori)),
            ori.mean() + ori.std(ddof=1) / np.sqrt(len(ori)),
            color="#55A868",
            alpha=0.15,
        )
        ax.set_xticks(x)
        ax.set_xticklabels([BAND_LABELS[b] for b in BANDS], rotation=25, ha="right")
        ax.set_ylabel(ylabel)
        ax.set_title(title)
        ax.set_ylim(0, max(ori.max(), zm.max(), nm.max()) * 1.15 + 1)
        ax.legend(fontsize=8, loc="lower right")

    fig.suptitle(f"{title_prefix} (n={len(subs)} subjects): mean ± SEM")
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}")


def plot_per_subject_grid(
    data, out_path: str, metric: str = "top1", title_prefix: str = "Intra seed42"
) -> None:
    """10 small panels: zero vs noise bars + original dashed line."""
    subs = sorted(data.keys())
    fig, axes = plt.subplots(2, 5, figsize=(16, 6.5), sharey=True)
    x = np.arange(len(BANDS))
    width = 0.35
    for ax, sid in zip(axes.ravel(), subs):
        z = [data[sid][f"zero_{b}"][metric] for b in BANDS]
        n = [data[sid][f"noise_{b}"][metric] for b in BANDS]
        ori = data[sid]["original"][metric]
        ax.bar(x - width / 2, z, width, color="#4C72B0", label="zero")
        ax.bar(x + width / 2, n, width, color="#C44E52", label="noise")
        ax.axhline(ori, color="#55A868", linestyle="--", linewidth=1.2, label="ori")
        ax.set_title(f"sub-{sid} (ori={ori:.1f})", fontsize=9)
        ax.set_xticks(x)
        ax.set_xticklabels([BAND_LABELS[b] for b in BANDS], rotation=60, ha="right", fontsize=6)
        ax.set_ylim(0, 100)
    axes[0, 0].legend(fontsize=7, loc="upper right")
    fig.suptitle(f"{title_prefix}: per-subject {metric.upper()} — original vs zero vs noise")
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}")


def plot_original_by_subject(data, out_path: str, title_prefix: str = "Intra seed42") -> None:
    subs = sorted(data.keys())
    t1 = [data[s]["original"]["top1"] for s in subs]
    t5 = [data[s]["original"]["top5"] for s in subs]
    x = np.arange(len(subs))
    width = 0.35
    fig, ax = plt.subplots(figsize=(10, 4.5))
    ax.bar(x - width / 2, t1, width, label="Top-1", color="#4C72B0")
    ax.bar(x + width / 2, t5, width, label="Top-5", color="#55A868")
    ax.set_xticks(x)
    ax.set_xticklabels([f"sub-{s}" for s in subs])
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(0, 100)
    ax.set_title(f"{title_prefix}: original EEG-to-image accuracy by subject")
    ax.legend()
    for i, (a, b) in enumerate(zip(t1, t5)):
        ax.text(i - width / 2, a + 1, f"{a:.0f}", ha="center", fontsize=7)
        ax.text(i + width / 2, b + 1, f"{b:.0f}", ha="center", fontsize=7)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved {out_path}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--results_dir",
        default=os.path.join(_REPO, "data", "acc_ori_zero_noise_results"),
    )
    parser.add_argument(
        "--out_dir",
        default=None,
        help="default: same as results_dir",
    )
    parser.add_argument(
        "--title_prefix",
        default="Intra seed42",
        help='figure title prefix, e.g. "Inter seed42"',
    )
    parser.add_argument(
        "--file_prefix",
        default="intra",
        help='output filename prefix, e.g. "inter"',
    )
    args = parser.parse_args()
    out_dir = args.out_dir or args.results_dir
    os.makedirs(out_dir, exist_ok=True)
    tp = args.title_prefix
    fp = args.file_prefix

    data = load_all(args.results_dir)
    if len(data) < 1:
        raise SystemExit(f"no CSVs found in {args.results_dir}")
    print(f"loaded {len(data)} subjects from {args.results_dir}")

    plot_original_by_subject(
        data, os.path.join(out_dir, f"{fp}_all_subs_original_top1_top5.png"), tp
    )
    plot_mean_bars(data, os.path.join(out_dir, f"{fp}_all_subs_mean_zero_noise_bars.png"), tp)
    plot_heatmap_abs(
        data, os.path.join(out_dir, f"{fp}_all_subs_zero_top1_heatmap.png"), "zero", "top1", tp
    )
    plot_heatmap_delta(
        data, os.path.join(out_dir, f"{fp}_all_subs_zero_delta_top1_heatmap.png"), "top1", tp
    )
    plot_per_subject_grid(
        data, os.path.join(out_dir, f"{fp}_all_subs_per_subject_top1_grid.png"), "top1", tp
    )
    plot_per_subject_grid(
        data, os.path.join(out_dir, f"{fp}_all_subs_per_subject_top5_grid.png"), "top5", tp
    )
    print("DONE")


if __name__ == "__main__":
    main()
