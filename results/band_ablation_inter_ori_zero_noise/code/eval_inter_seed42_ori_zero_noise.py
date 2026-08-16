"""Batch-eval inter seed42: original vs zero vs noise for sub-01..10."""
from __future__ import annotations

import csv
import os
import shutil
import subprocess
import sys

_REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
PY = r"D:\Anaconda\envs\neurobridge\python.exe"
CKPT_ROOT = os.path.join(_REPO, "data", "inter_checkpoints", "inter-subjects-seed42")
OUT_DIR = os.path.join(_REPO, "data", "acc_ori_zero_noise_results_inter_seed42")
STAGING = os.path.join(_REPO, "data", "acc_ori_zero_noise_staging_inter")
SUMMARY = os.path.join(OUT_DIR, "all_subs_ori_zero_noise_summary.csv")
COMPACT = os.path.join(OUT_DIR, "all_subs_original_vs_zero_top1.csv")


def is_real_ckpt(path: str) -> bool:
    if not os.path.isfile(path) or os.path.getsize(path) < 1_000_000:
        return False
    with open(path, "rb") as f:
        return not f.read(80).startswith(b"version https://git-lfs")


def main() -> None:
    os.makedirs(OUT_DIR, exist_ok=True)
    rows_all: list[dict] = []

    for sid in range(1, 11):
        ckpt = os.path.join(
            CKPT_ROOT, f"sub-{sid:02d}-seed42", "checkpoint_test_best.pth"
        )
        if not is_real_ckpt(ckpt):
            print(f"SKIP sub-{sid:02d}: bad ckpt {ckpt}", flush=True)
            continue

        if os.path.isdir(STAGING):
            shutil.rmtree(STAGING, ignore_errors=True)

        cmd = [
            PY,
            "-u",
            os.path.join("data", "acc_ori_zero_noise"),
            "--sub_id",
            str(sid),
            "--seed",
            "42",
            "--checkpoint_path",
            ckpt,
            "--eeg_encoder_type",
            "TSConv",
            "--all_channels",
            "--device",
            "cpu",
            "--out_dir",
            OUT_DIR,
            "--staging_dir",
            STAGING,
        ]
        print("\n========", " ".join(cmd), flush=True)
        env = {**os.environ, "PYTHONPATH": _REPO}
        r = subprocess.run(cmd, cwd=_REPO, env=env)
        csv_path = os.path.join(OUT_DIR, f"sub-{sid:02d}_ori_zero_noise_acc.csv")
        print(f"exit sub-{sid:02d}={r.returncode} csv={os.path.isfile(csv_path)}", flush=True)
        if r.returncode != 0 or not os.path.isfile(csv_path):
            continue
        with open(csv_path, newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                row["sub_id"] = f"{sid:02d}"
                rows_all.append(row)

    if not rows_all:
        print("No results", flush=True)
        return

    fields = ["sub_id"] + [k for k in rows_all[0] if k != "sub_id"]
    with open(SUMMARY, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows_all)
    print(f"Saved summary: {SUMMARY}", flush=True)

    bands = [
        "delta",
        "theta",
        "alpha",
        "beta",
        "low_gamma",
        "gamma",
        "high_gamma",
    ]
    with open(COMPACT, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["sub_id", "original_top1"] + [f"zero_{b}_top1" for b in bands])
        for sid in range(1, 11):
            sub_rows = [r for r in rows_all if r["sub_id"] == f"{sid:02d}"]
            if not sub_rows:
                continue
            ori = next((r for r in sub_rows if r["condition"] == "original"), None)
            if ori is None:
                continue
            line = [f"{sid:02d}", ori["top1"]]
            for b in bands:
                zr = next((r for r in sub_rows if r["condition"] == f"zero_{b}"), None)
                line.append(zr["top1"] if zr else "")
            w.writerow(line)
    print(f"Saved compact: {COMPACT}", flush=True)
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
