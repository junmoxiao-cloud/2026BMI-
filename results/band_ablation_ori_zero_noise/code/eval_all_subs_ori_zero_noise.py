"""Evaluate original vs band-zero vs gaussian-noise for sub-01..10 (intra seed42)."""

from __future__ import annotations

import csv
import os
import shutil
import subprocess
import sys

_REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
CKPT_ROOT = r"C:\NeuroBridge_cold\git_misc\2026BMI-upload\results\intra-subjects-seed42"
SUMMARY = os.path.join(
    _REPO, "data", "acc_ori_zero_noise_results", "all_subs_ori_zero_noise_summary.csv"
)


def ckpt_path(sub_id: int) -> str:
    return os.path.join(
        CKPT_ROOT, f"sub-{sub_id:02d}-seed42", "checkpoint_test_best.pth"
    )


def is_real_ckpt(path: str) -> bool:
    if not os.path.isfile(path):
        return False
    if os.path.getsize(path) < 1_000_000:
        return False
    with open(path, "rb") as f:
        head = f.read(80)
    return not head.startswith(b"version https://git-lfs.github.com")


def main() -> None:
    py = sys.executable
    sub_ids = list(range(1, 11))
    rows_all: list[dict] = []

    for sid in sub_ids:
        ckpt = ckpt_path(sid)
        # fallback: local sub-08 last
        if not is_real_ckpt(ckpt) and sid == 8:
            alt = os.path.join(_REPO, "data", "intra-subjects_sub-08_checkpoint_last.pth")
            if is_real_ckpt(alt):
                ckpt = alt
        if not is_real_ckpt(ckpt):
            print(f"SKIP sub-{sid:02d}: missing real checkpoint {ckpt}", flush=True)
            continue

        # clean staging to avoid disk blowup
        staging = os.path.join(_REPO, "data", "acc_ori_zero_noise_staging")
        if os.path.isdir(staging):
            shutil.rmtree(staging, ignore_errors=True)

        cmd = [
            py,
            "-u",
            os.path.join("data", "acc_ori_zero_noise"),
            "--sub_id",
            str(sid),
            "--seed",
            "42",
            "--checkpoint_path",
            ckpt,
            "--device",
            "cpu",
            "--staging_dir",
            staging,
        ]
        print("\n========", " ".join(cmd), flush=True)
        r = subprocess.run(cmd, cwd=_REPO)
        if r.returncode != 0:
            print(f"FAILED sub-{sid:02d} code={r.returncode}", flush=True)
            continue

        csv_path = os.path.join(
            _REPO,
            "data",
            "acc_ori_zero_noise_results",
            f"sub-{sid:02d}_ori_zero_noise_acc.csv",
        )
        if os.path.isfile(csv_path):
            with open(csv_path, newline="", encoding="utf-8") as f:
                for row in csv.DictReader(f):
                    row["sub_id"] = f"{sid:02d}"
                    rows_all.append(row)

    os.makedirs(os.path.dirname(SUMMARY), exist_ok=True)
    if rows_all:
        fields = ["sub_id"] + [k for k in rows_all[0] if k != "sub_id"]
        with open(SUMMARY, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            w.writerows(rows_all)
        print(f"\nSaved summary: {SUMMARY}", flush=True)

        # also a compact original-vs-zero top1 table
        compact = os.path.join(
            _REPO,
            "data",
            "acc_ori_zero_noise_results",
            "all_subs_original_vs_zero_top1.csv",
        )
        bands = [
            "delta",
            "theta",
            "alpha",
            "beta",
            "low_gamma",
            "gamma",
            "high_gamma",
        ]
        with open(compact, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["sub_id", "original_top1"] + [f"zero_{b}_top1" for b in bands])
            for sid in sub_ids:
                sub_rows = [r for r in rows_all if r["sub_id"] == f"{sid:02d}"]
                if not sub_rows:
                    continue
                ori = next((r for r in sub_rows if r["condition"] == "original"), None)
                if ori is None:
                    continue
                line = [f"{sid:02d}", ori["top1"]]
                for b in bands:
                    zr = next(
                        (r for r in sub_rows if r["condition"] == f"zero_{b}"), None
                    )
                    line.append(zr["top1"] if zr else "")
                w.writerow(line)
        print(f"Saved compact: {compact}", flush=True)

    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
