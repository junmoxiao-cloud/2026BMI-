"""
ablation_visualize.py
=====================
Generate the temporal ablation figures with a unified export standard for the
final Results section.
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np


SCRIPT_DIR = Path(__file__).resolve().parent
PHASE1_CSV = SCRIPT_DIR / "results" / "temporal_stft_ablation" / "stft_ablation_results.csv"
PHASE2_CSV = SCRIPT_DIR / "results" / "temporal_amplitude_ablation" / "amplitude_ablation_results.csv"
PHASE3_CSV = SCRIPT_DIR / "results" / "phase3_full_freq_masking" / "phase3_window_masking_results.csv"
MCNEMAR_CSV = SCRIPT_DIR / "results" / "mcnemar_fdr_results.csv"
OUTPUT_DIR = SCRIPT_DIR.parent.parent / "assets" / "temporal_ablation"

WIDTH_CM = 14.5
HEIGHT_STANDARD_CM = 8.8
HEIGHT_MEDIUM_CM = 10.2
HEIGHT_TALL_CM = 11.5
DPI = 600

AXIS_LABEL_SIZE = 9
TICK_LABEL_SIZE = 8.5
LEGEND_SIZE = 8.5
CELL_TEXT_SIZE = 8
ASTERISK_SIZE = 10

matplotlib.rcParams.update(
    {
        "font.family": "Times New Roman",
        "font.size": TICK_LABEL_SIZE,
        "axes.labelsize": AXIS_LABEL_SIZE,
        "xtick.labelsize": TICK_LABEL_SIZE,
        "ytick.labelsize": TICK_LABEL_SIZE,
        "legend.fontsize": LEGEND_SIZE,
    }
)

TW_ORDER = ["T0_0-50ms", "T1_50-150ms", "T2_150-300ms", "T3_300-500ms", "T4_500-800ms"]
FB_ORDER = ["delta", "theta", "alpha", "beta", "low_gamma", "gamma", "high_gamma"]
TW_SHORT_LABELS = {
    "T0_0-50ms": "T0",
    "T1_50-150ms": "T1",
    "T2_150-300ms": "T2",
    "T3_300-500ms": "T3",
    "T4_500-800ms": "T4",
}
FB_SHORT_LABELS = {
    "delta": "delta",
    "theta": "theta",
    "alpha": "alpha",
    "beta": "beta",
    "low_gamma": "low-gamma",
    "gamma": "gamma",
    "high_gamma": "high-gamma",
}
COLORS = ["#E74C3C", "#E67E22", "#3498DB", "#2ECC71", "#9B59B6", "#1ABC9C"]


def cm_to_inches(value_cm: float) -> float:
    return value_cm / 2.54


def figure_size(height_cm: float) -> tuple[float, float]:
    return (cm_to_inches(WIDTH_CM), cm_to_inches(height_cm))


def save_figure(fig: plt.Figure, out_path: Path) -> None:
    fig.savefig(out_path, dpi=DPI, facecolor="white")
    plt.close(fig)
    print(f"  Saved: {out_path}")


def short_time_label(time_window: str) -> str:
    return TW_SHORT_LABELS.get(time_window, time_window.split("_", 1)[0])


def short_freq_label(freq_band: str) -> str:
    return FB_SHORT_LABELS.get(freq_band, freq_band.replace("_", "-"))


def format_condition_label(name: str) -> str:
    if name.startswith("full_freq_"):
        return short_time_label(name.replace("full_freq_", "", 1))
    if "__" in name:
        time_window, freq_band = name.split("__", 1)
        return f"{short_time_label(time_window)} x {short_freq_label(freq_band)}"
    return name


def load_phase1(path: Path) -> tuple[dict[tuple[str, str], float], float | None]:
    if not path.exists():
        return {}, None

    data: dict[tuple[str, str], float] = {}
    baseline = None
    with path.open(encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            if row["name"] == "baseline":
                baseline = float(row["top1"])
                continue

            time_window = row.get("time_window", "")
            freq_band = row.get("freq_band", "")
            top1_drop = row.get("top1_drop", "")
            if time_window and freq_band and top1_drop not in ("", "None", None):
                try:
                    data[(time_window, freq_band)] = float(top1_drop)
                except ValueError:
                    pass
    return data, baseline


def load_csv_rows(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def load_mcnemar_fdr(path: Path | None) -> dict[str, dict[str, float]]:
    if not path or not path.exists():
        return {}

    sig_map: dict[str, dict[str, float]] = {}
    with path.open(encoding="utf-8-sig") as handle:
        for row in csv.DictReader(handle):
            cond = row.get("Condition", "")
            if not cond:
                continue
            try:
                sig_map[cond] = {
                    "p_raw": float(row.get("p_value_raw", 1.0)),
                    "p_fdr": float(row.get("p_value_fdr", 1.0)),
                }
            except ValueError:
                continue
    return sig_map


def get_sig_asterisks(cond_info: dict[str, float] | None) -> str:
    if not cond_info:
        return ""
    p_raw = cond_info.get("p_raw", 1.0)
    p_fdr = cond_info.get("p_fdr", 1.0)
    if p_raw < 0.05 and p_fdr < 0.05:
        return "**"
    if p_raw < 0.05:
        return "*"
    return ""


def plot_heatmap(
    data: dict[tuple[str, str], float],
    out_dir: Path,
    sig_map: dict[str, dict[str, float]] | None = None,
) -> None:
    sig_map = sig_map or {}
    matrix = np.full((len(TW_ORDER), len(FB_ORDER)), np.nan)
    for row_idx, time_window in enumerate(TW_ORDER):
        for col_idx, freq_band in enumerate(FB_ORDER):
            if (time_window, freq_band) in data:
                matrix[row_idx, col_idx] = data[(time_window, freq_band)]

    fig, ax = plt.subplots(figsize=figure_size(HEIGHT_MEDIUM_CM))
    vmax = max(0.15, np.nanmax(matrix)) if not np.all(np.isnan(matrix)) else 0.15
    vmin = min(0.0, np.nanmin(matrix)) if not np.all(np.isnan(matrix)) else 0.0
    image = ax.imshow(matrix, cmap="RdYlGn_r", aspect="auto", vmin=vmin, vmax=vmax, interpolation="nearest")

    for row_idx, time_window in enumerate(TW_ORDER):
        for col_idx, freq_band in enumerate(FB_ORDER):
            value = matrix[row_idx, col_idx]
            cond_name = f"{time_window}__{freq_band}"
            if np.isnan(value):
                ax.text(col_idx, row_idx, "N/A", ha="center", va="center", fontsize=CELL_TEXT_SIZE, color="gray")
                continue

            text_color = "white" if abs(value) > vmax * 0.6 else "black"
            text_value = f"{value:+.3f}"
            ast = get_sig_asterisks(sig_map.get(cond_name))
            if ast:
                text_value += f"\n{ast}"
            ax.text(
                col_idx,
                row_idx,
                text_value,
                ha="center",
                va="center",
                fontsize=CELL_TEXT_SIZE,
                color=text_color,
                fontweight="bold",
            )

    if not np.all(np.isnan(matrix)):
        top_value = np.nanmax(matrix)
        for row_idx, time_window in enumerate(TW_ORDER):
            for col_idx, freq_band in enumerate(FB_ORDER):
                cond_name = f"{time_window}__{freq_band}"
                value = matrix[row_idx, col_idx]
                if not np.isnan(value) and top_value > 0 and value >= top_value * 0.9:
                    ax.add_patch(
                        plt.Rectangle((col_idx - 0.5, row_idx - 0.5), 1, 1, fill=False, edgecolor="gold", linewidth=2.2)
                    )
                cond_info = sig_map.get(cond_name)
                if cond_info and get_sig_asterisks(cond_info) == "**":
                    ax.add_patch(
                        plt.Rectangle((col_idx - 0.5, row_idx - 0.5), 1, 1, fill=False, edgecolor="black", linewidth=1.6)
                    )

    ax.set_xticks(range(len(FB_ORDER)))
    ax.set_xticklabels([short_freq_label(freq_band) for freq_band in FB_ORDER])
    ax.set_yticks(range(len(TW_ORDER)))
    ax.set_yticklabels([short_time_label(time_window) for time_window in TW_ORDER])
    ax.set_xlabel("Frequency band")
    ax.set_ylabel("Time window")

    colorbar = fig.colorbar(image, ax=ax, shrink=0.88, pad=0.02)
    colorbar.set_label("Top-1 accuracy drop")
    colorbar.ax.tick_params(labelsize=TICK_LABEL_SIZE)

    fig.subplots_adjust(left=0.12, right=0.93, bottom=0.16, top=0.96)
    save_figure(fig, out_dir / "fig2_phase2_heatmap.png")


def plot_phase1_bar(
    rows: list[dict[str, str]],
    out_dir: Path,
    sig_map: dict[str, dict[str, float]] | None = None,
) -> None:
    sig_map = sig_map or {}
    valid_rows = [
        row
        for row in rows
        if row.get("name") not in ("baseline", "full_mask_all", "random_control", "")
        and row.get("top1_drop") not in ("", "None", None)
    ]
    if not valid_rows:
        print("  [Skip Fig3] no data")
        return

    valid_rows.sort(key=lambda row: float(row["top1_drop"]), reverse=True)
    valid_rows = valid_rows[:10]
    names = [format_condition_label(row["name"]) for row in valid_rows]
    top1 = [float(row["top1_drop"]) for row in valid_rows]
    top5 = [float(row.get("top5_drop") or 0) for row in valid_rows]
    x = np.arange(len(names))
    width = 0.35

    fig, ax = plt.subplots(figsize=figure_size(HEIGHT_STANDARD_CM))
    ax.bar(x - width / 2, top1, width, label="Top-1 drop", color="#E74C3C", alpha=0.88)
    ax.bar(x + width / 2, top5, width, label="Top-5 drop", color="#3498DB", alpha=0.88)

    for idx, row in enumerate(valid_rows):
        ast = get_sig_asterisks(sig_map.get(row["name"]))
        if not ast:
            continue
        y_pos = top1[idx] + 0.01 if top1[idx] >= 0 else top1[idx] - 0.02
        ax.text(
            x[idx] - width / 2,
            y_pos,
            ast,
            ha="center",
            va="bottom" if top1[idx] >= 0 else "top",
            fontsize=ASTERISK_SIZE,
            fontweight="bold",
            color="black",
        )

    max_y = max(max(top1), max(top5))
    min_y = min(min(top1), min(top5), 0)
    ax.set_ylim(min_y * 1.15 if min_y < 0 else -0.01, max_y * 1.15)
    ax.axhline(0, color="black", linewidth=0.8, linestyle="--")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=35, ha="right")
    ax.set_ylabel("Accuracy drop")
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.25)

    fig.subplots_adjust(left=0.12, right=0.98, bottom=0.34, top=0.96)
    save_figure(fig, out_dir / "fig3_phase2_top10.png")


def generate_gamma_anomaly_report(rows: list[dict[str, str]], out_dir: Path) -> None:
    gamma_rows = [
        row
        for row in rows
        if "gamma" in row.get("freq_band", "").lower() and row.get("top1_drop") not in ("", "None", None)
    ]
    anomalies = []
    for row in gamma_rows:
        try:
            if float(row["top1_drop"]) < 0:
                anomalies.append(row)
        except ValueError:
            continue

    anomalies.sort(key=lambda row: float(row["top1_drop"]))

    report_lines = [
        "=== Gamma 频段反常现象分析报告 ===",
        "",
        "【现象概述】",
        "在时频消融实验中，通常预期掩码某一频段会导致模型解码性能下降（Accuracy Drop > 0）。",
        "但部分 Gamma 条件出现 Accuracy Drop < 0，提示该频段在部分时间窗中更接近噪声或干扰成分。",
        "",
        "【反常数值区间与频段特征】",
    ]
    for row in anomalies:
        report_lines.append(
            f"- 时间窗: {row['time_window']:<15} | 频段: {row['freq_band']:<12} | Top-1 Drop: {float(row['top1_drop']):.4f}"
        )

    report_lines.extend(
        [
            "",
            "【结论】",
            "Gamma 频段并非模型始终依赖的核心解码信息载体；在特定时间段消除它，可能表现为有效去噪。",
            "",
        ]
    )

    report_path = out_dir / "gamma_anomaly_report.txt"
    report_path.write_text("\n".join(report_lines), encoding="utf-8")
    print(f"  Saved report: {report_path}")


def plot_scaling_curve(
    rows: list[dict[str, str]],
    out_dir: Path,
    sig_map: dict[str, dict[str, float]] | None = None,
) -> None:
    sig_map = sig_map or {}
    data = [row for row in rows if row.get("perturbation") == "scaling"]
    if not data:
        print("  [Skip Fig4] no scaling data")
        return

    conditions = sorted(set(row["condition"] for row in data))
    fig, ax = plt.subplots(figsize=figure_size(HEIGHT_STANDARD_CM))
    for idx, condition in enumerate(conditions):
        subset = sorted(
            [row for row in data if row["condition"] == condition],
            key=lambda row: float(row["param_value"]),
        )
        xs = [float(row["param_value"]) for row in subset]
        ys = [float(row["top1"]) for row in subset]
        color = COLORS[idx % len(COLORS)]
        ax.plot(xs, ys, "o-", color=color, linewidth=1.8, markersize=4.5, label=format_condition_label(condition))

        for point_idx, row in enumerate(subset):
            param_value = float(row["param_value"])
            if param_value == 1.0:
                continue
            cond_name = f"{condition}_scaling_alpha={param_value}"
            ast = get_sig_asterisks(sig_map.get(cond_name))
            if ast:
                ax.text(
                    xs[point_idx],
                    ys[point_idx] + 0.01,
                    ast,
                    ha="center",
                    va="bottom",
                    fontsize=ASTERISK_SIZE,
                    fontweight="bold",
                    color=color,
                )

    baseline_values = [float(row["top1"]) for row in data if float(row["param_value"]) == 1.0]
    if baseline_values:
        ax.axhline(np.mean(baseline_values), color="gray", linestyle="--", linewidth=1.2, label="Baseline")
    ax.axvspan(0.6, 0.8, alpha=0.09, color="orange")
    ax.set_xlim(-0.05, 2.1)
    ax.set_xlabel("Amplitude scale factor (alpha)")
    ax.set_ylabel("Top-1 accuracy")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, loc="lower right", ncol=2)

    fig.subplots_adjust(left=0.12, right=0.98, bottom=0.18, top=0.96)
    save_figure(fig, out_dir / "fig4_phase3a_scaling.png")


def plot_phase_curve(
    rows: list[dict[str, str]],
    out_dir: Path,
    sig_map: dict[str, dict[str, float]] | None = None,
) -> None:
    sig_map = sig_map or {}
    data = [row for row in rows if row.get("perturbation") == "phase_rand"]
    if not data:
        print("  [Skip Fig5] no phase-randomization data")
        return

    conditions = sorted(set(row["condition"] for row in data))
    fig, ax = plt.subplots(figsize=figure_size(HEIGHT_STANDARD_CM))
    for idx, condition in enumerate(conditions):
        subset = sorted(
            [row for row in data if row["condition"] == condition],
            key=lambda row: float(row["param_value"]),
        )
        xs = [float(row["param_value"]) for row in subset]
        ys = [float(row["top1"]) for row in subset]
        color = COLORS[idx % len(COLORS)]
        ax.plot(xs, ys, "s-", color=color, linewidth=1.8, markersize=4.5, label=format_condition_label(condition))

        for point_idx, row in enumerate(subset):
            param_value = float(row["param_value"])
            if param_value == 0.0:
                continue
            cond_name = f"{condition}_phase_rand_rand_ratio={param_value}"
            ast = get_sig_asterisks(sig_map.get(cond_name))
            if ast:
                ax.text(
                    xs[point_idx],
                    ys[point_idx] + 0.01,
                    ast,
                    ha="center",
                    va="bottom",
                    fontsize=ASTERISK_SIZE,
                    fontweight="bold",
                    color=color,
                )

    ax.set_xlim(-0.05, 1.05)
    ax.set_xlabel("Phase randomization ratio")
    ax.set_ylabel("Top-1 accuracy")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, ncol=2)

    fig.subplots_adjust(left=0.12, right=0.98, bottom=0.18, top=0.96)
    save_figure(fig, out_dir / "fig5_phase3b_phase_rand.png")


def plot_noise_curve(
    rows: list[dict[str, str]],
    out_dir: Path,
    sig_map: dict[str, dict[str, float]] | None = None,
) -> None:
    sig_map = sig_map or {}
    data = [row for row in rows if row.get("perturbation") == "gaussian_noise"]
    if not data:
        print("  [Skip Fig6] no noise data")
        return

    conditions = sorted(set(row["condition"] for row in data))
    fig, ax = plt.subplots(figsize=figure_size(HEIGHT_STANDARD_CM))
    for idx, condition in enumerate(conditions):
        subset = sorted(
            [row for row in data if row["condition"] == condition],
            key=lambda row: float(row["param_value"]),
            reverse=True,
        )
        xs = [float(row["param_value"]) for row in subset]
        ys = [float(row["top1"]) for row in subset]
        color = COLORS[idx % len(COLORS)]
        ax.plot(xs, ys, "^-", color=color, linewidth=1.8, markersize=4.8, label=format_condition_label(condition))

        for point_idx, row in enumerate(subset):
            cond_name = f"{condition}_gaussian_noise_snr_db={float(row['param_value'])}"
            ast = get_sig_asterisks(sig_map.get(cond_name))
            if ast:
                ax.text(
                    xs[point_idx],
                    ys[point_idx] + 0.01,
                    ast,
                    ha="center",
                    va="bottom",
                    fontsize=ASTERISK_SIZE,
                    fontweight="bold",
                    color=color,
                )

    ax.axvline(0, color="gray", linestyle=":", linewidth=1.0)
    ax.set_xlabel("SNR (dB)")
    ax.set_ylabel("Top-1 accuracy")
    ax.grid(alpha=0.25)
    ax.legend(frameon=False, ncol=2)

    fig.subplots_adjust(left=0.12, right=0.98, bottom=0.18, top=0.96)
    save_figure(fig, out_dir / "fig6_phase3c_noise.png")


def plot_phase3_bar(
    rows: list[dict[str, str]],
    out_dir: Path,
    sig_map: dict[str, dict[str, float]] | None = None,
) -> None:
    sig_map = sig_map or {}
    valid_rows = [row for row in rows if row.get("name") not in ("baseline", "")]
    if not valid_rows:
        print("  [Skip Fig1] no full-frequency masking data")
        return

    valid_rows.sort(key=lambda row: TW_ORDER.index(row["time_window"]))
    names = [format_condition_label(row["name"]) for row in valid_rows]
    top1 = [float(row["top1_drop"]) for row in valid_rows]
    top5 = [float(row.get("top5_drop") or 0) for row in valid_rows]
    x = np.arange(len(names))
    width = 0.35

    fig, ax = plt.subplots(figsize=figure_size(HEIGHT_STANDARD_CM))
    ax.bar(x - width / 2, top1, width, label="Top-1 drop", color="#E74C3C", alpha=0.88)
    ax.bar(x + width / 2, top5, width, label="Top-5 drop", color="#3498DB", alpha=0.88)

    for idx, row in enumerate(valid_rows):
        ast = get_sig_asterisks(sig_map.get("Phase3_" + row["name"]))
        if not ast:
            continue
        y_pos = top1[idx] + 0.01 if top1[idx] >= 0 else top1[idx] - 0.02
        ax.text(
            x[idx] - width / 2,
            y_pos,
            ast,
            ha="center",
            va="bottom" if top1[idx] >= 0 else "top",
            fontsize=ASTERISK_SIZE,
            fontweight="bold",
            color="black",
        )

    max_y = max(max(top1), max(top5))
    min_y = min(min(top1), min(top5), 0)
    ax.set_ylim(min_y * 1.15 if min_y < 0 else -0.01, max_y * 1.15)
    ax.axhline(0, color="black", linewidth=0.8, linestyle="--")
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylabel("Accuracy drop")
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.25)

    fig.subplots_adjust(left=0.12, right=0.98, bottom=0.18, top=0.96)
    save_figure(fig, out_dir / "fig1_phase1_full_freq.png")


def plot_phase2_summary(
    rows: list[dict[str, str]],
    out_dir: Path,
    sig_map: dict[str, dict[str, float]] | None = None,
) -> None:
    sig_map = sig_map or {}
    conditions = sorted(set(row["condition"] for row in rows))
    if not conditions:
        print("  [Skip Fig7] no summary data")
        return

    perturbation_info = [
        ("scaling", 0.0, "Scaling"),
        ("phase_rand", 1.0, "Phase randomization"),
        ("gaussian_noise", -10.0, "Gaussian noise"),
    ]

    x = np.arange(len(conditions))
    width = 0.25
    fig, ax = plt.subplots(figsize=figure_size(HEIGHT_TALL_CM))

    all_drops: list[float] = []
    for bar_idx, (perturbation, endpoint, label) in enumerate(perturbation_info):
        drops = []
        for condition in conditions:
            matched = [
                row
                for row in rows
                if row["condition"] == condition
                and row["perturbation"] == perturbation
                and abs(float(row["param_value"]) - endpoint) < 0.01
            ]
            drop_value = float(matched[0]["top1_drop"]) if matched else 0.0
            drops.append(drop_value)
            all_drops.append(drop_value)

            if not matched:
                continue
            if perturbation == "scaling":
                cond_name = f"{condition}_scaling_alpha={endpoint}"
            elif perturbation == "phase_rand":
                cond_name = f"{condition}_phase_rand_rand_ratio={endpoint}"
            else:
                cond_name = f"{condition}_gaussian_noise_snr_db={endpoint}"

            ast = get_sig_asterisks(sig_map.get(cond_name))
            if ast:
                x_pos = x[conditions.index(condition)] + (bar_idx - 1) * width
                y_pos = drop_value + 0.01 if drop_value >= 0 else drop_value - 0.02
                ax.text(
                    x_pos,
                    y_pos,
                    ast,
                    ha="center",
                    va="bottom" if drop_value >= 0 else "top",
                    fontsize=ASTERISK_SIZE,
                    fontweight="bold",
                    color="black",
                )

        ax.bar(x + (bar_idx - 1) * width, drops, width, label=label, color=COLORS[bar_idx], alpha=0.88)

    max_y = max(all_drops) if all_drops else 0
    min_y = min(all_drops + [0]) if all_drops else 0
    ax.set_ylim(min_y * 1.15 if min_y < 0 else -0.01, max_y * 1.15 if max_y != 0 else 0.1)
    ax.axhline(0, color="black", linewidth=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels([format_condition_label(condition) for condition in conditions])
    ax.set_ylabel("Top-1 accuracy drop")
    ax.legend(frameon=False, loc="upper right")
    ax.grid(axis="y", alpha=0.25)

    fig.subplots_adjust(left=0.12, right=0.98, bottom=0.18, top=0.96)
    save_figure(fig, out_dir / "fig7_phase3_summary.png")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Visualization for the temporal ablation figures")
    parser.add_argument("--phase", type=int, choices=[1, 2, 3, 12, 123], default=123)
    parser.add_argument("--phase1-csv", type=Path, default=PHASE1_CSV)
    parser.add_argument("--phase2-csv", type=Path, default=PHASE2_CSV)
    parser.add_argument("--phase3-csv", type=Path, default=PHASE3_CSV)
    parser.add_argument("--mcnemar-csv", type=Path, default=MCNEMAR_CSV)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_DIR)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    print(f"[Visualize] Output dir: {args.output_dir}")

    sig_map = load_mcnemar_fdr(args.mcnemar_csv) if args.mcnemar_csv else {}

    if args.phase in (1, 12, 123):
        print("\n--- Temporal STFT figures ---")
        data, _baseline_top1 = load_phase1(args.phase1_csv)
        phase1_rows = load_csv_rows(args.phase1_csv)
        if data:
            plot_heatmap(data, args.output_dir, sig_map=sig_map)
        else:
            print("  [Skip Fig2] Phase 1 CSV not found or empty")
        if phase1_rows:
            plot_phase1_bar(phase1_rows, args.output_dir, sig_map=sig_map)
            generate_gamma_anomaly_report(phase1_rows, args.output_dir)

    if args.phase in (2, 12, 123):
        print("\n--- Perturbation figures ---")
        phase2_rows = load_csv_rows(args.phase2_csv)
        if phase2_rows:
            plot_scaling_curve(phase2_rows, args.output_dir, sig_map=sig_map)
            plot_phase_curve(phase2_rows, args.output_dir, sig_map=sig_map)
            plot_noise_curve(phase2_rows, args.output_dir, sig_map=sig_map)
            plot_phase2_summary(phase2_rows, args.output_dir, sig_map=sig_map)
        else:
            print("  [Skip Phase 2] Phase 2 CSV not found or empty")

    if args.phase in (3, 123):
        print("\n--- Full-frequency masking figure ---")
        phase3_rows = load_csv_rows(args.phase3_csv)
        if phase3_rows:
            plot_phase3_bar(phase3_rows, args.output_dir, sig_map=sig_map)
        else:
            print("  [Skip Fig1] Phase 3 CSV not found or empty")

    print(f"\n[OK] Unified temporal figures saved to: {args.output_dir}")


if __name__ == "__main__":
    main()
