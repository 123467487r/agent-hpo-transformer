"""Benchmark clutter-suppression methods on clean and perturbed scene_0001 data.

Methods compared:
  diff : ideal background subtraction, R = scene - background
  mean : realistic multi-trace mean subtraction, R = scene - mean(scene over traces)
  rpca : low-rank + sparse decomposition of scene, R = sparse component S

Metrics (all relative to the known target window of the clean scene):
  alpha       projection coefficient of R onto the clean diff template in the
              target window (1.0 = target fully preserved)
  target_amp  alpha * clean target peak
  clutter_rms RMS of R in the wall region (samples 60..320, depth ~0.17-0.90 m)
  snr_db      20*log10(target_amp / clutter_rms)  (clipped for plotting)

Outputs:
  results/benchmarks/perturbation_benchmark.csv
  results/benchmarks/perturbation_benchmark.png

Usage:
    python scripts/perturbation_benchmark.py
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import DATA_DIR, PROJECT_ROOT

RESULTS_DIR = PROJECT_ROOT / "results" / "benchmarks"
SIM_DIR = DATA_DIR.parent
PERT_DIR = DATA_DIR.parent / "perturbations"

CASES = [
    ("clean", "clean", SIM_DIR / "v1" / "scene_0001"),
    ("awgn_30dB", "awgn", PERT_DIR / "v1_perturbed_snr30" / "scene_0001"),
    ("awgn_20dB", "awgn", PERT_DIR / "v1_perturbed_snr20" / "scene_0001"),
    ("awgn_10dB", "awgn", PERT_DIR / "v1_perturbed_snr10" / "scene_0001"),
    ("jitter_20ps", "jitter", PERT_DIR / "v1_perturbed_jitter20ps" / "scene_0001"),
    ("jitter_50ps", "jitter", PERT_DIR / "v1_perturbed_jitter50ps" / "scene_0001"),
    ("jitter_100ps", "jitter", PERT_DIR / "v1_perturbed_jitter100ps" / "scene_0001"),
    ("gain_5pct", "gain", PERT_DIR / "v1_perturbed_gain05" / "scene_0001"),
    ("gain_10pct", "gain", PERT_DIR / "v1_perturbed_gain10" / "scene_0001"),
    ("dropout_5pct", "dropout", PERT_DIR / "v1_perturbed_dropout05" / "scene_0001"),
    ("dropout_10pct", "dropout", PERT_DIR / "v1_perturbed_dropout10" / "scene_0001"),
]

METHODS = ["diff", "mean", "rpca"]
WALL_SAMPLE_LO = 60
WALL_SAMPLE_HI = 320


def rpca(M: np.ndarray, lam: float | None = None, tol: float = 1e-6,
         max_iter: int = 150, rho: float = 1.5):
    """Inexact ALM robust PCA: M ~ L + S (low-rank + sparse)."""
    X = M.astype(np.float64)
    m, n = X.shape
    if lam is None:
        lam = 1.0 / np.sqrt(max(m, n))
    scale = float(np.max(np.abs(X))) or 1.0
    Xs = X / scale
    norm_two = np.linalg.norm(Xs, 2)
    norm_inf = np.linalg.norm(Xs, np.inf) / lam
    Y = Xs / max(norm_two, norm_inf)
    mu = 1.25 / norm_two
    mu_max = mu * 1e7
    L = np.zeros_like(Xs)
    S = np.zeros_like(Xs)
    iters = 0
    for iters in range(1, max_iter + 1):
        U, s, Vt = np.linalg.svd(Xs - S + Y / mu, full_matrices=False)
        L = (U * np.maximum(s - 1.0 / mu, 0.0)) @ Vt
        temp = Xs - L + Y / mu
        S = np.sign(temp) * np.maximum(np.abs(temp) - lam / mu, 0.0)
        Z = Xs - L - S
        Y = Y + mu * Z
        mu = min(mu * rho, mu_max)
        rel = np.linalg.norm(Z, "fro") / (np.linalg.norm(Xs, "fro") + 1e-12)
        if rel < tol:
            break
    return L * scale, S * scale, iters


def main() -> None:
    clean_dir = SIM_DIR / "v1" / "scene_0001"
    clean_meta = json.loads((clean_dir / "meta.json").read_text(encoding="utf-8"))
    apex_trace = int(clean_meta["targets"][0]["apex_trace"])
    apex_sample = int(clean_meta["targets"][0]["apex_sample"])
    clean_diff = np.load(clean_dir / "diff.npy").astype(np.float64)

    t_lo, t_hi = max(0, apex_trace - 4), apex_trace + 4
    s_lo, s_hi = max(0, apex_sample - 40), apex_sample + 40
    template = np.zeros_like(clean_diff)
    template[t_lo:t_hi + 1, s_lo:s_hi + 1] = clean_diff[t_lo:t_hi + 1, s_lo:s_hi + 1]
    denom = float(np.sum(template * template))
    clean_peak = float(np.abs(template).max())

    def metrics(R: np.ndarray) -> tuple[float, float, float, float]:
        R = R.astype(np.float64)
        alpha = float(np.sum(R * template) / denom)
        target_amp = alpha * clean_peak
        clutter = R[:, WALL_SAMPLE_LO:WALL_SAMPLE_HI]
        clutter_rms = float(np.sqrt(np.mean(clutter ** 2))) + 1e-9
        snr_db = 20.0 * np.log10(max(abs(target_amp), 1e-9) / clutter_rms)
        return alpha, target_amp, clutter_rms, snr_db

    rows = []
    for case, group, scene_dir in CASES:
        if not (scene_dir / "scene.npy").exists():
            print(f"skip {case}: missing {scene_dir}")
            continue
        scene = np.load(scene_dir / "scene.npy")
        diff = np.load(scene_dir / "diff.npy")

        residuals = {
            "diff": diff,
            "mean": scene - scene.mean(axis=0, keepdims=True),
        }
        _, S, iters = rpca(scene)
        residuals["rpca"] = S

        for method in METHODS:
            alpha, target_amp, clutter_rms, snr_db = metrics(residuals[method])
            rows.append({
                "case": case,
                "group": group,
                "method": method,
                "alpha": round(alpha, 4),
                "target_amp": round(target_amp, 3),
                "clutter_rms": round(clutter_rms, 4),
                "snr_db": round(snr_db, 2),
                "rpca_iters": iters if method == "rpca" else "",
            })

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    csv_path = RESULTS_DIR / "perturbation_benchmark.csv"
    with csv_path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    # Console table
    print(f"{'case':<14} {'method':<6} {'alpha':>7} {'target':>8} {'clutRMS':>9} {'snr_dB':>9}")
    for r in rows:
        print(f"{r['case']:<14} {r['method']:<6} {r['alpha']:7.3f} {r['target_amp']:8.2f} "
              f"{r['clutter_rms']:9.2f} {r['snr_db']:9.2f}")

    # Plot: 2x2 panels, SNR vs perturbation level (clipped at 30 dB for display)
    by_case = {(r["case"], r["method"]): r for r in rows}
    panels = [
        ("awgn", ["awgn_30dB", "awgn_20dB", "awgn_10dB"], ["30 dB", "20 dB", "10 dB"],
         "AWGN (receiver SNR, milder -> harsher)"),
        ("jitter", ["jitter_20ps", "jitter_50ps", "jitter_100ps"], ["20 ps", "50 ps", "100 ps"],
         "Per-trace time jitter"),
        ("gain", ["gain_5pct", "gain_10pct"], ["5%", "10%"],
         "Per-trace gain jitter"),
        ("dropout", ["dropout_5pct", "dropout_10pct"], ["5%", "10%"],
         "Dropped traces"),
    ]
    colors = {"diff": "#1f77b4", "mean": "#ff7f0e", "rpca": "#2ca02c"}
    markers = {"diff": "o", "mean": "s", "rpca": "^"}
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), dpi=140)
    for ax, (group, cases, labels, title) in zip(axes.ravel(), panels):
        x = np.arange(len(cases))
        for method in METHODS:
            y = [min(by_case[(c, method)]["snr_db"], 30.0) for c in cases]
            ax.plot(x, y, marker=markers[method], color=colors[method],
                    linewidth=1.8, label=method)
        ax.set_xticks(x)
        ax.set_xticklabels(labels)
        ax.set_title(title)
        ax.set_ylabel("target / residual-wall SNR (dB)")
        ax.set_ylim(-20, 32)
        ax.grid(True, alpha=0.3)
        ax.axhline(0, color="gray", linewidth=0.8, linestyle="--")
    axes[0, 0].legend(loc="lower left")
    fig.suptitle("Clutter-suppression benchmark on scene_0001 (SNR clipped at 30 dB; "
                 "clean > 90 dB)", fontsize=10)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    png_path = RESULTS_DIR / "perturbation_benchmark.png"
    fig.savefig(png_path, bbox_inches="tight")
    plt.close(fig)

    print(f"\nsaved: {csv_path}")
    print(f"saved: {png_path}")


if __name__ == "__main__":
    main()
