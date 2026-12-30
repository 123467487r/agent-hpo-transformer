"""Minimal comparison of traditional GPR baselines on one scene.

Two stages, matching the thesis topic (clutter suppression + imaging):

Stage 1 - clutter / wall clutter suppression (input: scene.npy)
    background (oracle, scene - background)   ideal upper bound
    mean        (scene - mean over traces)    classic multi-trace baseline
    TSVD        (remove top-1 singular component, k=1)
    RPCA        (inexact ALM low-rank + sparse, sparse part S)

Stage 2 - imaging / reconstruction from the suppressed B-scan
    BP/DAS      back-projection / delay-and-sum
                  known wall  : layered-air/wall Snell travel times (our BP)
                  unknown wall: homogeneous air velocity (no wall correction)
    Stolt f-k   Stolt (1978) constant-velocity f-k migration, following the
                IRLIB/GPRPy fkmig structure (AlainPlattner/irlib, CREWES terms:
                research/teaching use only)
                  known wall  : subtract vertical wall optical delay first
                  unknown wall: no wall correction
    Kirchhoff   diffraction-stack (Kirchhoff) migration, constant velocity
                  known wall  : subtract vertical wall optical delay first
                  unknown wall: no wall correction

Evaluation
    clutter stage : target template alpha, target_amp, clutter_rms, snr_db
                    (same definitions as perturbation_benchmark.py)
    imaging stage : peak location (x, y) of |image| and Euclidean error to the
                    true target front-surface point (x_t, y_t - r_t)

Outputs (results/baselines/):
    v1_scene_0001_clutter_methods.png
    v1_scene_0001_imaging_comparison.png
    comparison_clutter.csv
    comparison_imaging.csv

Usage:
    python scripts/baseline_compare.py
    python scripts/baseline_compare.py --data-dir data/sim/v1 --scene scene_0001
"""

from __future__ import annotations

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
from scipy.signal import hilbert

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle

from common import C0, DATA_DIR, PROJECT_ROOT, scene_dir
from bp_dataset_3d import _layered_time_half
from perturbation_benchmark import rpca

# ------------------------- common evaluation grid -------------------------
X_GRID = np.arange(0.30, 3.101, 0.02)
Y_GRID = np.arange(1.15, 2.251, 0.02)
WALL_SAMPLE_LO, WALL_SAMPLE_HI = 60, 320


def _acq(meta):
    a = meta["acquisition"]
    dt = float(meta["data"]["dt_s"])
    n_tr = int(a["n_traces"])
    n_s = int(meta["data"]["shape"][1])
    tx = float(a["src_x0_m"]) + float(a["trace_step_m"]) * np.arange(n_tr)
    rx = tx + float(a["rx_offset_m"])
    t0 = np.sqrt(2.0) / float(a["f0_hz"])
    return a, dt, n_s, tx, rx, t0


# ------------------------- stage 1: clutter methods -------------------------
def clutter_methods(scene: np.ndarray, background: np.ndarray):
    out: dict[str, np.ndarray] = {}
    rt: dict[str, float] = {}
    t = time.perf_counter()
    out["background (oracle)"] = scene - background
    rt["background (oracle)"] = time.perf_counter() - t
    t = time.perf_counter()
    out["mean"] = scene - scene.mean(axis=0, keepdims=True)
    rt["mean"] = time.perf_counter() - t
    t = time.perf_counter()
    U, S, Vt = np.linalg.svd(scene, full_matrices=False)
    out["TSVD (k=1)"] = scene - (U[:, :1] * S[:1]) @ Vt[:1, :]
    rt["TSVD (k=1)"] = time.perf_counter() - t
    t = time.perf_counter()
    _, S_rpca, _ = rpca(scene)
    out["RPCA"] = S_rpca
    rt["RPCA"] = time.perf_counter() - t
    return out, rt


def clutter_metrics(R: np.ndarray, diff: np.ndarray, meta: dict) -> dict:
    t = meta["targets"][0]
    sw = t["search_window"]
    tr0, tr1 = int(sw["trace_lo"]), int(sw["trace_hi"])
    sp0, sp1 = int(sw["sample_lo"]), int(sw["sample_hi"])
    tpl = diff[tr0:tr1 + 1, sp0:sp1 + 1]
    win = R[tr0:tr1 + 1, sp0:sp1 + 1]
    alpha = float(np.sum(win * tpl) / np.sum(tpl * tpl))
    clean_peak = float(np.abs(tpl).max())
    target_amp = abs(alpha) * clean_peak
    clutter_rms = float(np.sqrt(np.mean(R[:, WALL_SAMPLE_LO:WALL_SAMPLE_HI] ** 2)))
    if clutter_rms < 1e-9:
        snr_db = 999.0
    else:
        snr_db = float(20.0 * np.log10(max(target_amp, 1e-12) / clutter_rms))
    return {"alpha": alpha, "target_amp": target_amp,
            "clutter_rms": clutter_rms, "snr_db": snr_db}


# ------------------------- stage 2: imaging methods -------------------------
def bp_snell(R: np.ndarray, meta: dict, xs=X_GRID, ys=Y_GRID) -> np.ndarray:
    """Back-projection with Snell-corrected air/wall/air travel times."""
    a, dt, n_s, tx, rx, t0 = _acq(meta)
    w = meta["wall"]
    wall_t = float(w["thickness_actual_m"])
    epsr = float(w["epsr"])
    y_ant = float(a["src_y_m"])
    env = np.abs(hilbert(R, axis=1))
    t = np.arange(n_s) * dt
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    img = np.zeros_like(X)
    for i in range(len(tx)):
        tau = (t0 + _layered_time_half(X - tx[i], Y, wall_t, epsr, y_ant)
               + _layered_time_half(X - rx[i], Y, wall_t, epsr, y_ant))
        img += np.interp(tau, t, env[i], left=0.0, right=0.0)
    return img / (img.max() + 1e-12)


def bp_homog(R: np.ndarray, meta: dict, xs=X_GRID, ys=Y_GRID) -> np.ndarray:
    """Back-projection / DAS with homogeneous air velocity (unknown wall)."""
    a, dt, n_s, tx, rx, t0 = _acq(meta)
    y_ant = float(a["src_y_m"])
    x_mid = 0.5 * (tx + rx)
    env = np.abs(hilbert(R, axis=1))
    t = np.arange(n_s) * dt
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    img = np.zeros_like(X)
    for i in range(len(tx)):
        tau = t0 + 2.0 * np.sqrt((X - x_mid[i]) ** 2 + (Y - y_ant) ** 2) / C0
        img += np.interp(tau, t, env[i], left=0.0, right=0.0)
    return img / (img.max() + 1e-12)


def _shifted_trace(R: np.ndarray, dt: float, delay_s: float):
    k0 = int(round(delay_s / dt))
    if k0 >= R.shape[1] - 4:
        raise ValueError("delay shift removes all samples")
    return R[:, k0:], np.arange(R.shape[1] - k0) * dt


def stolt_fk(R: np.ndarray, meta: dict, wall_delay_s: float = 0.0):
    """Stolt f-k migration (constant velocity C0).

    Returns (x_mid, y_abs, abs_image) with depth y = y_ant + v*t/2 below antenna.
    Implementation follows the structure of irlib fkmig / GPRPy fkMigration
    (AlainPlattner/irlib; CREWES academic/research terms).
    """
    a, dt, n_s, tx, rx, t0 = _acq(meta)
    y_ant = float(a["src_y_m"])
    v = C0
    dx = float(a["trace_step_m"])
    x_mid = 0.5 * (tx + rx)
    D, tt = _shifted_trace(R, dt, t0 + wall_delay_s)
    nsamp, ntr = D.shape[1], D.shape[0]
    D = D.T.astype(np.float64)  # (nsamp, ntr)

    def nextpow2(val):
        return int(np.ceil(np.log2(val)))

    ve = v / 2.0
    fnyq = 1.0 / (2.0 * dt)
    tmax = (nsamp - 1) * dt
    xmax = (ntr - 1) * dx
    fmax = 0.8 * fnyq
    tpad = 0.5 * tmax
    xpad = 0.5 * xmax
    nsampnew = 2 ** nextpow2(nsamp + tpad / dt + 1)
    ntrnew = 2 ** nextpow2(ntr + xpad / dx + 1)
    Dp = np.zeros((nsampnew, ntrnew))
    Dp[:nsamp, :ntr] = D
    spec_f = np.fft.fft(Dp, axis=0)[:nsampnew // 2 + 1]
    nf = spec_f.shape[0]
    df = 1.0 / (nsampnew * dt)
    f = np.arange(nf) * df
    spec_k = np.fft.ifft(spec_f.T, n=ntrnew, axis=0).T  # (nf, ntrnew)
    kx = np.fft.fftfreq(ntrnew, d=dx)
    kz = np.arange(nf) * df / ve
    out = np.zeros_like(spec_k)
    for j in range(ntrnew):
        tmp = spec_k[:, j].copy()
        fmin = abs(kx[j]) * ve
        tmp[f < fmin] = 0.0
        fmap = ve * np.sqrt(kx[j] ** 2 + kz ** 2)
        valid = fmap <= min(fmax, f[-1])
        if not np.any(valid):
            continue
        idx = np.where(valid)[0]
        re = np.interp(fmap[idx], f, tmp.real)
        im = np.interp(fmap[idx], f, tmp.imag)
        scale = np.ones(len(idx))
        nz = idx > 0
        scale[nz] = ve * kz[idx[nz]] / fmap[idx[nz]]
        out[idx, j] = (re + 1j * im) * scale
    specfx = np.fft.fft(out, n=ntrnew, axis=1)
    full = np.zeros((nsampnew, ntrnew), dtype=complex)
    full[:nf] = specfx
    full[nf:] = np.conj(specfx[nf - 2:0:-1])
    Dmig = np.fft.ifft(full, axis=0).real
    Dmig = Dmig[:nsamp, :ntr]
    y_abs = y_ant + ve * tt
    return x_mid, y_abs, np.abs(Dmig)


def kirchhoff(R: np.ndarray, meta: dict, wall_delay_s: float = 0.0,
              xs=X_GRID, ys=Y_GRID) -> np.ndarray:
    """Constant-velocity Kirchhoff diffraction-stack migration."""
    a, dt, n_s, tx, rx, t0 = _acq(meta)
    y_ant = float(a["src_y_m"])
    x_mid = 0.5 * (tx + rx)
    D, tt = _shifted_trace(R, dt, t0 + wall_delay_s)
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    Z = Y - y_ant
    img = np.zeros_like(X)
    for i in range(len(x_mid)):
        r = np.sqrt((X - x_mid[i]) ** 2 + Z ** 2)
        tau = 2.0 * r / C0
        w = Z / np.maximum(r, 1e-9)  # obliquity weight cos(theta)
        img += w * np.interp(tau, tt, D[i], left=0.0, right=0.0)
    return np.abs(img)


def _peak(xs, ys, img):
    j, i = np.unravel_index(np.argmax(np.abs(img)), img.shape)
    return float(xs[j]), float(ys[i]), float(np.abs(img[j, i]))


def run_imaging(R: np.ndarray, meta: dict, xs=X_GRID, ys=Y_GRID):
    """Return {method: (peak_x, peak_y, peak_val, runtime_s)} for both wall settings."""
    w = meta["wall"]
    wall_t = float(w["thickness_actual_m"])
    epsr = float(w["epsr"])
    delay_known = 2.0 * (np.sqrt(epsr) - 1.0) * wall_t / C0
    rows = []
    t_start = time.perf_counter()
    img = bp_snell(R, meta, xs, ys)
    px, py, pv = _peak(xs, ys, img)
    rows.append(("known", "BP/DAS (Snell)", px, py, pv, time.perf_counter() - t_start))
    t_start = time.perf_counter()
    x_s, y_s, img_s = stolt_fk(R, meta, wall_delay_s=delay_known)
    mask_y = (y_s >= ys[0]) & (y_s <= ys[-1])
    mask_x = (x_s >= xs[0]) & (x_s <= xs[-1])
    sub = img_s[np.ix_(mask_y, mask_x)].T
    px, py, pv = _peak(x_s[mask_x], y_s[mask_y], sub)
    rows.append(("known", "Stolt f-k", px, py, pv, time.perf_counter() - t_start))
    t_start = time.perf_counter()
    img_k = kirchhoff(R, meta, wall_delay_s=delay_known, xs=xs, ys=ys)
    px, py, pv = _peak(xs, ys, img_k)
    rows.append(("known", "Kirchhoff", px, py, pv, time.perf_counter() - t_start))
    # ---------- unknown wall (no wall correction) ----------
    t_start = time.perf_counter()
    img = bp_homog(R, meta, xs, ys)
    px, py, pv = _peak(xs, ys, img)
    rows.append(("unknown", "BP/DAS (homog.)", px, py, pv, time.perf_counter() - t_start))
    t_start = time.perf_counter()
    x_s, y_s, img_s = stolt_fk(R, meta, wall_delay_s=0.0)
    mask_y = (y_s >= ys[0]) & (y_s <= ys[-1])
    mask_x = (x_s >= xs[0]) & (x_s <= xs[-1])
    sub = img_s[np.ix_(mask_y, mask_x)].T
    px, py, pv = _peak(x_s[mask_x], y_s[mask_y], sub)
    rows.append(("unknown", "Stolt f-k", px, py, pv, time.perf_counter() - t_start))
    t_start = time.perf_counter()
    img_k = kirchhoff(R, meta, wall_delay_s=0.0, xs=xs, ys=ys)
    px, py, pv = _peak(xs, ys, img_k)
    rows.append(("unknown", "Kirchhoff", px, py, pv, time.perf_counter() - t_start))
    return rows


# ------------------------- plots -------------------------
def plot_clutter(methods: dict, meta: dict, metrics: dict, out_path: Path, scene_id: str):
    a, dt, n_s, tx, rx, t0 = _acq(meta)
    diff = methods["background (oracle)"]
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.5), constrained_layout=True)
    names = ["background (oracle)", "mean", "TSVD (k=1)", "RPCA"]
    n_show = min(n_s, 900)
    depth = np.arange(n_show) * C0 * dt / 2.0
    for ax, name in zip(axes.ravel(), names):
        R = methods[name]
        vmax = np.percentile(np.abs(R[:, :n_show]), 99.7)
        im = ax.imshow(R[:, :n_show].T, aspect="auto", origin="upper",
                       extent=[tx[0], tx[-1], depth[-1], depth[0]],
                       cmap="RdBu_r", vmin=-vmax, vmax=vmax)
        tt = meta["targets"][0]
        ax.add_patch(Circle((float(tt["x_m"]), float(tt["y_m"])), float(tt["r_m"]),
                            fill=False, ec="lime", lw=1.3, ls="--"))
        m = metrics[name]
        snr_txt = ">150" if m["snr_db"] > 150 else f"{m['snr_db']:.1f}"
        ax.set_title(f"{name}   SNR={snr_txt} dB, alpha={m['alpha']:.2f}", fontsize=10)
        ax.set_xlabel("x (m)")
        ax.set_ylabel("apparent depth c·t/2 (m)")
        ax.set_ylim(depth[-1], 0)
        fig.colorbar(im, ax=ax, fraction=0.03, pad=0.02)
    fig.suptitle(f"{scene_id}: clutter suppression baselines on raw scene.npy "
                 f"(green dashed = true target)", fontsize=12)
    fig.savefig(out_path, dpi=170, bbox_inches="tight")
    plt.close(fig)
    print("saved:", out_path)


def plot_imaging(mean_R: np.ndarray, meta: dict, out_path: Path, scene_id: str,
                 xs=X_GRID, ys=Y_GRID):
    w = meta["wall"]
    wall_t = float(w["thickness_actual_m"])
    epsr = float(w["epsr"])
    delay_known = 2.0 * (np.sqrt(epsr) - 1.0) * wall_t / C0
    a, dt, n_s, tx, rx, t0 = _acq(meta)
    y_ant = float(a["src_y_m"])

    fig, axes = plt.subplots(2, 3, figsize=(16.5, 8.2), constrained_layout=True)
    tt = meta["targets"][0]
    ref_x = float(tt["x_m"])
    ref_y = float(tt["y_m"]) - float(tt["r_m"])

    # row 0: known wall
    images_known = [
        ("BP/DAS (Snell)", xs, ys, bp_snell(mean_R, meta, xs, ys)),
        ("Stolt f-k (wall delay compensated)", None, None,
         stolt_fk(mean_R, meta, wall_delay_s=delay_known)),
        ("Kirchhoff (wall delay compensated)", xs, ys,
         kirchhoff(mean_R, meta, wall_delay_s=delay_known, xs=xs, ys=ys)),
    ]
    for ax, (name, xg, yg, img) in zip(axes[0], images_known):
        if xg is None:
            x_s, y_s, im_s = img
            extent = [x_s[0] - 0.024, x_s[-1] + 0.024, y_s[-1], y_s[0]]
            ymin, ymax = ys[0], ys[-1]
            mask_y = (y_s >= ymin) & (y_s <= ymax)
            mask_x = (x_s >= xs[0]) & (x_s <= xs[-1])
            sub = im_s[np.ix_(mask_y, mask_x)].T
            px, py, _ = _peak(x_s[mask_x], y_s[mask_y], sub)
            vmax = np.percentile(im_s[np.ix_(mask_y, mask_x)], 99.5)
            ax.imshow(im_s, aspect="auto", origin="upper", extent=extent,
                      cmap="inferno", vmin=0, vmax=vmax)
        else:
            px, py, _ = _peak(xg, yg, img)
            ax.imshow(img.T, aspect="auto", origin="upper",
                      extent=[xg[0], xg[-1], yg[-1], yg[0]],
                      cmap="inferno", vmin=0, vmax=np.percentile(img, 99.5))
        ax.plot(ref_x, ref_y, marker="+", color="cyan", ms=10)
        ax.plot(px, py, marker="o", mfc="none", mec="lime", ms=10)
        err = np.hypot(px - ref_x, py - ref_y)
        ax.set_title(f"known wall | {name}\npeak=({px:.2f}, {py:.2f}) m, err={err*100:.1f} cm",
                     fontsize=9.5)
        ax.set_xlabel("x (m)")
        ax.set_ylabel("y (depth, m)")
        ax.set_ylim(ys[-1], ys[0])

    # row 1: unknown wall
    images_unknown = [
        ("BP/DAS (homogeneous air)", xs, ys, bp_homog(mean_R, meta, xs, ys)),
        ("Stolt f-k (no wall correction)", None, None, stolt_fk(mean_R, meta, wall_delay_s=0.0)),
        ("Kirchhoff (no wall correction)", xs, ys, kirchhoff(mean_R, meta, wall_delay_s=0.0, xs=xs, ys=ys)),
    ]
    for ax, (name, xg, yg, img) in zip(axes[1], images_unknown):
        if xg is None:
            x_s, y_s, im_s = img
            extent = [x_s[0] - 0.024, x_s[-1] + 0.024, y_s[-1], y_s[0]]
            ymin, ymax = ys[0], ys[-1]
            mask_y = (y_s >= ymin) & (y_s <= ymax)
            mask_x = (x_s >= xs[0]) & (x_s <= xs[-1])
            sub = im_s[np.ix_(mask_y, mask_x)].T
            px, py, _ = _peak(x_s[mask_x], y_s[mask_y], sub)
            vmax = np.percentile(im_s[np.ix_(mask_y, mask_x)], 99.5)
            ax.imshow(im_s, aspect="auto", origin="upper", extent=extent,
                      cmap="inferno", vmin=0, vmax=vmax)
        else:
            px, py, _ = _peak(xg, yg, img)
            ax.imshow(img.T, aspect="auto", origin="upper",
                      extent=[xg[0], xg[-1], yg[-1], yg[0]],
                      cmap="inferno", vmin=0, vmax=np.percentile(img, 99.5))
        ax.plot(ref_x, ref_y, marker="+", color="cyan", ms=10)
        ax.plot(px, py, marker="o", mfc="none", mec="lime", ms=10)
        err = np.hypot(px - ref_x, py - ref_y)
        ax.set_title(f"unknown wall | {name}\npeak=({px:.2f}, {py:.2f}) m, err={err*100:.1f} cm",
                     fontsize=9.5)
        ax.set_xlabel("x (m)")
        ax.set_ylabel("y (depth, m)")
        ax.set_ylim(ys[-1], ys[0])

    fig.suptitle(f"{scene_id}: imaging baselines on mean-subtracted raw B-scan "
                 f"(cyan + = true target front, green o = image peak)", fontsize=12)
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print("saved:", out_path)


def plot_bars(clutter_rows, imaging_rows, out_path: Path, scene_id: str):
    """Bar-chart statistics: clutter SNR/runtime, imaging error/runtime."""
    fig, axes = plt.subplots(2, 2, figsize=(12.5, 8.8), constrained_layout=True)
    colors = ["#8c8c8c", "#4c72b0", "#dd8452", "#55a868"]

    # (a) clutter SNR
    ax = axes[0, 0]
    names = [r["method"] for r in clutter_rows]
    snr = [min(float(r["snr_db"]), 160.0) for r in clutter_rows]
    short = ["background\n(oracle)", "mean", "TSVD\n(k=1)", "RPCA"]
    bars = ax.bar(range(len(names)), snr, color=colors, edgecolor="0.25")
    for b, v, r in zip(bars, snr, clutter_rows):
        ax.text(b.get_x() + b.get_width() / 2, v + 2, f"{v:.1f} dB\nalpha={float(r['alpha']):.2f}",
                ha="center", va="bottom", fontsize=8)
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(short, fontsize=8.5)
    ax.set_ylabel("target / residual-wall SNR (dB)")
    ax.set_ylim(0, 190)
    ax.set_title("(a) Clutter suppression: SNR (higher is better)", fontsize=10)
    ax.grid(axis="y", alpha=0.3)

    # (b) clutter runtime
    ax = axes[0, 1]
    crt = [max(float(r.get("runtime_s", 1e-4)), 1e-4) for r in clutter_rows]
    bars = ax.bar(range(len(names)), crt, color=colors, edgecolor="0.25")
    ax.set_yscale("log")
    for b, v in zip(bars, crt):
        ax.text(b.get_x() + b.get_width() / 2, v * 1.25, f"{v*1000:.1f} ms",
                ha="center", va="bottom", fontsize=8)
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(short, fontsize=8.5)
    ax.set_ylim(min(crt) * 0.5, max(crt) * 3.5)
    ax.set_ylabel("runtime (s, log scale)")
    ax.set_title("(b) Clutter suppression: runtime (lower is better)", fontsize=10)
    ax.grid(axis="y", alpha=0.3)

    # rows for imaging: mean clutter suppression
    mean_rows = [r for r in imaging_rows if r["clutter_method"] == "mean"]
    methods = ["BP/DAS (Snell)", "Stolt f-k", "Kirchhoff"]
    short_m = ["BP/DAS", "Stolt f-k", "Kirchhoff"]

    # (c) localization error grouped bars known vs unknown
    ax = axes[1, 0]
    known = []
    unknown = []
    for m in methods:
        rk = next(r for r in mean_rows if r["imaging_method"].startswith(m.split(" ")[0])
                  and r["wall_setting"] == "known") if m != "Stolt f-k" else \
            next(r for r in mean_rows if r["imaging_method"] == "Stolt f-k" and r["wall_setting"] == "known")
        ru = next(r for r in mean_rows if (r["imaging_method"].startswith(m.split(" ")[0])
                  if m != "Stolt f-k" else r["imaging_method"] == "Stolt f-k")
                  and r["wall_setting"] == "unknown")
        known.append(float(rk["err_dist_m"]) * 100.0)
        unknown.append(float(ru["err_dist_m"]) * 100.0)
    x = np.arange(len(methods))
    w = 0.36
    b1 = ax.bar(x - w / 2, known, w, color="#4c72b0", edgecolor="0.25", label="known wall")
    b2 = ax.bar(x + w / 2, unknown, w, color="#c44e52", edgecolor="0.25", label="unknown wall")
    for b, v in list(zip(b1, known)) + list(zip(b2, unknown)):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.12, f"{v:.1f}", ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(short_m, fontsize=8.5)
    ax.set_ylabel("localization error (cm)")
    ax.set_title("(c) Imaging: peak error vs true front surface (mean-subtracted)", fontsize=10)
    ax.legend(fontsize=8, loc="upper right")
    ax.grid(axis="y", alpha=0.3)

    # (d) imaging runtime (average known/unknown)
    ax = axes[1, 1]
    rt = []
    for m in methods:
        rr = [float(r["runtime_s"]) for r in mean_rows
              if (r["imaging_method"] == m if m == "Stolt f-k" else
                  r["imaging_method"].startswith(m.split(" ")[0]))]
        rt.append(float(np.mean(rr)))
    bars = ax.bar(range(len(methods)), rt, color=["#4c72b0", "#dd8452", "#55a868"], edgecolor="0.25")
    ax.set_yscale("log")
    for b, v in zip(bars, rt):
        ax.text(b.get_x() + b.get_width() / 2, v * 1.2, f"{v*1000:.0f} ms",
                ha="center", va="bottom", fontsize=8)
    ax.set_xticks(range(len(methods)))
    ax.set_xticklabels(short_m, fontsize=8.5)
    ax.set_ylim(min(rt) * 0.5, max(rt) * 3.5)
    ax.set_ylabel("runtime (s, log scale)")
    ax.set_title("(d) Imaging: runtime (lower is better)", fontsize=10)
    ax.grid(axis="y", alpha=0.3)

    fig.suptitle(f"{scene_id}: traditional baseline performance summary (bars)", fontsize=12)
    fig.savefig(out_path, dpi=170, bbox_inches="tight")
    plt.close(fig)
    print("saved:", out_path)


# ------------------------- main -------------------------
def main():
    parser = argparse.ArgumentParser(description="Traditional baseline comparison on one GPR scene.")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--scene", default="scene_0001")
    parser.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "results" / "baselines")
    args = parser.parse_args()

    root = scene_dir(args.scene, args.data_dir)
    meta = json.loads((root / "meta.json").read_text(encoding="utf-8"))
    scene = np.load(root / "scene.npy").astype(np.float64)
    background = np.load(root / "background.npy").astype(np.float64)
    diff = np.load(root / "diff.npy").astype(np.float64)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    tag = f"{args.data_dir.name}_{args.scene}"

    # stage 1
    methods, clutter_rt = clutter_methods(scene, background)
    clutter_rows = []
    for name, R in methods.items():
        m = clutter_metrics(R, diff, meta)
        clutter_rows.append({"scene": args.scene, "method": name, **m,
                             "runtime_s": round(clutter_rt[name], 5)})
    with (args.out_dir / "comparison_clutter.csv").open("w", newline="", encoding="utf-8-sig") as f:
        wr = csv.DictWriter(f, fieldnames=list(clutter_rows[0].keys()))
        wr.writeheader()
        wr.writerows(clutter_rows)
    print("clutter stage:")
    for r in clutter_rows:
        print(f"  {r['method']:20s} alpha={r['alpha']:6.3f} amp={r['target_amp']:7.2f} "
              f"clutter_rms={r['clutter_rms']:.4f} snr_db={r['snr_db']:.1f}")
    plot_clutter(methods, meta, {r["method"]: r for r in clutter_rows},
                 args.out_dir / f"{tag}_clutter_methods.png", args.scene)

    # stage 2: all clutter methods x both wall settings x 3 imaging methods
    tt = meta["targets"][0]
    ref_x = float(tt["x_m"])
    ref_y = float(tt["y_m"]) - float(tt["r_m"])
    imaging_rows = []
    for cname, R in methods.items():
        rows = run_imaging(R, meta)
        for wall_setting, im_name, px, py, pv, rt in rows:
            err = np.hypot(px - ref_x, py - ref_y)
            imaging_rows.append({
                "scene": args.scene, "clutter_method": cname, "wall_setting": wall_setting,
                "imaging_method": im_name, "peak_x_m": round(px, 4), "peak_y_m": round(py, 4),
                "true_front_x_m": ref_x, "true_front_y_m": ref_y,
                "err_x_m": round(px - ref_x, 4), "err_y_m": round(py - ref_y, 4),
                "err_dist_m": round(float(err), 4), "peak_val": round(pv, 5),
                "runtime_s": round(rt, 4),
            })
    with (args.out_dir / "comparison_imaging.csv").open("w", newline="", encoding="utf-8-sig") as f:
        wr = csv.DictWriter(f, fieldnames=list(imaging_rows[0].keys()))
        wr.writeheader()
        wr.writerows(imaging_rows)
    print("imaging stage (true target front: x=%.3f, y=%.3f):" % (ref_x, ref_y))
    for r in imaging_rows:
        if r["clutter_method"] in ("background (oracle)", "mean", "TSVD (k=1)", "RPCA"):
            print(f"  {r['clutter_method']:20s} {r['wall_setting']:7s} {r['imaging_method']:18s} "
                  f"peak=({r['peak_x_m']:.3f},{r['peak_y_m']:.3f}) err={r['err_dist_m']*100:5.1f}cm "
                  f"t={r['runtime_s']:.3f}s")
    plot_imaging(methods["mean"], meta, args.out_dir / f"{tag}_imaging_comparison.png", args.scene)
    plot_bars(clutter_rows, imaging_rows, args.out_dir / f"{tag}_baseline_bar_chart.png", args.scene)


if __name__ == "__main__":
    main()
