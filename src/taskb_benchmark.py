"""Task B benchmark: focusing/migration imaging metrics on raw scene.npy.

Step P0+P1 minimal runnable version (scene_0001 first; batch support can reuse).

Inputs
------
Only scene.npy + acquisition metadata are used by the algorithms.  background.npy
and diff.npy are loaded ONLY for:
  - the oracle row (background subtraction + BP, clearly marked as oracle, not an
    algorithm input);
  - evaluation reference (currently metrics only use geometric target truth from
    meta.json targets: front surface (x_m, y_m - r_m)).

Methods
-------
Imaging on raw scene (and on mean / TSVD / RPCA clutter residuals):
  BP/DAS Snell (known wall) / BP/DAS homogeneous air (unknown wall)
  Stolt f-k: known no-comp, known vertical-wall-delay comp, unknown no-comp
  Kirchhoff: known no-comp, known vertical-wall-delay comp, unknown no-comp
  mean/TSVD(k=1)/RPCA + BP (Snell known / homog unknown)
  oracle: background + BP (separate CSV)
  parametric cylinder fit (known wall, from results/scene_reconstruction JSON)

Metrics (all on common grid x=0.30:0.01:3.10, y=0.85:0.01:2.25 m):
  peak (x,y) in evaluation ROI y >= wall_back_true + 0.05
  err_x, err_y, err_dist vs geometric front surface (x_m, y_min - r_m)
  FWHM_x, FWHM_y (half-maximum width of normalized image profiles)
  SLL_dB (max outside 1.5*FWHM main-lobe box / peak, dB)
  SCR_dB (peak / RMS outside main-lobe box in ROI, dB)
  t_clutter, t_imaging, t_total

Outputs (results/benchmarks/taskB/):
  taskB_scene_0001_metrics.csv
  taskB_oracle_scene_0001_metrics.csv
  taskB_scene_0001_focusing.png

Usage:
    python scripts/taskb_benchmark.py --scene scene_0001
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import time
from pathlib import Path

import numpy as np
from scipy.interpolate import RegularGridInterpolator

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import C0, DATA_DIR, PROJECT_ROOT, scene_dir
from baseline_compare import (
    clutter_methods, stolt_fk, kirchhoff, bp_snell, bp_homog,
)

X_COMMON = np.arange(0.30, 3.101, 0.01)
Y_COMMON = np.arange(0.85, 2.251, 0.01)
X_ROOT = PROJECT_ROOT


def _to_common_stolt(x_s, y_s, img_s):
    """Interpolate native Stolt (y, x) output onto the common (nx, ny) grid."""
    # native arrays: x_s length ntr (ascending), y_s length nt (ascending)
    interp = RegularGridInterpolator((y_s, x_s), img_s, bounds_error=False, fill_value=0.0)
    Y, X = np.meshgrid(Y_COMMON, X_COMMON, indexing="ij")  # (ny, nx)
    vals = interp(np.stack([Y, X], axis=-1))
    return vals.T  # (nx, ny)


def _half_width(coords, vals, idx):
    half = 0.5 * vals[idx]
    # left crossing
    left = None
    k = idx
    while k > 0:
        if vals[k - 1] < half <= vals[k]:
            v0, v1 = vals[k - 1], vals[k]
            c0, c1 = coords[k - 1], coords[k]
            left = c0 + (half - v0) / (v1 - v0 + 1e-15) * (c1 - c0)
            break
        k -= 1
    right = None
    k = idx
    while k < len(vals) - 1:
        if vals[k] >= half > vals[k + 1]:
            v0, v1 = vals[k], vals[k + 1]
            c0, c1 = coords[k], coords[k + 1]
            right = c0 + (half - v0) / (v1 - v0 - 1e-15) * (c1 - c0)
            break
        k += 1
    if left is None or right is None:
        return float("nan")
    return float(right - left)


def _metrics(img, true_x, true_top_y, wall_back):
    """Compute peak/error/FWHM/SLL/SCR on (nx, ny) image and common grid."""
    img = np.asarray(img, dtype=np.float64)
    X, Y = np.meshgrid(X_COMMON, Y_COMMON, indexing="ij")
    roi = Y >= (wall_back + 0.05)
    sub = np.where(roi, np.abs(img), -np.inf)
    j, i = np.unravel_index(np.argmax(sub), sub.shape)
    peak_val_raw = float(np.abs(img[j, i]))
    peak_x, peak_y = float(X_COMMON[j]), float(Y_COMMON[i])
    err_x = peak_x - true_x
    err_y = peak_y - true_top_y
    err_dist = math.hypot(err_x, err_y)
    I = np.abs(img) / max(peak_val_raw, 1e-12)
    # FWHM profiles through peak: image shape (nx, ny)
    # horizontal profile along x at fixed y=i -> I[:, i]; vertical profile along y at fixed x=j -> I[j, :]
    fwhm_x = _half_width(X_COMMON, I[:, i], j)
    fwhm_y = _half_width(Y_COMMON, I[j, :], i)
    bx = max(1.5 * fwhm_x, 0.05) if np.isfinite(fwhm_x) else 0.05
    by = max(1.5 * fwhm_y, 0.05) if np.isfinite(fwhm_y) else 0.05
    main_box = (np.abs(X - peak_x) <= bx) & (np.abs(Y - peak_y) <= by)
    bg = roi & ~main_box
    if np.any(bg):
        mx = float(np.max(I[bg]))
        sll_db = 20.0 * math.log10(max(mx, 1e-12))
        rms = float(np.sqrt(np.mean(I[bg] ** 2)))
        scr_db = 20.0 * math.log10(1.0 / max(rms, 1e-9))
    else:
        sll_db, scr_db = float("nan"), float("nan")
    # global peak (full common grid) for diagnosing wall artifact dominance
    gj, gi = np.unravel_index(np.argmax(np.abs(img)), img.shape)
    return {
        "peak_x_m": round(peak_x, 4), "peak_y_m": round(peak_y, 4),
        "err_x_m": round(err_x, 4), "err_y_m": round(err_y, 4),
        "err_dist_m": round(err_dist, 4),
        "FWHM_x_m": round(fwhm_x, 4) if np.isfinite(fwhm_x) else "",
        "FWHM_y_m": round(fwhm_y, 4) if np.isfinite(fwhm_y) else "",
        "SLL_dB": round(sll_db, 2) if np.isfinite(sll_db) else "",
        "SCR_dB": round(scr_db, 2) if np.isfinite(scr_db) else "",
        "peak_val_raw": round(peak_val_raw, 4),
        "global_peak_x_m": round(float(X_COMMON[gj]), 4),
        "global_peak_y_m": round(float(Y_COMMON[gi]), 4),
    }


def _bp_known(R, meta):
    wall = meta["wall"]
    wall_back = float(wall["back_y_m"])
    ys_valid = Y_COMMON[Y_COMMON >= wall_back + 0.05]
    t0 = time.perf_counter()
    img_valid = bp_snell(R, meta, X_COMMON, ys_valid)
    dt = time.perf_counter() - t0
    img = np.zeros((len(X_COMMON), len(Y_COMMON)))
    img[:, Y_COMMON >= wall_back + 0.05] = img_valid
    return img, dt


def _bp_unknown(R, meta):
    t0 = time.perf_counter()
    img = bp_homog(R, meta, X_COMMON, Y_COMMON)
    return img, time.perf_counter() - t0


def _stolt_grid(R, meta, wall_delay_s):
    t0 = time.perf_counter()
    x_s, y_s, img_s = stolt_fk(R, meta, wall_delay_s=wall_delay_s)
    img = _to_common_stolt(x_s, y_s, img_s)
    return img, time.perf_counter() - t0


def run_scene(data_dir: Path, scene: str, out_dir: Path):
    root = scene_dir(scene, data_dir)
    meta = json.loads((root / "meta.json").read_text(encoding="utf-8"))
    scene_arr = np.load(root / "scene.npy").astype(np.float64)
    background = np.load(root / "background.npy").astype(np.float64)
    diff = np.load(root / "diff.npy").astype(np.float64)
    tt = meta["targets"][0]
    true_x = float(tt["x_m"])
    true_top = float(tt["y_m"]) - float(tt["r_m"])
    w = meta["wall"]
    wall_back = float(w["back_y_m"])
    wall_t = float(w["thickness_actual_m"])
    epsr = float(w["epsr"])
    delay_known = 2.0 * (math.sqrt(epsr) - 1.0) * wall_t / C0

    out_dir.mkdir(parents=True, exist_ok=True)
    methods, clutter_rt = clutter_methods(scene_arr, background)
    # algorithms use only scene / residuals; background is oracle-only below
    raw = scene_arr

    rows = []
    oracle_rows = []

    def add_row(clutter_method, wall_setting, imaging_method, img, t_clutter, t_img, extra=None):
        m = _metrics(img, true_x, true_top, wall_back)
        m.update({
            "scene": scene, "clutter_method": clutter_method,
            "wall_setting": wall_setting, "imaging_method": imaging_method,
            "t_clutter_s": round(float(t_clutter), 4),
            "t_imaging_s": round(float(t_img), 4),
            "t_total_s": round(float(t_clutter + t_img), 4),
        })
        if extra:
            m.update(extra)
        rows.append(m)

    # --- single imaging on raw scene ---
    t_clutter = 0.0
    img, t_img = _bp_known(raw, meta)
    add_row("raw scene.npy", "known", "BP/DAS (Snell)", img, t_clutter, t_img)
    img, t_img = _bp_unknown(raw, meta)
    add_row("raw scene.npy", "unknown", "BP/DAS (homog.)", img, t_clutter, t_img)
    for name, setting, delay in [
        ("Stolt f-k (known, no comp)", "known", 0.0),
        ("Stolt f-k (known, vert-delay comp)", "known", delay_known),
        ("Stolt f-k (unknown, no comp)", "unknown", 0.0),
        ("Kirchhoff (known, no comp)", "known", 0.0),
        ("Kirchhoff (known, vert-delay comp)", "known", delay_known),
        ("Kirchhoff (unknown, no comp)", "unknown", 0.0),
    ]:
        if name.startswith("Stolt"):
            img, t_img = _stolt_grid(raw, meta, delay)
        else:
            t0 = time.perf_counter()
            img = kirchhoff(raw, meta, wall_delay_s=delay, xs=X_COMMON, ys=Y_COMMON)
            t_img = time.perf_counter() - t0
        add_row("raw scene.npy", setting, name, img, t_clutter, t_img)

    # --- clutter method + BP pipelines ---
    for cname in ["mean", "TSVD (k=1)", "RPCA"]:
        R = methods[cname]
        t_c = clutter_rt[cname]
        img, t_img = _bp_known(R, meta)
        add_row(cname, "known", "BP/DAS (Snell)", img, t_c, t_img)
        img, t_img = _bp_unknown(R, meta)
        add_row(cname, "unknown", "BP/DAS (homog.)", img, t_c, t_img)

    # --- oracle row (background subtraction + BP), separate table ---
    R_oracle = methods["background (oracle)"]
    for setting, fn in [("known", _bp_known), ("unknown", _bp_unknown)]:
        img, t_img = fn(R_oracle, meta)
        m = _metrics(img, true_x, true_top, wall_back)
        m.update({"scene": scene, "clutter_method": "background (oracle)",
                  "wall_setting": setting,
                  "imaging_method": "BP/DAS (Snell)" if setting == "known" else "BP/DAS (homog.)",
                  "t_clutter_s": round(clutter_rt["background (oracle)"], 4),
                  "t_imaging_s": round(t_img, 4),
                  "t_total_s": round(clutter_rt["background (oracle)"] + t_img, 4)})
        oracle_rows.append(m)

    # --- parametric cylinder fit (known wall) from existing reconstruct_scene JSON ---
    fit_json = X_ROOT / "results" / "scene_reconstruction" / f"reconstruction_{scene}.json"
    if fit_json.exists():
        fj = json.loads(fit_json.read_text(encoding="utf-8"))
        te = fj.get("target_est", {})
        if te:
            err_x = float(te["x_m"]) - true_x
            err_y = float(te["top_y_m"]) - true_top
            rows.append({
                "scene": scene, "clutter_method": "mean", "wall_setting": "known (epsr assumed)",
                "imaging_method": "Parametric cylinder fit (known)", "peak_x_m": round(float(te["x_m"]), 4),
                "peak_y_m": round(float(te["top_y_m"]), 4), "err_x_m": round(err_x, 4),
                "err_y_m": round(err_y, 4), "err_dist_m": round(math.hypot(err_x, err_y), 4),
                "FWHM_x_m": "", "FWHM_y_m": "", "SLL_dB": "", "SCR_dB": "",
                "peak_val_raw": "", "global_peak_x_m": "", "global_peak_y_m": "",
                "t_clutter_s": "", "t_imaging_s": "", "t_total_s": "",
                "note": f"fit_rms_ns={te.get('fit_rms_ns')}",
            })

    # --- save CSV ---
    fields = ["scene", "clutter_method", "wall_setting", "imaging_method",
              "peak_x_m", "peak_y_m", "err_x_m", "err_y_m", "err_dist_m",
              "FWHM_x_m", "FWHM_y_m", "SLL_dB", "SCR_dB", "peak_val_raw",
              "global_peak_x_m", "global_peak_y_m",
              "t_clutter_s", "t_imaging_s", "t_total_s"]
    for r in rows:
        for k in fields:
            r.setdefault(k, "")
    p1 = out_dir / f"taskB_{scene}_metrics.csv"
    with p1.open("w", newline="", encoding="utf-8-sig") as f:
        wr = csv.DictWriter(f, fieldnames=fields + ["note"], extrasaction="ignore")
        wr.writeheader(); wr.writerows(rows)
    p2 = out_dir / f"taskB_oracle_{scene}_metrics.csv"
    with p2.open("w", newline="", encoding="utf-8-sig") as f:
        wr = csv.DictWriter(f, fieldnames=fields + ["note"], extrasaction="ignore")
        wr.writeheader(); wr.writerows(oracle_rows)

    # --- figure: selected focusing images ---
    show = [
        ("raw: BP Snell (known)", rows[0], raw),
        ("raw: BP homog (unknown)", rows[1], raw),
        ("raw: Stolt known vert-delay comp", rows[3], raw),
        ("raw: Kirchhoff known vert-delay comp", rows[6], raw),
        ("mean + BP Snell (known)", next(r for r in rows if r["clutter_method"] == "mean" and r["imaging_method"] == "BP/DAS (Snell)"), methods["mean"]),
        ("TSVD + BP Snell (known)", next(r for r in rows if r["clutter_method"] == "TSVD (k=1)" and r["imaging_method"] == "BP/DAS (Snell)"), methods["TSVD (k=1)"]),
        ("RPCA + BP Snell (known)", next(r for r in rows if r["clutter_method"] == "RPCA" and r["imaging_method"] == "BP/DAS (Snell)"), methods["RPCA"]),
        ("oracle: background + BP Snell", oracle_rows[0], R_oracle),
    ]
    fig, axes = plt.subplots(2, 4, figsize=(19, 9), constrained_layout=True)
    for ax, (title, r, R_use) in zip(axes.ravel(), show):
        # recompute image for display (same code as above)
        if "BP Snell" in title:
            img, _ = _bp_known(R_use, meta)
        elif "BP homog" in title:
            img, _ = _bp_unknown(R_use, meta)
        elif "Stolt" in title:
            img, _ = _stolt_grid(R_use, meta, delay_known)
        elif "Kirchhoff" in title:
            img = kirchhoff(R_use, meta, wall_delay_s=delay_known, xs=X_COMMON, ys=Y_COMMON)
        ax.imshow(np.abs(img).T, origin="upper", aspect="auto",
                  extent=[X_COMMON[0], X_COMMON[-1], Y_COMMON[-1], Y_COMMON[0]],
                  cmap="inferno", vmin=0, vmax=np.percentile(np.abs(img), 99.5))
        ax.plot(true_x, true_top, "+", color="cyan", ms=10)
        ax.plot(float(r["peak_x_m"]), float(r["peak_y_m"]), "o", mfc="none", mec="lime", ms=9)
        ax.set_title(f"{title}\nerr={float(r['err_dist_m'])*100:.1f} cm, "
                     f"SCR={r['SCR_dB']} dB, SLL={r['SLL_dB']} dB", fontsize=8.5)
        ax.set_xlabel("x (m)"); ax.set_ylabel("y (m)")
    fig.suptitle(f"{scene}: Task B focusing baselines on raw scene.npy "
                 f"(cyan + = true front surface, green o = peak; common 1 cm grid)", fontsize=12)
    p3 = out_dir / f"taskB_{scene}_focusing.png"
    fig.savefig(p3, dpi=150, bbox_inches="tight"); plt.close(fig)

    print("saved:", p1); print("saved:", p2); print("saved:", p3)
    print("\nmetrics summary:")
    for r in rows:
        print(f"  {r['clutter_method']:16s} {r['wall_setting']:8s} {r['imaging_method']:36s} "
              f"peak=({r['peak_x_m']},{r['peak_y_m']}) err={float(r['err_dist_m'])*100:5.1f}cm "
              f"FWHM=({r.get('FWHM_x_m')},{r.get('FWHM_y_m')}) SLL={r.get('SLL_dB')} SCR={r.get('SCR_dB')} "
              f"t={r.get('t_total_s')}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", type=Path, default=DATA_DIR)
    ap.add_argument("--scene", default="scene_0001")
    ap.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "results" / "benchmarks" / "taskB")
    args = ap.parse_args()
    run_scene(args.data_dir, args.scene, args.out_dir)


if __name__ == "__main__":
    main()
