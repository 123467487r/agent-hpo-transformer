"""Validate dataset v1 and draw per-scene B-scan previews.

Checks:
  * required files exist and shapes/dtypes are consistent;
  * diff.npy equals scene.npy - background.npy;
  * background.in and scene.in differ only by #cylinder lines;
  * target-absent scenes have an all-zero diff;
  * every target apex is inside the image and has a usable peak SNR;
  * target apexes are near the true cross-range position.

Outputs:
  data/sim/v1/check_report.csv
  data/sim/v1/scene_XXXX/bscan.png
  data/sim/v1/overview_diff.png

Usage:
    python scripts/check_dataset.py
    python scripts/check_dataset.py --scenes scene_0001 scene_0002
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import (
    C0,
    DATA_DIR,
    SRC_X0,
    TRACE_STEP,
    load_scene_tables,
    scene_dir,
    write_csv,
)


def _read_in_lines(path: Path) -> list[str]:
    lines = []
    for line in path.read_text(encoding="ascii").splitlines():
        stripped = line.strip()
        if stripped.startswith("#title:"):
            continue
        lines.append(stripped)
    return lines


def _compare_inputs(bg_path: Path, sc_path: Path) -> tuple[bool, list[str]]:
    bg = _read_in_lines(bg_path)
    sc = _read_in_lines(sc_path)
    added = list((Counter(sc) - Counter(bg)).elements())
    removed = list((Counter(bg) - Counter(sc)).elements())
    notes = []
    if removed:
        notes.append(f"scene.in removed {len(removed)} line(s) relative to background.in")
    bad_added = [line for line in added if line and not line.startswith("#cylinder:")]
    if bad_added:
        notes.append(f"scene.in added non-target line(s): {bad_added[:3]}")
    return (not removed and not bad_added), notes


def _plot_scene(out_dir: Path, background: np.ndarray, scene: np.ndarray,
                diff: np.ndarray, meta: dict, path: Path) -> None:
    dt = float(meta["data"]["dt_s"])
    depth = np.arange(background.shape[1]) * dt * C0 / 2.0
    x = SRC_X0 + TRACE_STEP * np.arange(background.shape[0])

    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), dpi=130)
    panels = [
        (background, "background (wall + furniture)"),
        (scene, "scene (wall + furniture + humans)"),
        (diff, "diff (scene - background)"),
    ]
    for ax, (img, title) in zip(axes, panels):
        vmax = float(np.percentile(np.abs(img), 99.5))
        if vmax <= 0:
            vmax = 1.0
        im = ax.imshow(
            img.T, aspect="auto", cmap="seismic", vmin=-vmax, vmax=vmax,
            extent=[x[0], x[-1], depth[-1], depth[0]], interpolation="nearest",
        )
        ax.set_title(title)
        ax.set_xlabel("cross-range x (m)")
        ax.set_ylabel("apparent depth c*t/2 (m)")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    for target in meta.get("targets", []):
        axes[2].plot(target["apex_x_m"], target["apex_depth_m"], "ko",
                     markersize=8, markerfacecolor="none", markeredgewidth=1.5)
        axes[2].annotate(
            f"T{target['target_id']}", (target["apex_x_m"], target["apex_depth_m"]),
            textcoords="offset points", xytext=(6, 6), fontsize=8, color="black",
        )

    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def _check_one(out_dir: Path, config_row: dict, min_snr_db: float,
               make_plot: bool) -> dict:
    sid = out_dir.name
    notes: list[str] = []
    status = "ok"

    required = ["background.npy", "scene.npy", "diff.npy", "meta.json",
                "labels.json", "background.in", "scene.in"]
    missing = [name for name in required if not (out_dir / name).exists()]
    if missing:
        return {"scene_id": sid, "status": "fail", "wall": "",
                "n_targets": int(config_row["n_targets"]), "shape": "",
                "diff_max": "", "min_snr_db": "", "notes": f"missing: {missing}"}

    background = np.load(out_dir / "background.npy")
    scene = np.load(out_dir / "scene.npy")
    diff = np.load(out_dir / "diff.npy")
    meta = json.loads((out_dir / "meta.json").read_text(encoding="utf-8"))

    if not (background.shape == scene.shape == diff.shape):
        return {"scene_id": sid, "status": "fail", "wall": meta["wall"]["material"],
                "n_targets": meta["n_targets"], "shape": str(background.shape),
                "diff_max": "", "min_snr_db": "", "notes": "shape mismatch"}

    if not (np.isfinite(background).all() and np.isfinite(scene).all()
            and np.isfinite(diff).all()):
        notes.append("non-finite values")
        status = "fail"

    expected_diff = scene.astype(np.float64) - background.astype(np.float64)
    if not np.allclose(diff, expected_diff, atol=1e-4, rtol=1e-5):
        notes.append("diff != scene - background")
        status = "fail"

    inputs_ok, input_notes = _compare_inputs(out_dir / "background.in", out_dir / "scene.in")
    notes.extend(input_notes)
    if not inputs_ok:
        status = "fail"

    present = bool(meta["target_present"])
    diff_max = float(np.abs(diff).max())
    if not present:
        if diff_max > 1e-6:
            notes.append(f"target-absent scene has non-zero diff ({diff_max:.3g})")
            status = "fail"
        targets = []
    else:
        targets = meta.get("targets", [])
        if len(targets) != meta["n_targets"]:
            notes.append("meta target count mismatch")
            status = "fail"
        for target in targets:
            n_traces, n_samples = diff.shape
            if not (0 <= target["apex_trace"] < n_traces and
                    0 <= target["apex_sample"] < n_samples):
                notes.append(f"T{target['target_id']} apex outside image")
                status = "fail"
            snr = float(target["peak_snr_db"])
            if snr < min_snr_db:
                notes.append(f"T{target['target_id']} peak SNR {snr:.1f} dB < {min_snr_db:.1f} dB")
                if status == "ok":
                    status = "warn"
            if abs(target["apex_x_m"] - target["x_m"]) > 0.25:
                notes.append(f"T{target['target_id']} apex x off by "
                             f"{abs(target['apex_x_m'] - target['x_m']):.3f} m")
                if status == "ok":
                    status = "warn"
        if len(targets) >= 2:
            traces = sorted(t["apex_trace"] for t in targets)
            if any(b - a < 5 for a, b in zip(traces, traces[1:])):
                notes.append("two target apexes are less than 5 traces apart")
                if status == "ok":
                    status = "warn"

    if make_plot:
        _plot_scene(out_dir, background, scene, diff, meta, out_dir / "bscan.png")

    return {
        "scene_id": sid,
        "status": status,
        "wall": meta["wall"]["material"],
        "n_targets": meta["n_targets"],
        "shape": f"{diff.shape[0]}x{diff.shape[1]}",
        "diff_max": f"{diff_max:.3f}",
        "min_snr_db": (f"{min(float(t['peak_snr_db']) for t in targets):.2f}"
                       if targets else ""),
        "notes": "; ".join(notes),
    }


def _plot_overview(data_dir: Path, rows: list[dict], metas: dict, max_scenes: int) -> None:
    selected = [
        r for r in rows
        if r["scene_id"] in metas and metas[r["scene_id"]]["n_targets"] > 0
    ][:max_scenes]
    if not selected:
        return
    ncols = 3
    nrows = int(np.ceil(len(selected) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(5.0 * ncols, 3.4 * nrows), dpi=110)
    axes = np.atleast_1d(axes).ravel()
    for ax, row in zip(axes, selected):
        sid = row["scene_id"]
        meta = metas[sid]
        diff = np.load(data_dir / sid / "diff.npy")
        dt = float(meta["data"]["dt_s"])
        depth = np.arange(diff.shape[1]) * dt * C0 / 2.0
        x = SRC_X0 + TRACE_STEP * np.arange(diff.shape[0])
        vmax = float(np.percentile(np.abs(diff), 99.5)) or 1.0
        ax.imshow(diff.T, aspect="auto", cmap="seismic", vmin=-vmax, vmax=vmax,
                  extent=[x[0], x[-1], depth[-1], depth[0]], interpolation="nearest")
        ax.set_title(f"{sid}  {meta['wall']['material']} "
                     f"{meta['wall']['thickness_actual_m']*100:.1f}cm  "
                     f"{meta['n_targets']}T", fontsize=8)
        ax.set_xticks([])
        ax.set_yticks([])
    for ax in axes[len(selected):]:
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(data_dir / "overview_diff.png", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate dataset v1.")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--scenes", nargs="*", default=None)
    parser.add_argument("--min-snr-db", type=float, default=10.0)
    parser.add_argument("--no-plots", action="store_true")
    parser.add_argument("--max-overview", type=int, default=9)
    args = parser.parse_args()

    config, _, _ = load_scene_tables(args.data_dir)
    if args.scenes:
        wanted = set(args.scenes)
        config = [row for row in config if row["scene_id"] in wanted]

    rows = []
    metas = {}
    for config_row in config:
        sid = config_row["scene_id"]
        out_dir = scene_dir(sid, args.data_dir)
        if not out_dir.exists():
            rows.append({"scene_id": sid, "status": "fail", "wall": "",
                         "n_targets": int(config_row["n_targets"]), "shape": "",
                         "diff_max": "", "min_snr_db": "", "notes": "folder missing"})
            continue
        rows.append(_check_one(out_dir, config_row, args.min_snr_db, not args.no_plots))
        metas[sid] = json.loads((out_dir / "meta.json").read_text(encoding="utf-8"))

    write_csv(
        args.data_dir / "check_report.csv",
        rows,
        ["scene_id", "status", "wall", "n_targets", "shape",
         "diff_max", "min_snr_db", "notes"],
    )
    if not args.no_plots and metas:
        _plot_overview(args.data_dir, rows, metas, args.max_overview)

    counts = Counter(row["status"] for row in rows)
    print("check summary:", dict(counts))
    for row in rows:
        if row["status"] != "ok":
            print(f"  [{row['status']}] {row['scene_id']}: {row['notes']}")
    print(f"report: {args.data_dir / 'check_report.csv'}")
    if counts.get("fail", 0):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
