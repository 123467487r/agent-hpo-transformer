"""Run the gprMax simulations for dataset v1 and convert them to .npy files.

For every scene the script:
  1. runs background.in (wall + furniture) for n traces;
  2. runs scene.in (wall + furniture + humans) if the scene has targets;
  3. merges the per-trace HDF5 files;
  4. saves background.npy, scene.npy, diff.npy as float32 [n_traces, n_samples];
  5. measures the apparent hyperbola apex of every target;
  6. writes meta.json and labels.json.

Example:
    python scripts/run_sims.py --scenes scene_0001 --traces 5 --workers 1
    python scripts/run_sims.py --workers 3
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

import gprMax
from gprMax.toolboxes.Utilities.outputfiles_merge import get_output_data

from common import (
    C0,
    DATA_DIR,
    DATASET_VERSION,
    F0_HZ,
    GENERATOR_VERSION,
    N_TRACES,
    RX_OFFSET,
    SRC_X0,
    SRC_Y,
    TIME_WINDOW_S,
    TRACE_STEP,
    as_bool,
    load_scene_tables,
    scene_dir,
    write_csv,
)
from make_inputs import write_scene_inputs


def _env(omp_threads: int) -> dict:
    env = os.environ.copy()
    env["OMP_NUM_THREADS"] = str(omp_threads)
    env["PYTHONUNBUFFERED"] = "1"
    return env


def _run(cmd: list, cwd: Path, log_path: Path, omp_threads: int) -> None:
    with log_path.open("a", encoding="utf-8") as log:
        log.write(f"\n$ {' '.join(str(c) for c in cmd)}\n")
        log.flush()
        proc = subprocess.run(
            [str(c) for c in cmd],
            cwd=str(cwd),
            env=_env(omp_threads),
            stdout=log,
            stderr=subprocess.STDOUT,
        )
    if proc.returncode != 0:
        raise RuntimeError(
            f"command failed with exit code {proc.returncode}: "
            f"{' '.join(str(c) for c in cmd)} (see {log_path})"
        )


def _simulate(out_dir: Path, stem: str, n_traces: int, log_path: Path,
              omp_threads: int) -> Path:
    # Remove stale outputs from an earlier run so merge cannot pick them up.
    for path in out_dir.glob(f"{stem}*.h5"):
        path.unlink()
    _run(
        [sys.executable, "-m", "gprMax", f"{stem}.in",
         "-n", str(n_traces), "--hide-progress-bars"],
        out_dir, log_path, omp_threads,
    )
    _run(
        [sys.executable, "-m", "gprMax.toolboxes.Utilities.outputfiles_merge",
         stem, "--remove-files"],
        out_dir, log_path, omp_threads,
    )
    merged = out_dir / f"{stem}_merged.h5"
    if not merged.exists():
        raise RuntimeError(f"merged output not found: {merged}")
    return merged


def _load_merged(merged: Path, n_traces: int) -> tuple[np.ndarray, float]:
    data, dt = get_output_data(str(merged), 1, "Ez")
    arr = np.asarray(data)
    if arr.ndim != 2:
        raise RuntimeError(f"unexpected data shape {arr.shape} in {merged}")
    if arr.shape[0] == n_traces:
        pass
    elif arr.shape[1] == n_traces:
        arr = arr.T
    else:
        raise RuntimeError(
            f"cannot interpret shape {arr.shape}: expected one axis to equal "
            f"n_traces={n_traces} ({merged})"
        )
    return arr.astype(np.float32), float(dt)


def _measure_apex(diff: np.ndarray, targets: list[dict], dt: float,
                  n_traces: int) -> list[dict]:
    """Measure the apparent hyperbola apex of every target from the diff image."""
    depth_per_sample = dt * C0 / 2.0
    n_samples = diff.shape[1]
    diff_rms = float(np.sqrt(np.mean(diff.astype(np.float64) ** 2))) + 1e-12
    labels: list[dict] = []

    for target in targets:
        x = float(target["x_m"])
        y = float(target["y_m"])
        r = float(target["r_m"])

        # For a co-located tx/rx pair the apex is at x_target. With a 4.8 cm
        # offset the minimum two-way path is when the target sits between tx
        # and rx, i.e. tx ~= x_target - offset / 2.
        predicted_trace = (x - SRC_X0 - RX_OFFSET / 2.0) / TRACE_STEP
        center = int(round(predicted_trace))
        trace_lo = max(0, center - 4)
        trace_hi = min(n_traces - 1, center + 4)

        depth_lo = max(0.0, y - 0.60)
        depth_hi = y + 0.60
        sample_lo = max(0, int(depth_lo / depth_per_sample))
        sample_hi = min(n_samples - 1, int(depth_hi / depth_per_sample))
        if trace_lo > trace_hi or sample_lo > sample_hi:
            raise RuntimeError(f"empty search window for target {target['target_id']}")

        window = np.abs(diff[trace_lo:trace_hi + 1, sample_lo:sample_hi + 1])

        # Track the hyperbola ridge trace-by-trace, then pick the trace where
        # the apparent depth is smallest. Taking the global amplitude maximum
        # would mark the specular shoulder of a cylinder, which can be 0.2-0.3 m
        # away from the true apex.
        ridge_local = np.argmax(window, axis=1)
        ridge_samples = sample_lo + ridge_local
        ridge_depths = ridge_samples * depth_per_sample
        d_min = float(ridge_depths.min())
        candidates = [
            trace_lo + k for k, d in enumerate(ridge_depths)
            if d <= d_min + depth_per_sample
        ]
        apex_trace = min(candidates, key=lambda tr: abs(tr - predicted_trace))
        apex_sample = int(ridge_samples[apex_trace - trace_lo])
        peak = float(abs(diff[apex_trace, apex_sample]))
        peak_snr_db = 20.0 * math.log10(max(peak, 1e-12) / diff_rms)

        labels.append({
            "target_id": int(target["target_id"]),
            "x_m": x,
            "y_m": y,
            "r_m": r,
            "material": target.get("material", "human"),
            "apex_trace": apex_trace,
            "apex_sample": apex_sample,
            "apex_x_m": round(float(SRC_X0 + apex_trace * TRACE_STEP), 6),
            "apex_depth_m": round(float(apex_sample * depth_per_sample), 6),
            "peak_abs": round(peak, 6),
            "window_max_abs": round(float(window.max()), 6),
            "ridge_min_depth_m": round(d_min, 6),
            "peak_snr_db": round(float(peak_snr_db), 3),
            "search_window": {
                "trace_lo": trace_lo, "trace_hi": trace_hi,
                "sample_lo": sample_lo, "sample_hi": sample_hi,
            },
        })
    return labels


def _write_meta(out_dir: Path, scene: dict, targets: list[dict],
                furniture: list[dict], labels: list[dict],
                dt: float, shape: tuple[int, int], elapsed_s: float,
                time_window_s: float = TIME_WINDOW_S) -> None:
    n_traces, n_samples = shape
    spec_realism = None
    spec_path = out_dir / "spec.json"
    if spec_path.exists():
        try:
            spec = json.loads(spec_path.read_text(encoding="utf-8"))
            spec_realism = spec.get("realism")
        except Exception:
            spec_realism = None

    meta = {
        "scene_id": scene["scene_id"],
        "split": scene["split"],
        "seed": int(scene["seed"]),
        "dataset_version": DATASET_VERSION,
        "generator_version": GENERATOR_VERSION,
        "gprmax_version": getattr(gprMax, "__version__", "unknown"),
        "wall": {
            "material": scene["wall_material"],
            "epsr": float(scene["wall_epsr"]),
            "sigma": float(scene["wall_sigma"]),
            "thickness_nominal_m": float(scene["wall_thickness_nominal_m"]),
            "thickness_actual_m": float(scene["wall_thickness_m"]),
            "front_y_m": float(scene["wall_front_y_m"]),
            "back_y_m": float(scene["wall_back_y_m"]),
        },
        "furniture": [
            {
                "item_id": int(item["item_id"]),
                "type": item["type"],
                "x_m": float(item["x_m"]),
                "y_m": float(item["y_m"]),
                "w_m": float(item["w_m"]),
                "h_m": float(item["h_m"]),
                "material": item["material"],
            }
            for item in furniture
        ],
        "targets": labels,
        "n_targets": len(labels),
        "target_present": as_bool(scene["target_present"]),
        "label_method": "ridge_min_depth_v2",
        "acquisition": {
            "src_x0_m": SRC_X0,
            "src_y_m": SRC_Y,
            "rx_offset_m": RX_OFFSET,
            "trace_step_m": TRACE_STEP,
            "n_traces": n_traces,
            "f0_hz": F0_HZ,
            "time_window_s": float(time_window_s),
            "dx_m": 0.008,
        },
        "data": {
            "background": "background.npy",
            "scene": "scene.npy",
            "diff": "diff.npy",
            "shape": [n_traces, n_samples],
            "dtype": "float32",
            "dt_s": dt,
            "apparent_depth_per_sample_m": dt * C0 / 2.0,
        },
        "flags": {
            "synthetic": True,
            "static_targets": True,
            "noise": "none; add AWGN at training time",
            "note": "diff = scene - background; do not use diff as a training input.",
        },
        "elapsed_s": round(elapsed_s, 2),
    }
    if spec_realism:
        meta["realism"] = spec_realism
    with (out_dir / "meta.json").open("w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)

    labels_payload = {
        "scene_id": scene["scene_id"],
        "target_present": as_bool(scene["target_present"]),
        "n_targets": len(labels),
        "shape": [n_traces, n_samples],
        "targets": labels,
    }
    with (out_dir / "labels.json").open("w", encoding="utf-8") as f:
        json.dump(labels_payload, f, indent=2, ensure_ascii=False)


def _process_scene(scene: dict, targets: list[dict], furniture: list[dict],
                   args, run_id: str) -> dict:
    started = time.time()
    sid = scene["scene_id"]
    out_dir = scene_dir(sid, args.data_dir)
    try:
        if args.skip_existing:
            needed = ["background.npy", "scene.npy", "diff.npy", "meta.json"]
            if all((out_dir / name).exists() for name in needed):
                return {"scene_id": sid, "status": "skipped", "elapsed_s": 0.0,
                        "n_targets": int(scene["n_targets"]), "error": ""}

        out_dir.mkdir(parents=True, exist_ok=True)
        if not (out_dir / "background.in").exists() or not (out_dir / "scene.in").exists():
            write_scene_inputs(scene, targets, furniture, args.data_dir, time_window_s=args.time_window_s)

        log_path = out_dir / "gprmax.log"
        log_path.write_text(f"run_id={run_id}\nscene={sid}\n", encoding="utf-8")

        bg_merged = _simulate(out_dir, "background", args.traces, log_path,
                              args.omp_threads)
        background, dt = _load_merged(bg_merged, args.traces)

        present = as_bool(scene["target_present"])
        if present:
            sc_merged = _simulate(out_dir, "scene", args.traces, log_path,
                                  args.omp_threads)
            scene_data, dt_scene = _load_merged(sc_merged, args.traces)
            if scene_data.shape != background.shape:
                raise RuntimeError(
                    f"shape mismatch: background {background.shape}, scene {scene_data.shape}"
                )
            if abs(dt_scene - dt) > 1e-18:
                raise RuntimeError(f"time-step mismatch: {dt} vs {dt_scene}")
            diff = scene_data - background
        else:
            scene_data = background.copy()
            diff = np.zeros_like(background)

        np.save(out_dir / "background.npy", background)
        np.save(out_dir / "scene.npy", scene_data)
        np.save(out_dir / "diff.npy", diff)

        labels = _measure_apex(diff, targets, dt, args.traces) if present else []
        _write_meta(out_dir, scene, targets, furniture, labels, dt,
                    background.shape, time.time() - started, time_window_s=args.time_window_s)

        # Remove gprMax geometry files; merged HDF5 files are kept for auditing.
        for path in out_dir.glob("*.vtkhdf"):
            path.unlink()
        if args.no_keep_h5:
            for path in out_dir.glob("*_merged.h5"):
                path.unlink()

        return {
            "scene_id": sid,
            "status": "ok",
            "elapsed_s": round(time.time() - started, 1),
            "n_targets": len(labels),
            "error": "",
        }
    except Exception as exc:  # noqa: BLE001 - we want to continue other scenes
        err = f"{type(exc).__name__}: {exc}"
        (out_dir / "error.txt").write_text(
            f"{err}\n\n{traceback.format_exc()}", encoding="utf-8"
        )
        return {
            "scene_id": sid,
            "status": "failed",
            "elapsed_s": round(time.time() - started, 1),
            "n_targets": int(scene["n_targets"]),
            "error": err,
        }


def _build_index(data_dir: Path, results: list[dict]) -> None:
    rows = []
    for meta_path in sorted(data_dir.glob("scene_*/meta.json")):
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        targets = meta.get("targets", [])
        rows.append({
            "scene_id": meta["scene_id"],
            "split": meta["split"],
            "wall_material": meta["wall"]["material"],
            "wall_thickness_m": meta["wall"]["thickness_actual_m"],
            "n_targets": meta["n_targets"],
            "target_present": "true" if meta["target_present"] else "false",
            "furniture_count": len(meta.get("furniture", [])),
            "apex_traces": ";".join(str(t["apex_trace"]) for t in targets),
            "apex_samples": ";".join(str(t["apex_sample"]) for t in targets),
            "peak_snr_db": ";".join(f"{t['peak_snr_db']:.2f}" for t in targets),
        })
    if rows:
        write_csv(data_dir / "index.csv", rows, list(rows[0].keys()))

    if results:
        write_csv(
            data_dir / "run_report.csv",
            [
                {
                    "scene_id": r["scene_id"],
                    "status": r["status"],
                    "elapsed_s": r["elapsed_s"],
                    "n_targets": r["n_targets"],
                    "error": r["error"],
                }
                for r in results
            ],
            ["scene_id", "status", "elapsed_s", "n_targets", "error"],
        )


def main() -> None:
    parser = argparse.ArgumentParser(description="Run gprMax simulations for dataset v1.")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--workers", type=int, default=3,
                        help="number of scenes simulated concurrently (default: 3)")
    parser.add_argument("--omp-threads", type=int, default=2,
                        help="OpenMP threads per gprMax process (default: 2; "
                             "workers x omp_threads should stay <= 8 on this laptop)")
    parser.add_argument("--traces", type=int, default=N_TRACES,
                        help="number of traces per B-scan (default: 60)")
    parser.add_argument("--scenes", nargs="*", default=None,
                        help="optional scene ids; default: all scenes")
    parser.add_argument("--skip-existing", action="store_true",
                        help="skip scenes that already have npy + meta files")
    parser.add_argument("--no-keep-h5", action="store_true",
                        help="delete merged HDF5 files after conversion")
    args = parser.parse_args()

    # time window: prefer config.json in the dataset dir (v1_full uses 25 ns)
    args.time_window_s = TIME_WINDOW_S
    cfg_json = args.data_dir / "config.json"
    if cfg_json.exists():
        try:
            tw = json.loads(cfg_json.read_text(encoding="utf-8")).get("time_window_s")
            if tw:
                args.time_window_s = float(tw)
        except Exception:
            pass
    print(f"time_window={args.time_window_s*1e9:g} ns (from {'config.json' if cfg_json.exists() else 'default'})")

    config, targets_by_scene, furniture_by_scene = load_scene_tables(args.data_dir)
    if args.scenes:
        wanted = set(args.scenes)
        config = [row for row in config if row["scene_id"] in wanted]
    if not config:
        raise SystemExit("no scenes selected")

    run_id = time.strftime("%Y%m%d_%H%M%S")
    print(f"run_id={run_id}  scenes={len(config)}  workers={args.workers}  "
          f"omp_threads={args.omp_threads}  traces={args.traces}")

    results: list[dict] = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {
            pool.submit(
                _process_scene,
                scene,
                targets_by_scene.get(scene["scene_id"], []),
                furniture_by_scene.get(scene["scene_id"], []),
                args,
                run_id,
            ): scene["scene_id"]
            for scene in config
        }
        for future in as_completed(futures):
            result = future.result()
            results.append(result)
            print(
                f"[{result['status']:7s}] {result['scene_id']}  "
                f"targets={result['n_targets']}  {result['elapsed_s']}s"
                + (f"  ERROR: {result['error']}" if result["error"] else ""),
                flush=True,
            )

    _build_index(args.data_dir, results)
    ok = sum(1 for r in results if r["status"] in ("ok", "skipped"))
    failed = [r for r in results if r["status"] == "failed"]
    print(f"\nfinished: {ok}/{len(results)} ok, {len(failed)} failed")
    if failed:
        for r in failed:
            print(f"  FAILED {r['scene_id']}: {r['error']}")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
