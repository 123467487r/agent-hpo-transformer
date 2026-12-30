"""Create a perturbed copy of dataset v1 using post-processing perturbations.

The clean dataset (data/sim/v1) is never modified. For each selected scene the
script reads background.npy and scene.npy, applies the requested perturbations
independently to the two arrays, recomputes diff.npy, and writes a new folder.

Perturbations (all optional):
  --noise-snr-db      AWGN; sigma = RMS(scene before perturbation) / 10^(SNR/20)
  --time-jitter-ns    per-trace random time shift (trigger / antenna-height jitter)
  --gain-jitter       per-trace multiplicative gain, std of fractional error
  --dropout           fraction of traces set to zero (bad traces)

Order of application:
  time jitter -> gain jitter -> AWGN -> dropout

Example (noise only, 20 dB):
    python scripts/perturb_data.py \
        --out-dir data/sim/perturbations/v1_perturbed_snr20 \
        --scenes scene_0001 \
        --noise-snr-db 20
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np

from common import DATA_DIR, load_scene_tables, scene_dir


def _shift_trace(trace: np.ndarray, shift_samples: float) -> np.ndarray:
    """Delay a trace by shift_samples (positive = later) with linear interpolation."""
    idx = np.arange(trace.size, dtype=np.float64) - shift_samples
    return np.interp(idx, np.arange(trace.size, dtype=np.float64), trace,
                     left=0.0, right=0.0)


def _perturb(array: np.ndarray, rng: np.random.Generator, args,
             dt: float, noise_sigma: float) -> np.ndarray:
    """array: [n_traces, n_samples] float32. Returns float64 copy."""
    out = array.astype(np.float64, copy=True)

    # 1) per-trace time jitter
    if args.time_jitter_ns > 0:
        sigma_samples = (args.time_jitter_ns * 1e-9) / dt
        for i in range(out.shape[0]):
            shift = rng.normal(0.0, sigma_samples)
            out[i, :] = _shift_trace(out[i, :], shift)

    # 2) per-trace gain jitter
    if args.gain_jitter > 0:
        gains = 1.0 + rng.normal(0.0, args.gain_jitter, size=(out.shape[0], 1))
        gains = np.clip(gains, 0.05, None)
        out *= gains

    # 3) additive white Gaussian noise (same sigma for scene and background)
    if noise_sigma > 0:
        out += rng.normal(0.0, noise_sigma, size=out.shape)

    # 4) bad / missing traces
    if args.dropout > 0:
        mask = rng.random(out.shape[0]) < args.dropout
        out[mask, :] = 0.0

    return out.astype(np.float32)


def main() -> None:
    parser = argparse.ArgumentParser(description="Apply post-processing perturbations to dataset v1.")
    parser.add_argument("--in-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--out-dir", type=Path, default=DATA_DIR.parent / "perturbations" / "v1_perturbed")
    parser.add_argument("--scenes", nargs="*", default=None)
    parser.add_argument("--noise-snr-db", type=float, default=None,
                        help="AWGN SNR in dB relative to RMS of the unperturbed scene B-scan")
    parser.add_argument("--time-jitter-ns", type=float, default=0.0,
                        help="std of per-trace time shift in ns")
    parser.add_argument("--gain-jitter", type=float, default=0.0,
                        help="std of per-trace fractional gain error, e.g. 0.05 = 5%%")
    parser.add_argument("--dropout", type=float, default=0.0,
                        help="fraction of traces zeroed, e.g. 0.05 = 5%%")
    parser.add_argument("--seed", type=int, default=20261217)
    args = parser.parse_args()

    if args.noise_snr_db is not None and args.noise_snr_db <= 0:
        raise SystemExit("--noise-snr-db must be positive")
    if args.time_jitter_ns < 0 or args.gain_jitter < 0:
        raise SystemExit("jitter parameters must be >= 0")
    if not (0.0 <= args.dropout < 1.0):
        raise SystemExit("--dropout must be in [0, 1)")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    config, _, _ = load_scene_tables(args.in_dir)
    if args.scenes:
        wanted = set(args.scenes)
        config = [row for row in config if row["scene_id"] in wanted]
    if not config:
        raise SystemExit("no scenes selected")

    # Copy the tables so the perturbed folder is self-contained.
    for name in ["config.csv", "targets.csv", "furniture.csv", "splits.json", "config.json"]:
        src = args.in_dir / name
        if src.exists():
            shutil.copy2(src, args.out_dir / name)

    per_scene = {}
    for index, row in enumerate(config):
        sid = row["scene_id"]
        src_dir = scene_dir(sid, args.in_dir)
        dst_dir = scene_dir(sid, args.out_dir)
        dst_dir.mkdir(parents=True, exist_ok=True)

        background = np.load(src_dir / "background.npy")
        scene = np.load(src_dir / "scene.npy")
        meta = json.loads((src_dir / "meta.json").read_text(encoding="utf-8"))
        labels = (src_dir / "labels.json").read_text(encoding="utf-8")
        dt = float(meta["data"]["dt_s"])

        ref_rms = float(np.sqrt(np.mean(scene.astype(np.float64) ** 2)))
        noise_sigma = 0.0
        if args.noise_snr_db is not None:
            noise_sigma = ref_rms / (10.0 ** (args.noise_snr_db / 20.0))

        # Independent measurements: different RNG streams for scene and background.
        rng_scene = np.random.default_rng(args.seed + 2 * index)
        rng_bg = np.random.default_rng(args.seed + 2 * index + 1)

        scene_p = _perturb(scene, rng_scene, args, dt, noise_sigma)
        background_p = _perturb(background, rng_bg, args, dt, noise_sigma)
        diff_p = (scene_p - background_p).astype(np.float32)

        np.save(dst_dir / "scene.npy", scene_p)
        np.save(dst_dir / "background.npy", background_p)
        np.save(dst_dir / "diff.npy", diff_p)
        (dst_dir / "labels.json").write_text(labels, encoding="utf-8")

        meta["perturbation"] = {
            "method": "post_processing_v1",
            "seed": args.seed,
            "noise_snr_db": args.noise_snr_db,
            "noise_ref": "rms(scene before perturbation)",
            "noise_sigma": round(noise_sigma, 6),
            "time_jitter_ns": args.time_jitter_ns,
            "gain_jitter": args.gain_jitter,
            "dropout": args.dropout,
        }
        meta["flags"]["noise"] = (
            "post-processing perturbation; see meta['perturbation']"
        )
        (dst_dir / "meta.json").write_text(
            json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8"
        )
        per_scene[sid] = {"ref_rms": round(ref_rms, 4),
                          "noise_sigma": round(noise_sigma, 6)}

    summary = {
        "method": "post_processing_v1",
        "in_dir": str(args.in_dir),
        "out_dir": str(args.out_dir),
        "seed": args.seed,
        "noise_snr_db": args.noise_snr_db,
        "noise_ref": "rms(scene before perturbation)",
        "time_jitter_ns": args.time_jitter_ns,
        "gain_jitter": args.gain_jitter,
        "dropout": args.dropout,
        "scenes": per_scene,
    }
    (args.out_dir / "perturbation.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(f"wrote {len(config)} perturbed scene(s) to {args.out_dir}")
    print(f"noise_snr_db={args.noise_snr_db}  time_jitter_ns={args.time_jitter_ns}  "
          f"gain_jitter={args.gain_jitter}  dropout={args.dropout}")
    for sid, info in per_scene.items():
        print(f"  {sid}: ref_rms={info['ref_rms']:.3f}  noise_sigma={info['noise_sigma']:.3f}")


if __name__ == "__main__":
    main()
