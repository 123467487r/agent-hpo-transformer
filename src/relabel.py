"""Recompute target apex labels from existing diff.npy files.

Why this exists:
    The first label implementation used the maximum |diff| inside a window.
    For a cylinder the specular shoulder can be 0.2-0.3 m away from the true
    hyperbola apex, so the label was biased. This script re-runs only the
    labeling step (no gprMax) using ridge-minimum-depth tracking.

Usage:
    python scripts/relabel.py
    python scripts/relabel.py --scenes scene_0003
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from common import DATA_DIR, as_bool, load_scene_tables, scene_dir
from run_sims import _build_index, _measure_apex


def _labels_payload(scene_id: str, present: bool, labels: list[dict],
                    shape: tuple[int, int]) -> dict:
    return {
        "scene_id": scene_id,
        "target_present": present,
        "n_targets": len(labels),
        "shape": [int(shape[0]), int(shape[1])],
        "targets": labels,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Recompute apex labels from diff.npy.")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--scenes", nargs="*", default=None)
    args = parser.parse_args()

    config, targets_by_scene, _ = load_scene_tables(args.data_dir)
    if args.scenes:
        wanted = set(args.scenes)
        config = [row for row in config if row["scene_id"] in wanted]

    changed = 0
    for scene in config:
        sid = scene["scene_id"]
        root = scene_dir(sid, args.data_dir)
        meta_path = root / "meta.json"
        diff_path = root / "diff.npy"
        if not meta_path.exists() or not diff_path.exists():
            print(f"skip {sid}: meta.json or diff.npy missing")
            continue

        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        diff = np.load(diff_path)
        dt = float(meta["data"]["dt_s"])
        n_traces = int(diff.shape[0])
        present = as_bool(scene["target_present"])
        targets = targets_by_scene.get(sid, []) if present else []

        old = {t["target_id"]: t for t in meta.get("targets", [])}
        labels = _measure_apex(diff, targets, dt, n_traces) if present else []

        meta["targets"] = labels
        meta["n_targets"] = len(labels)
        meta["label_method"] = "ridge_min_depth_v2"
        meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False),
                             encoding="utf-8")
        (root / "labels.json").write_text(
            json.dumps(_labels_payload(sid, present, labels, diff.shape),
                       indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

        for target in labels:
            old_t = old.get(target["target_id"])
            delta = ""
            if old_t is not None:
                dx = target["apex_x_m"] - old_t["apex_x_m"]
                delta = f"  old_apex_x={old_t['apex_x_m']:.3f}  dx={dx:+.3f}"
            print(
                f"{sid} T{target['target_id']}: "
                f"true_x={target['x_m']:.3f}  "
                f"apex_trace={target['apex_trace']}  "
                f"apex_x={target['apex_x_m']:.3f}  "
                f"apex_depth={target['apex_depth_m']:.3f}  "
                f"SNR={target['peak_snr_db']:.1f} dB{delta}"
            )
        changed += 1

    _build_index(args.data_dir, [])
    print(f"relabeled {changed} scene(s); index.csv rebuilt")


if __name__ == "__main__":
    main()
