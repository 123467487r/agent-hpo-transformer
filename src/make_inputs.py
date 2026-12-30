"""Generate gprMax .in files for each scene in dataset v1.

For every scene two files are written:
    background.in  wall + furniture, no humans
    scene.in       wall + furniture + humans

The two files are identical except for the #title line and the #cylinder
lines that describe the targets. This is checked later by check_dataset.py.

Usage:
    python scripts/make_inputs.py
    python scripts/make_inputs.py --scenes scene_0001 scene_0002
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from common import (
    DATA_DIR,
    DOMAIN_X,
    DOMAIN_Y,
    F0_HZ,
    HUMAN,
    MATERIALS,
    N_TRACES,
    RX_OFFSET,
    SRC_X0,
    SRC_Y,
    TIME_WINDOW_S,
    TRACE_STEP,
    as_bool,
    fmt,
    load_scene_tables,
    scene_dir,
    write_csv,  # re-exported for convenience in downstream scripts
)

DIELECTRIC_MATERIALS = {
    **MATERIALS,
    "human": HUMAN,
    "wood": {"epsr": 3.0, "sigma": 0.01},
    "fabric": {"epsr": 2.5, "sigma": 0.005},
}


def _material_lines() -> list[str]:
    lines = []
    for name, props in DIELECTRIC_MATERIALS.items():
        lines.append(f"#material: {props['epsr']:.3f} {props['sigma']:.4f} 1 0 {name}")
    return lines


def _header(title: str, time_window_s: float = TIME_WINDOW_S) -> list[str]:
    return [
        f"#title: {title}",
        "#domain_mode: TM",
        f"#domain: {DOMAIN_X:.3f} {DOMAIN_Y:.3f} inf",
        "#dx_dy_dz: 0.008 0.008 0.008",
        f"#time_window: {time_window_s:.1e}",
        "",
        *_material_lines(),
        "",
        f"#waveform: ricker 1 {F0_HZ:.1e} my_ricker",
        f"#hertzian_dipole: z {SRC_X0:.3f} {SRC_Y:.3f} inf my_ricker",
        f"#rx: {SRC_X0 + RX_OFFSET:.3f} {SRC_Y:.3f} inf",
        f"#src_steps: {TRACE_STEP:.3f} 0 0",
        f"#rx_steps: {TRACE_STEP:.3f} 0 0",
        "",
    ]


def _wall_line(scene: dict) -> str:
    material = scene["wall_material"]
    back = float(scene["wall_back_y_m"])
    return f"#box: 0.000 1.000 0 {DOMAIN_X:.3f} {back:.3f} inf {material}"


def _furniture_lines(furniture: list[dict]) -> list[str]:
    lines = []
    for item in furniture:
        x = float(item["x_m"])
        y = float(item["y_m"])
        w = float(item["w_m"])
        h = float(item["h_m"])
        material = item["material"]
        lines.append(
            f"#box: {x - w / 2:.3f} {y - h / 2:.3f} 0 "
            f"{x + w / 2:.3f} {y + h / 2:.3f} inf {material}"
        )
    return lines


def _target_lines(targets: list[dict]) -> list[str]:
    lines = []
    for target in targets:
        x = float(target["x_m"])
        y = float(target["y_m"])
        r = float(target["r_m"])
        material = target.get("material", "human")
        lines.append(f"#cylinder: {x:.3f} {y:.3f} 0 {x:.3f} {y:.3f} inf {r:.3f} {material}")
    return lines


def write_scene_inputs(scene: dict, targets: list[dict], furniture: list[dict],
                       data_dir: Path = DATA_DIR,
                       time_window_s: float = TIME_WINDOW_S) -> Path:
    """Write background.in, scene.in and spec.json for one scene."""
    out = scene_dir(scene["scene_id"], data_dir)
    out.mkdir(parents=True, exist_ok=True)

    background = _header(f"TWRadar v1 {scene['scene_id']} background", time_window_s) + [
        _wall_line(scene),
        *_furniture_lines(furniture),
        "",
    ]
    with (out / "background.in").open("w", encoding="ascii", newline="\n") as f:
        f.write("\n".join(background))

    scene_lines = _header(f"TWRadar v1 {scene['scene_id']} scene", time_window_s) + [
        _wall_line(scene),
        *_furniture_lines(furniture),
        "",
        *_target_lines(targets),
        "",
    ]
    with (out / "scene.in").open("w", encoding="ascii", newline="\n") as f:
        f.write("\n".join(scene_lines))

    spec = {
        "scene_id": scene["scene_id"],
        "split": scene["split"],
        "seed": scene["seed"],
        "wall_material": scene["wall_material"],
        "wall_epsr": float(scene["wall_epsr"]),
        "wall_sigma": float(scene["wall_sigma"]),
        "wall_thickness_nominal_m": float(scene["wall_thickness_nominal_m"]),
        "wall_thickness_m": float(scene["wall_thickness_m"]),
        "wall_front_y_m": float(scene["wall_front_y_m"]),
        "wall_back_y_m": float(scene["wall_back_y_m"]),
        "n_targets": int(scene["n_targets"]),
        "target_present": as_bool(scene["target_present"]),
        "targets": [
            {
                "target_id": int(t["target_id"]),
                "x_m": float(t["x_m"]),
                "y_m": float(t["y_m"]),
                "r_m": float(t["r_m"]),
                "material": t.get("material", "human"),
            }
            for t in targets
        ],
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
        "acquisition": {
            "src_x0_m": SRC_X0,
            "src_y_m": SRC_Y,
            "rx_offset_m": RX_OFFSET,
            "trace_step_m": TRACE_STEP,
            "n_traces": N_TRACES,
            "f0_hz": F0_HZ,
            "time_window_s": time_window_s,
            "dx_m": 0.008,
        },
    }
    with (out / "spec.json").open("w", encoding="utf-8") as f:
        json.dump(spec, f, indent=2, ensure_ascii=False)

    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Write gprMax .in files for dataset v1.")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--scenes", nargs="*", default=None,
                        help="optional scene ids; default: all scenes")
    parser.add_argument("--time-window-ns", type=float, default=None,
                        help="optional override; default: config.json time_window_s, else 35 ns")
    args = parser.parse_args()

    time_window_s = TIME_WINDOW_S
    cfg_json = args.data_dir / "config.json"
    if cfg_json.exists():
        try:
            tw = json.loads(cfg_json.read_text(encoding="utf-8")).get("time_window_s")
            if tw:
                time_window_s = float(tw)
        except Exception:
            pass
    if args.time_window_ns is not None:
        time_window_s = float(args.time_window_ns) * 1e-9

    config, targets_by_scene, furniture_by_scene = load_scene_tables(args.data_dir)
    if args.scenes:
        wanted = set(args.scenes)
        config = [row for row in config if row["scene_id"] in wanted]

    for scene in config:
        sid = scene["scene_id"]
        write_scene_inputs(
            scene,
            targets_by_scene.get(sid, []),
            furniture_by_scene.get(sid, []),
            args.data_dir,
            time_window_s=time_window_s,
        )

    print(f"wrote inputs for {len(config)} scenes under {args.data_dir}  (time_window={time_window_s*1e9:g} ns)")


if __name__ == "__main__":
    main()
