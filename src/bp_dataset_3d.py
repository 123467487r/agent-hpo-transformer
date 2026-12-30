"""Back-projection reconstruction + 3D scene visualisation for dataset v1/v3 scenes.

What this does
--------------
1. Loads one scene (scene.npy / diff.npy + meta.json).
2. Builds a 2D reflectivity image I(x, depth) with wall-corrected back-projection:
   the travel time through air -> wall -> air is computed with Snell's law
   (vectorised Newton solve for the horizontal shift inside the wall).
3. Finds the BP peak and compares it with the true target position in meta.json.
4. Saves:
     bp_2d.png        2D BP image + true target + BP peak
     layout_3d.png    3D view of the true scene (wall, furniture, targets,
                      antenna scan line); z is only a display extrusion because
                      the dataset is 2D TM (infinite/invariant along z).
     recon_3d.png     3D view of the BP reconstruction (heat-map on z=0 plane +
                      extruded high-intensity voxels) together with true geometry.

Usage:
    python scripts/bp_dataset_3d.py --data-dir data/sim/v1 --scene scene_0001 --input diff
    python scripts/bp_dataset_3d.py --data-dir data/sim/v3/v3_combined --scene scene_0001 --input diff
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.signal import hilbert

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401
from matplotlib import cm

from common import C0, DATA_DIR, PROJECT_ROOT, scene_dir

Z_DISPLAY = 0.80  # metres, only for 3D visualisation (2D TM has no z information)


def _layered_time_half(dx: np.ndarray, depth: np.ndarray, wall_t: float,
                       epsr: float, antenna_y: float) -> np.ndarray:
    """One-way travel time from antenna (at antenna_y) to point (dx, depth).

    Media: air (antenna_y -> wall front), wall (thickness wall_t, epsr),
    air (wall back -> depth). The two air layers have the same speed, so we
    solve Snell's law for the horizontal shift h_w inside the wall:
        sin(theta_air) = sqrt(epsr) * sin(theta_wall)
    """
    h_air = depth - antenna_y - wall_t
    h_air = np.maximum(h_air, 1e-6)
    adx = np.abs(dx)
    # initial guess: straight-ray fraction
    h_w = adx * wall_t / (h_air + wall_t)
    sq = np.sqrt(epsr)
    for _ in range(8):
        h_a = adx - h_w
        ra = np.sqrt(h_a * h_a + h_air * h_air)
        rw = np.sqrt(h_w * h_w + wall_t * wall_t)
        sin_a = h_a / np.maximum(ra, 1e-12)
        sin_w = h_w / np.maximum(rw, 1e-12)
        f = sin_a - sq * sin_w
        fp = (-(h_air * h_air) / np.maximum(ra, 1e-12) ** 3
              - sq * (wall_t * wall_t) / np.maximum(rw, 1e-12) ** 3)
        h_w = np.clip(h_w - f / np.minimum(fp, -1e-12), 0.0, adx)
    h_a = adx - h_w
    t_air = np.sqrt(h_a * h_a + h_air * h_air) / C0
    t_wall = np.sqrt(h_w * h_w + wall_t * wall_t) / (C0 / sq)
    return t_air + t_wall


def _backproject(traces: np.ndarray, dt: float, meta: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (x, depth, image) with image shape (len(x), len(depth))."""
    acq = meta["acquisition"]
    wall = meta["wall"]
    src_x0 = float(acq["src_x0_m"])
    src_y = float(acq["src_y_m"])
    rx_off = float(acq["rx_offset_m"])
    step = float(acq["trace_step_m"])
    n_traces, n_samples = traces.shape
    wall_t = float(wall["thickness_actual_m"])
    epsr = float(wall["epsr"])
    wall_back = float(wall["back_y_m"])
    # gprMax Ricker peak delay: chi = sqrt(2) / f0 (not zero!)
    ricker_delay = np.sqrt(2.0) / float(acq["f0_hz"])

    env = np.abs(hilbert(traces.astype(np.float64), axis=1))
    x = np.arange(0.30, 3.101, 0.02)
    depth = np.arange(wall_back + 0.05, 2.251, 0.02)
    X, D = np.meshgrid(x, depth, indexing="ij")

    image = np.zeros_like(X, dtype=np.float64)
    sample_t = np.arange(n_samples) * dt
    for i in range(n_traces):
        tx = src_x0 + i * step
        rx = tx + rx_off
        tau = (ricker_delay
               + _layered_time_half(X - tx, D, wall_t, epsr, src_y)
               + _layered_time_half(X - rx, D, wall_t, epsr, src_y))
        valid = tau <= (n_samples - 1) * dt
        image[valid] += np.interp(tau[valid], sample_t, env[i], left=0.0, right=0.0)
    if image.max() > 0:
        image = image / image.max()
    return x, depth, image


def _draw_wall(ax, meta: dict, alpha: float = 0.18) -> None:
    wall = meta["wall"]
    y0 = float(wall["front_y_m"])
    y1 = float(wall["back_y_m"])
    realism = meta.get("realism") or {}
    segments = (realism.get("wall") or {}).get("segments")
    if segments:
        for seg in segments:
            x0, x1 = seg["x_m"]
            ax.bar3d(x0, y0, 0.0, x1 - x0, y1 - y0, Z_DISPLAY,
                     color="gray", alpha=alpha, shade=True)
    else:
        ax.bar3d(0.0, y0, 0.0, 3.6, y1 - y0, Z_DISPLAY,
                 color="gray", alpha=alpha, shade=True)
    # rebar for v3-like scenes
    rebar = realism.get("rebar")
    if rebar:
        ry = float(rebar["y_m"])
        r = float(rebar["radius_m"])
        for x in rebar.get("x_positions_m", []):
            # vertical thin marker along z
            ax.plot([x, x], [ry, ry], [0.0, Z_DISPLAY], color="black", lw=2.0, alpha=0.7)


def _draw_furniture(ax, meta: dict) -> None:
    colors = {"wood": "#8B5A2B", "pec": "#808080", "fabric": "#4682B4"}
    for item in meta.get("furniture", []):
        x = float(item["x_m"])
        y = float(item["y_m"])
        w = float(item["w_m"])
        h = float(item["h_m"])
        color = colors.get(item.get("material", ""), "#999999")
        ax.bar3d(x - w / 2, y - h / 2, 0.0, w, h, Z_DISPLAY,
                 color=color, alpha=0.30, shade=True)


def _draw_cylinder(ax, cx: float, cy: float, r: float, color: str,
                   alpha: float = 0.55, lw: float = 0.0) -> None:
    theta = np.linspace(0, 2 * np.pi, 32)
    z = np.array([0.0, Z_DISPLAY])
    Th, Z = np.meshgrid(theta, z)
    Xc = cx + r * np.cos(Th)
    Yc = cy + r * np.sin(Th)
    ax.plot_surface(Xc, Yc, Z, color=color, alpha=alpha, linewidth=lw,
                    antialiased=True, shade=True)


def _draw_targets(ax, meta: dict, color: str = "red", alpha: float = 0.5) -> None:
    for t in meta.get("targets", []):
        _draw_cylinder(ax, float(t["x_m"]), float(t["y_m"]), float(t["r_m"]),
                       color=color, alpha=alpha)
        ax.text(float(t["x_m"]), float(t["y_m"]), Z_DISPLAY + 0.04,
                f"T{t['target_id']} ({t['x_m']:.2f}, {t['y_m']:.2f})",
                color="darkred", fontsize=8)


def _draw_antenna(ax, meta: dict) -> None:
    acq = meta["acquisition"]
    src_x0 = float(acq["src_x0_m"])
    src_y = float(acq["src_y_m"])
    step = float(acq["trace_step_m"])
    n = int(acq["n_traces"])
    xs = src_x0 + step * np.arange(n)
    ax.plot(xs, np.full(n, src_y), np.full(n, 0.40), color="blue", lw=1.5,
            alpha=0.8, label="antenna scan line")


def _style_3d(ax) -> None:
    ax.set_xlim(0.0, 3.6)
    ax.set_ylim(0.4, 2.3)
    ax.set_zlim(0.0, Z_DISPLAY)
    ax.set_xlabel("x / cross-range (m)")
    ax.set_ylabel("y / depth (m)")
    ax.set_zlabel("z (display only; 2D TM)")
    ax.view_init(elev=24, azim=-62)
    ax.set_box_aspect((3.6, 1.9, 0.8))


def main() -> None:
    parser = argparse.ArgumentParser(description="BP reconstruction + 3D scene view.")
    parser.add_argument("--data-dir", type=Path, default=DATA_DIR)
    parser.add_argument("--scene", default="scene_0001")
    parser.add_argument("--input", choices=["diff", "mean", "raw"], default="diff",
                        help="diff: scene-background; mean: scene - mean over traces; raw: scene")
    parser.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "results" / "reconstruction_3d")
    args = parser.parse_args()

    root = scene_dir(args.scene, args.data_dir)
    meta = json.loads((root / "meta.json").read_text(encoding="utf-8"))
    scene = np.load(root / "scene.npy").astype(np.float64)
    diff = np.load(root / "diff.npy").astype(np.float64)
    dt = float(meta["data"]["dt_s"])

    if args.input == "diff":
        traces = diff
    elif args.input == "mean":
        traces = scene - scene.mean(axis=0, keepdims=True)
    else:
        traces = scene

    x, depth, image = _backproject(traces, dt, meta)
    j, i = np.unravel_index(np.argmax(image), image.shape)
    peak_x, peak_depth = float(x[j]), float(depth[i])

    targets = meta.get("targets", [])
    print(f"scene={args.scene}  input={args.input}  wall={meta['wall']['material']} "
          f"epsr={meta['wall']['epsr']} thickness={meta['wall']['thickness_actual_m']}")
    print(f"BP peak: x={peak_x:.3f} m, depth={peak_depth:.3f} m")
    for t in targets:
        print(f"  true T{t['target_id']}: x={float(t['x_m']):.3f} m, y={float(t['y_m']):.3f} m, "
              f"r={float(t['r_m']):.3f} m")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    tag = f"{args.data_dir.name}_{args.scene}_{args.input}"

    # 2D BP image
    fig, ax = plt.subplots(figsize=(10, 4.2), dpi=150)
    im = ax.imshow(image.T, origin="upper", aspect="auto", cmap="hot",
                   extent=[x[0], x[-1], depth[-1], depth[0]], vmin=0, vmax=1)
    for t in targets:
        ax.plot(float(t["x_m"]), float(t["y_m"]), "c+", ms=14, mew=2,
                label=f"true T{t['target_id']}")
    ax.plot(peak_x, peak_depth, "go", ms=11, mfc="none", mew=2,
            label=f"BP peak ({peak_x:.2f}, {peak_depth:.2f})")
    ax.set_xlabel("x / cross-range (m)")
    ax.set_ylabel("depth y (m)")
    ax.set_title(f"Wall-corrected back-projection ({args.input}) - {args.scene}")
    ax.legend(loc="upper right", fontsize=8)
    fig.colorbar(im, ax=ax, label="normalised intensity")
    fig.tight_layout()
    p2 = args.out_dir / f"{tag}_bp2d.png"
    fig.savefig(p2, bbox_inches="tight")
    plt.close(fig)

    # 3D true layout
    fig = plt.figure(figsize=(10, 6), dpi=150)
    ax = fig.add_subplot(111, projection="3d")
    _draw_wall(ax, meta)
    _draw_furniture(ax, meta)
    _draw_targets(ax, meta)
    _draw_antenna(ax, meta)
    _style_3d(ax)
    ax.set_title(f"True scene layout (3D display; z not measured) - {args.scene}")
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    p3 = args.out_dir / f"{tag}_layout3d.png"
    fig.savefig(p3, bbox_inches="tight")
    plt.close(fig)

    # 3D BP reconstruction
    fig = plt.figure(figsize=(10, 6), dpi=150)
    ax = fig.add_subplot(111, projection="3d")
    _draw_wall(ax, meta, alpha=0.10)
    _draw_furniture(ax, meta)
    _draw_targets(ax, meta, color="red", alpha=0.25)
    # heat-map on z=0 plane
    X, D = np.meshgrid(x, depth, indexing="ij")
    ax.contourf(X, D, image, zdir="z", offset=0.0, levels=24, cmap="hot", alpha=0.85)
    # extrude high-intensity voxels along z (display only)
    mask = image > 0.55 * image.max()
    if mask.any():
        xs, ys = X[mask], D[mask]
        vals = image[mask]
        for z in np.linspace(0.0, Z_DISPLAY, 5):
            ax.scatter(xs, ys, np.full_like(xs, z), c=vals, cmap="hot",
                       vmin=0, vmax=1, s=8, alpha=0.35, depthshade=False)
    # BP peak vertical marker
    ax.plot([peak_x, peak_x], [peak_depth, peak_depth], [0.0, Z_DISPLAY],
            color="lime", lw=2.5, label=f"BP peak ({peak_x:.2f}, {peak_depth:.2f})")
    _draw_antenna(ax, meta)
    _style_3d(ax)
    ax.set_title(f"BP reconstruction in 3D (z is display extrusion) - {args.scene}")
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    p4 = args.out_dir / f"{tag}_recon3d.png"
    fig.savefig(p4, bbox_inches="tight")
    plt.close(fig)

    # save arrays for later use
    np.save(args.out_dir / f"{tag}_bp.npy", image.astype(np.float32))
    np.savez(args.out_dir / f"{tag}_grid.npz", x=x, depth=depth)
    print("saved:")
    for p in [p2, p3, p4]:
        print(" ", p)


if __name__ == "__main__":
    main()
