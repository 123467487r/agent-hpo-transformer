"""Task B B1 smoke: differentiable BP (known-wall Snell) + lightweight MLP per-trace weights.

Expanded smoke closed loop (12-scene v1_full smoke subset):
  Train scenes : v1 0001/0005/0009/0013/0015 + v1_full non-OOD smoke
                 0001/0005/0061/0065/0121/0125/0181/0185
                 (single-target and double-target scenes; 13 scenes total)
  Val scenes   : v1 0003/0011
  Test v1      : v1 0007/0017
  Test v3      : v3_combined 0001/0005/0007/0009/0013 (complex wall reference)
  Test OOD     : v1_full wet_concrete scene_0193 (single) + scene_0209 (double)
  Test OOD empty: v1_full wet_concrete scene_0223 + scene_0236 (no target)

Input to the learned head: raw perturbed scene.npy ONLY (+ acquisition geometry);
known-wall BP Snell travel times use meta wall (known-wall setting).  Fixed
preprocessing for B1: multi-trace mean subtraction (from scene itself).
Learned weights are per-trace bounded scalars w = 1 + 0.5*tanh(logits).
Training samples: clean + mild + severe perturbations (perturbation-dominated).
Double-target scenes use the union of per-target local windows and a
multi-target soft label; double-target evaluation matches the top-k NMS peaks
to true front-surface targets (single-target evaluation is unchanged).
The MLP is trained on 2 cm grid J_i maps (fast), evaluated on the same 1 cm grid
and metrics as taskB_benchmark.py (_metrics).

Outputs (results/benchmarks/taskB/b1_smoke/):
  b1_eval_metrics.csv     per scene x perturbation mode x method
  b1_summary.csv          per test-set x mode x method mean error/SCR...
  b1_weight_stats.csv     weight mean/std/min/max per eval sample
  b1_training_log.csv     epoch train/val loss
  b1_mlp.pt               trained MLP state dict

Usage:
    python scripts/taskb_b1_weights.py --epochs 120
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import time
from itertools import permutations
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from scipy.signal import hilbert

import torch
import torch.nn as nn
import torch.nn.functional as F

from common import C0, DATA_DIR, PROJECT_ROOT, scene_dir
from bp_dataset_3d import _layered_time_half
from perturb_data import _perturb
from taskb_benchmark import _metrics, X_COMMON, Y_COMMON

OUT_DIR = PROJECT_ROOT / "results" / "benchmarks" / "taskB" / "b1_smoke"
V1 = DATA_DIR
V3 = DATA_DIR.parent / "v3" / "v3_combined"
VF = DATA_DIR.parent / "v1_full"

VF_TRAIN = ["scene_0001", "scene_0005", "scene_0061", "scene_0065",
            "scene_0121", "scene_0125", "scene_0181", "scene_0185"]
TRAIN = [("v1", V1, s) for s in ["scene_0001", "scene_0005", "scene_0009", "scene_0013", "scene_0015"]] + \
        [("v1_full", VF, s) for s in VF_TRAIN]
VAL = [("v1", V1, "scene_0003"), ("v1", V1, "scene_0011")]
TEST_V1 = [("v1", V1, "scene_0007"), ("v1", V1, "scene_0017")]
TEST_V3 = [("v3", V3, s) for s in ["scene_0001", "scene_0005", "scene_0007", "scene_0009", "scene_0013"]]
TEST_OOD = [("v1_full", VF, s) for s in ["scene_0193", "scene_0209"]]
TEST_OOD_EMPTY = [("v1_full", VF, s) for s in ["scene_0223", "scene_0236"]]

PERT = {
    "clean": None,
    "mild": {"noise_snr_db": 30.0, "time_jitter_ns": 0.02, "gain_jitter": 0.05, "dropout": 0.05},
    "severe": {"noise_snr_db": 20.0, "time_jitter_ns": 0.05, "gain_jitter": 0.10, "dropout": 0.10},
}
# training sample counts per train scene (perturbation-dominated: 3 clean, 6 mild, 7 severe)
TRAIN_SAMPLES = [("clean", 3), ("mild", 6), ("severe", 7)]
TEST_MODES = ["clean", "mild", "severe"]

X2 = np.arange(0.30, 3.101, 0.02)
Y2 = np.arange(0.85, 2.251, 0.02)


def _apply_perturb(scene: np.ndarray, meta: dict, mode: str, seed: int) -> np.ndarray:
    if mode == "clean":
        return scene.astype(np.float32).copy()
    p = PERT[mode]
    dt = float(meta["data"]["dt_s"])
    ref_rms = float(np.sqrt(np.mean(scene.astype(np.float64) ** 2)))
    sigma = ref_rms / (10.0 ** (p["noise_snr_db"] / 20.0))
    args = SimpleNamespace(time_jitter_ns=p["time_jitter_ns"], gain_jitter=p["gain_jitter"],
                           dropout=p["dropout"], noise_snr_db=p["noise_snr_db"])
    return _perturb(scene, np.random.default_rng(seed), args, dt, sigma)


def _trace_features(scene_p: np.ndarray, resid: np.ndarray) -> np.ndarray:
    """Per-trace features (60 x F) from perturbed scene and mean-subtracted residual."""
    n_tr, n_s = scene_p.shape
    eps = 1e-9
    raw_rms = np.sqrt(np.mean(scene_p ** 2, axis=1))
    raw_max = np.max(np.abs(scene_p), axis=1)
    res_rms = np.sqrt(np.mean(resid ** 2, axis=1))
    env = np.abs(hilbert(resid, axis=1))
    res_peak = np.max(env, axis=1)
    res_mean = np.mean(env, axis=1) + eps
    res_peak_time = np.argmax(env, axis=1) / float(max(n_s - 1, 1))
    # neighbor correlation on residual
    corr = np.zeros(n_tr)
    for i in range(n_tr):
        a = resid[i]
        b = resid[min(i + 1, n_tr - 1)] if i == 0 else resid[i - 1]
        denom = np.linalg.norm(a) * np.linalg.norm(b) + eps
        corr[i] = float(np.dot(a, b) / denom) if denom > 1e-8 else 0.0
    zero_raw = (raw_rms < 1e-8).astype(float)
    zero_res = (res_rms < 1e-8).astype(float)

    def rel_log(x):
        med = max(float(np.median(x)), 1e-6)
        return np.clip(np.log((x + eps) / med), -8.0, 8.0)
    # robust z-score for several features across traces
    def znorm(x):
        med = float(np.median(x))
        iqr = float(np.percentile(x, 75) - np.percentile(x, 25))
        return np.clip((x - med) / (iqr + 0.05 * (np.std(x) + eps)), -8.0, 8.0)

    feats = np.stack([
        rel_log(raw_rms), rel_log(raw_max), zero_raw,
        rel_log(res_rms), rel_log(res_peak),
        np.clip(np.log((res_peak / res_mean) + eps), -8.0, 8.0),
        znorm(corr), (res_peak_time - 0.5) * 2.0, zero_res,
        np.linspace(-1.0, 1.0, n_tr),
        znorm(res_rms), znorm(res_peak),
    ], axis=1).astype(np.float32)
    return feats


def _compute_J(R: np.ndarray, meta: dict, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    """Per-trace BP contribution maps J[i,x,y] for known-wall Snell (mean removed residual R)."""
    acq = meta["acquisition"]
    w = meta["wall"]
    dt = float(meta["data"]["dt_s"])
    y_a = float(acq["src_y_m"])
    x0 = float(acq["src_x0_m"])
    step = float(acq["trace_step_m"])
    off = float(acq["rx_offset_m"])
    n_tr, n_s = R.shape
    tx = x0 + step * np.arange(n_tr)
    rx = tx + off
    wall_t = float(w["thickness_actual_m"])
    epsr = float(w["epsr"])
    wall_back = float(w["back_y_m"])
    t0 = math.sqrt(2.0) / float(acq["f0_hz"])
    t = np.arange(n_s) * dt
    env = np.abs(hilbert(R, axis=1)).astype(np.float64)
    X, Y = np.meshgrid(xs, ys, indexing="ij")
    valid = Y >= (wall_back + 0.05)
    J = np.zeros((n_tr, len(xs), len(ys)), dtype=np.float32)
    for i in range(n_tr):
        tau = (t0 + _layered_time_half(X - tx[i], Y, wall_t, epsr, y_a)
               + _layered_time_half(X - rx[i], Y, wall_t, epsr, y_a))
        v = np.interp(tau, t, env[i], left=0.0, right=0.0)
        v[~valid] = 0.0
        J[i] = v.astype(np.float32)
    return J


def _residual(scene_p):
    return scene_p.astype(np.float64) - scene_p.astype(np.float64).mean(axis=0, keepdims=True)


class WeightMLP(nn.Module):
    def __init__(self, n_feat: int, hidden: int = 32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_feat, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, 1),
        )
        # initialise last layer small / bias 0 -> near-uniform initial weights
        nn.init.zeros_(self.net[-1].bias)
        nn.init.normal_(self.net[-1].weight, mean=0.0, std=0.01)

    def forward(self, feat):  # feat: [B, n_tr, F]
        logits = self.net(feat).squeeze(-1)  # [B, n_tr]
        # bounded around 1: w in [0.5, 1.5] (prevents extreme spiky weights on OOD)
        w = 1.0 + 0.5 * torch.tanh(logits)
        return w


def _prepare_scene_entry(ds, ddir, sc):
    root = scene_dir(sc, ddir)
    meta = json.loads((root / "meta.json").read_text(encoding="utf-8"))
    scene = np.load(root / "scene.npy").astype(np.float32)
    targets = [(float(tt["x_m"]), float(tt["y_m"]) - float(tt["r_m"]))
               for tt in meta.get("targets", [])]
    return {
        "dataset": ds, "scene_id": sc, "root": root, "meta": meta, "arr": scene,
        "targets": targets,
        "true_x": targets[0][0] if targets else None,
        "true_top": targets[0][1] if targets else None,
        "wall_back": float(meta["wall"]["back_y_m"]),
        "wall": meta["wall"], "n_s": scene.shape[1],
    }


def _make_samples(entries, modes_counts, base_seed: int, grid_x, grid_y, tag: str):
    """Return list of dicts with features, J, target gaussian, coords."""
    samples = []
    for ei, e in enumerate(entries):
        for mode, count in modes_counts:
            for k in range(count):
                seed = base_seed + ei * 1000 + {"clean": 0, "mild": 100, "severe": 300}[mode] + k
                scene_p = _apply_perturb(e["arr"], e["meta"], mode, seed)
                resid = _residual(scene_p)
                feat = _trace_features(scene_p, resid)
                J = _compute_J(resid, e["meta"], grid_x, grid_y)
                Xg, Yg = np.meshgrid(grid_x, grid_y, indexing="ij")
                G = np.zeros_like(Xg, dtype=np.float32)
                loc = np.zeros_like(Xg, dtype=bool)
                for tx, ty in e["targets"]:
                    G += np.exp(-((Xg - tx) ** 2 + (Yg - ty) ** 2) / (2 * 0.08 ** 2)).astype(np.float32)
                    loc |= (np.abs(Xg - tx) <= 0.40) & (np.abs(Yg - ty) <= 0.40)
                samples.append({
                    "entry": e, "mode": mode, "seed": seed, "tag": tag,
                    "features": feat, "J": J, "G": G.reshape(-1),
                    "loc": loc.reshape(-1),
                    "x_grid": Xg.reshape(-1).astype(np.float32),
                    "y_grid": Yg.reshape(-1).astype(np.float32),
                    "targets": e["targets"],
                    "true_x": e["true_x"], "true_top": e["true_top"],
                })
    return samples


def _loss_batch(model, batch, device):
    feats = torch.tensor(np.stack([b["features"] for b in batch]), device=device)  # B,60,F
    J = torch.tensor(np.stack([b["J"] for b in batch]), device=device).reshape(len(batch), batch[0]["J"].shape[0], -1)
    G = torch.tensor(np.stack([b["G"] for b in batch]), device=device)
    locf = torch.tensor(np.stack([b["loc"] for b in batch]), device=device, dtype=torch.float32)
    w = model(feats)  # B,60
    I = torch.einsum("bi,bip->bp", w, J)
    # local target window(s) around true front surface(s) (+-0.40 m)
    I_loc = I * locf
    G_loc = G * locf
    # shape match of local energy concentration (cosine, scale invariant)
    G_hat = G_loc / (G_loc.norm(dim=1, keepdim=True) + 1e-8)
    I_hat = I_loc / (I_loc.norm(dim=1, keepdim=True) + 1e-8)
    loss_cos = (1.0 - (I_hat * G_hat).sum(dim=1)).mean()
    # energy fraction inside local window (suppress clutter outside target window)
    E_in = I_loc.sum(dim=1) / (I.sum(dim=1) + 1e-8)
    loss_energy = (1.0 - E_in).mean()
    # bounded weight penalty around 1
    loss_w = ((w - 1.0) ** 2).mean()
    loss = loss_cos + 1.0 * loss_energy + 0.02 * loss_w
    return loss, loss_cos, loss_energy, w



def _metrics_for_targets(img, targets, wall_back):
    """Evaluate an image for 0, 1 or 2 targets on the common grid.

    Single-target scenes use taskb_benchmark._metrics unchanged.  For
    double-target scenes, extract top-k NMS peaks (0.35 m minimum separation),
    match them to true front-surface targets by minimum total distance, and
    report mean/worst target error while keeping FWHM/SLL/SCR around the
    primary peak.  Empty scenes report only peak/contrast (error fields blank).
    """
    if len(targets) == 1:
        bm = _metrics(img, targets[0][0], targets[0][1], wall_back)
        bm["err_t1_m"] = bm["err_dist_m"]
        bm["err_t2_m"] = ""
        bm["err_max_target_m"] = bm["err_dist_m"]
        return bm

    X, Y = np.meshgrid(X_COMMON, Y_COMMON, indexing="ij")
    if len(targets) == 0:
        roi = Y >= wall_back + 0.05
        sub = np.where(roi, np.abs(img), -np.inf)
        j, i = np.unravel_index(np.argmax(sub), sub.shape)
        bm = _metrics(img, float(X_COMMON[j]), float(Y_COMMON[i]), wall_back)
        bm["err_dist_m"] = ""; bm["err_x_m"] = ""; bm["err_y_m"] = ""
        bm["err_t1_m"] = ""; bm["err_t2_m"] = ""; bm["err_max_target_m"] = ""
        return bm

    roi = Y >= wall_back + 0.05
    work = np.where(roi, np.abs(img), -np.inf).copy()
    peaks = []
    for _ in range(len(targets)):
        j, i = np.unravel_index(np.argmax(work), work.shape)
        if not np.isfinite(work[j, i]):
            break
        peaks.append((float(X_COMMON[j]), float(Y_COMMON[i])))
        work[(X - X_COMMON[j]) ** 2 + (Y - Y_COMMON[i]) ** 2 <= 0.35 ** 2] = -np.inf
    while len(peaks) < len(targets):
        peaks.append(peaks[-1] if peaks else (float(X_COMMON[0]), float(Y_COMMON[0])))
    best = None
    for perm in permutations(range(len(targets))):
        errs = [math.hypot(targets[k][0] - peaks[perm[k]][0], targets[k][1] - peaks[perm[k]][1])
                for k in range(len(targets))]
        if best is None or sum(errs) < sum(best[0]):
            best = (errs, perm)
    errs, perm = best
    bm = _metrics(img, targets[0][0], targets[0][1], wall_back)
    dx = [peaks[perm[k]][0] - targets[k][0] for k in range(len(targets))]
    dy = [peaks[perm[k]][1] - targets[k][1] for k in range(len(targets))]
    bm["err_dist_m"] = round(float(np.mean(errs)), 4)
    bm["err_x_m"] = round(float(np.mean(dx)), 4)
    bm["err_y_m"] = round(float(np.mean(dy)), 4)
    bm["err_t1_m"] = round(float(errs[0]), 4)
    bm["err_t2_m"] = round(float(errs[1]), 4) if len(errs) > 1 else ""
    bm["err_max_target_m"] = round(float(max(errs)), 4)
    bm["peak_x_m"] = round(peaks[0][0], 4)
    bm["peak_y_m"] = round(peaks[0][1], 4)
    return bm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=120)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=20261224)
    args = ap.parse_args()
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device)
    t_start = time.perf_counter()

    train_entries = [_prepare_scene_entry(*x) for x in TRAIN]
    val_entries = [_prepare_scene_entry(*x) for x in VAL]
    test_sets = {
        "test_v1": [_prepare_scene_entry(*x) for x in TEST_V1],
        "test_v3": [_prepare_scene_entry(*x) for x in TEST_V3],
        "test_ood": [_prepare_scene_entry(*x) for x in TEST_OOD],
        "test_ood_empty": [_prepare_scene_entry(*x) for x in TEST_OOD_EMPTY],
    }
    # ---------- build training/val samples on 2 cm grid ----------
    print("building training samples ...")
    train_samples = _make_samples(train_entries, TRAIN_SAMPLES, 50000, X2, Y2, "train")
    val_samples = _make_samples(val_entries, [("clean", 1), ("mild", 1), ("severe", 1)], 70000, X2, Y2, "val")
    print(f"train samples={len(train_samples)} val samples={len(val_samples)} "
          f"J shape={train_samples[0]['J'].shape} elapsed={time.perf_counter()-t_start:.1f}s")

    model = WeightMLP(train_samples[0]["features"].shape[1]).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)
    rng = np.random.default_rng(args.seed)
    best_val = 1e9; best_state = None
    log_rows = []
    # evaluate initial near-uniform model as fallback (prevents OOD catastrophe)
    model.eval()
    with torch.no_grad():
        init_v = []
        for s in range(0, len(val_samples), 8):
            batch = val_samples[s:s + 8]
            loss, _, _, _ = _loss_batch(model, batch, device)
            init_v.append(float(loss.cpu()))
        best_val = float(np.mean(init_v))
        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    print(f"initial val_loss={best_val:.4f} (fallback uniform weights)")
    # precompute target tensors? per batch conversion is fine
    for epoch in range(1, args.epochs + 1):
        model.train()
        idx = rng.permutation(len(train_samples))
        losses = []
        for s in range(0, len(idx), args.batch_size):
            batch = [train_samples[j] for j in idx[s:s + args.batch_size]]
            opt.zero_grad()
            loss, lc, lxy, w = _loss_batch(model, batch, device)
            loss.backward()
            opt.step()
            losses.append(float(loss.detach().cpu()))
        model.eval()
        with torch.no_grad():
            vlosses = []
            for s in range(0, len(val_samples), 8):
                batch = val_samples[s:s + 8]
                loss, _, _, _ = _loss_batch(model, batch, device)
                vlosses.append(float(loss.cpu()))
            vloss = float(np.mean(vlosses))
        if vloss < best_val:
            best_val = vloss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        log_rows.append({"epoch": epoch, "train_loss": round(float(np.mean(losses)), 5),
                         "val_loss": round(vloss, 5)})
        if epoch == 1 or epoch % 20 == 0:
            print(f"epoch {epoch:3d} train_loss={np.mean(losses):.4f} val_loss={vloss:.4f}")
    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), OUT_DIR / "b1_mlp.pt")
    with (OUT_DIR / "b1_training_log.csv").open("w", newline="", encoding="utf-8-sig") as f:
        wr = csv.DictWriter(f, fieldnames=["epoch", "train_loss", "val_loss"])
        wr.writeheader(); wr.writerows(log_rows)

    # ---------- evaluation on 1 cm grid ----------
    print("evaluating on 1 cm grid ...")
    eval_rows = []; weight_rows = []
    eval_counter = 0
    for set_name, entries in test_sets.items():
        for e in entries:
            for mode in TEST_MODES:
                eval_counter += 1
                if mode == "clean":
                    scene_p = e["arr"].astype(np.float32).copy()
                else:
                    # deterministic per (test_set, scene, mode) seed (no Python hash randomization)
                    seed = 90000 + eval_counter * 37 + {"mild": 0, "severe": 500}[mode]
                    scene_p = _apply_perturb(e["arr"], e["meta"], mode, seed)
                resid = _residual(scene_p)
                feat = _trace_features(scene_p, resid)
                J = _compute_J(resid, e["meta"], X_COMMON, Y_COMMON)  # 60,281,141
                # fixed weights w=1
                img_fixed = J.sum(axis=0)  # 281,141
                with torch.no_grad():
                    w = model(torch.tensor(feat[None], device=device)).cpu().numpy()[0]
                img_learned = np.tensordot(w, J, axes=(0, 0))
                for method, img, ww in [("fixed mean+BP Snell", img_fixed, np.ones(J.shape[0])),
                                        ("learned weights + mean+BP Snell", img_learned, w)]:
                    m = _metrics_for_targets(img, e["targets"], e["wall_back"])
                    eval_rows.append({
                        "test_set": set_name, "dataset": e["dataset"], "scene": e["scene_id"],
                        "n_targets": len(e["targets"]), "mode": mode, "method": method,
                        "err_dist_m": m["err_dist_m"], "err_x_m": m["err_x_m"], "err_y_m": m["err_y_m"],
                        "err_t1_m": m.get("err_t1_m", ""), "err_t2_m": m.get("err_t2_m", ""),
                        "err_max_target_m": m.get("err_max_target_m", ""),
                        "FWHM_x_m": m["FWHM_x_m"], "FWHM_y_m": m["FWHM_y_m"],
                        "SLL_dB": m["SLL_dB"], "SCR_dB": m["SCR_dB"],
                        "peak_x_m": m["peak_x_m"], "peak_y_m": m["peak_y_m"],
                    })
                    weight_rows.append({
                        "test_set": set_name, "dataset": e["dataset"], "scene": e["scene_id"],
                        "mode": mode, "method": method,
                        "w_mean": round(float(np.mean(ww)), 4), "w_std": round(float(np.std(ww)), 4),
                        "w_min": round(float(np.min(ww)), 4), "w_max": round(float(np.max(ww)), 4),
                        "w_std_over_mean": round(float(np.std(ww) / max(np.mean(ww), 1e-9)), 4),
                    })
    ef = ["test_set", "dataset", "scene", "n_targets", "mode", "method",
          "err_dist_m", "err_x_m", "err_y_m", "err_t1_m", "err_t2_m", "err_max_target_m",
          "FWHM_x_m", "FWHM_y_m", "SLL_dB", "SCR_dB", "peak_x_m", "peak_y_m"]
    with (OUT_DIR / "b1_eval_metrics.csv").open("w", newline="", encoding="utf-8-sig") as f:
        wr = csv.DictWriter(f, fieldnames=ef); wr.writeheader(); wr.writerows(eval_rows)
    wf = ["test_set", "dataset", "scene", "mode", "method", "w_mean", "w_std", "w_min", "w_max", "w_std_over_mean"]
    with (OUT_DIR / "b1_weight_stats.csv").open("w", newline="", encoding="utf-8-sig") as f:
        wr = csv.DictWriter(f, fieldnames=wf); wr.writeheader(); wr.writerows(weight_rows)
    # summary
    summ = []
    for ts in ["test_v1", "test_v3", "test_ood", "test_ood_empty"]:
        for mode in TEST_MODES:
            for method in ["fixed mean+BP Snell", "learned weights + mean+BP Snell"]:
                rs = [r for r in eval_rows if r["test_set"] == ts and r["mode"] == mode and r["method"] == method]
                if not rs: continue
                errs = np.array([float(r["err_dist_m"]) for r in rs if r["err_dist_m"] not in ("", None)])
                worst = np.array([float(r["err_max_target_m"]) for r in rs if r["err_max_target_m"] not in ("", None)])
                # SCR/SLL around one peak treat a second target as background; only
                # summarise them for single-target (n_targets=1) and empty (0) scenes.
                scr = np.array([float(r["SCR_dB"]) for r in rs
                                if r["SCR_dB"] not in ("", None) and int(r["n_targets"]) <= 1])
                summ.append({"test_set": ts, "mode": mode, "method": method, "n": len(rs),
                             "n_err": len(errs), "n_scr": len(scr),
                             "err_mean_cm": round(float(errs.mean()) * 100, 2) if len(errs) else "",
                             "err_median_cm": round(float(np.median(errs)) * 100, 2) if len(errs) else "",
                             "err_max_cm": round(float(errs.max()) * 100, 2) if len(errs) else "",
                             "err_worst_target_cm": round(float(worst.max()) * 100, 2) if len(worst) else "",
                             "SCR_mean_dB": round(float(scr.mean()), 2) if len(scr) else ""})
    sf = ["test_set", "mode", "method", "n", "n_err", "n_scr", "err_mean_cm", "err_median_cm", "err_max_cm",
          "err_worst_target_cm", "SCR_mean_dB"]
    with (OUT_DIR / "b1_summary.csv").open("w", newline="", encoding="utf-8-sig") as f:
        wr = csv.DictWriter(f, fieldnames=sf); wr.writeheader(); wr.writerows(summ)
    print("\nB1 summary:")
    for r in summ:
        em = f"{r['err_mean_cm']:5.1f}" if r["err_mean_cm"] != "" else "  -  "
        wm = f"{r['err_worst_target_cm']:5.1f}" if r["err_worst_target_cm"] != "" else "  -  "
        print(f"  {r['test_set']:14s} {r['mode']:6s} {r['method']:34s} n={r['n']} "
              f"err_mean={em}cm worst={wm}cm SCR={r['SCR_mean_dB']}")
    print("weight stats (learned, clean/mild/severe mean std):")
    for mode in TEST_MODES:
        rs = [r for r in weight_rows if r["method"].startswith("learned") and r["mode"] == mode]
        if rs:
            print(f"  {mode}: w_std mean={np.mean([r['w_std'] for r in rs]):.3f}, "
                  f"min={min(r['w_min'] for r in rs):.3f}, max={max(r['w_max'] for r in rs):.3f}, "
                  f"std/mean={np.mean([r['w_std_over_mean'] for r in rs]):.3f}")
    print(f"done in {time.perf_counter()-t_start:.1f}s")


if __name__ == "__main__":
    main()
