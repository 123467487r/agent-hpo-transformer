"""HPO Agent v6: single-target per-material val, objective = macro_mean + 0.3*max_material_err.

Strictly follows docs/ppt/agent11_prompt_v6.md. Does not modify v1-v5 scripts/results/docs.
Outputs: results/agent_hpo_v6/
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import time
import zlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import requests
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from train_transformer_weights import (
    TraceTransformerWeightHead, _make_samples, _prepare_scene_entry,
    _trace_features, _compute_J, _residual, X2, Y2,
)
from taskb_b1_weights import _metrics_for_targets, _apply_perturb, PERT
from perturb_data import _perturb
from common import DATA_DIR, PROJECT_ROOT
from taskb_benchmark import X_COMMON, Y_COMMON

OUT = PROJECT_ROOT / "results" / "agent_hpo_v6"
MANIFEST = PROJECT_ROOT / "data" / "sim" / "v1_full" / "trainval60_manifest.json"
CONFIG_CSV = PROJECT_ROOT / "data" / "sim" / "v1_full" / "config.csv"
V1 = DATA_DIR
VF = DATA_DIR.parent / "v1_full"
SEEDS = [20261229, 20261230]

SPACE = {
    "lr": [3e-4, 1e-3, 3e-3],
    "d_model": [16, 32, 48],
    "n_layers": [1, 2],
    "n_heads": [2, 4],
    "d_ff": [64, 128, 256],
    "dropout": [0.0, 0.1],
    "loss_w": [0.02, 0.1],
    "epochs": [10, 20, 30],
}
BASELINE_HPO = {"lr": 1e-3, "d_model": 32, "n_layers": 2, "n_heads": 4,
                "d_ff": 128, "dropout": 0.0, "loss_w": 0.02, "epochs": 30}
DEFAULT_MODE_MIX = {"clean": 2, "mild": 2, "severe": 2}
FLOAT_KEYS = {"lr", "dropout", "loss_w"}
MAX_ACTIONS = 18
MAX_TRIALS = 6
MAX_SIM = 1
WALL_BUDGET_S = 2400.0  # 40 min hard cap
MAX_CACHE = 768
MAX_NEW_PER_ACTION = 128
MATERIALS = ["gypsum", "plywood", "brick", "concrete"]
SPLIT_SEED = 20261230

SYSTEM_PROMPT = (
    "You are a multi-action HPO/data Agent for a small hand-written Transformer weight head "
    "used with differentiable BP on through-wall radar B-scan data. Primary objective: MINIMIZE "
    "score = macro_mean_err + 0.3 * max_material_err (cm), where macro_mean_err is the mean of the "
    "4 per-material mean localization errors on 12 clean SINGLE-TARGET validation scenes "
    "(4 wall materials: gypsum, plywood, brick, concrete; exactly 3 single-target val scenes per "
    "material) and max_material_err is the worst of the 4 per-material mean errors; mean over "
    "seeds [20261229, 20261230]. clean_val_loss is auxiliary. A separate 4-scene double-target set "
    "is diagnostic/reporting ONLY and is never scored or used for selection. "
    "Actions (strict JSON with top-level fields and reason):\n"
    "- SET_HPO e.g. {\"action\":\"SET_HPO\",\"config\":{\"lr\":0.003,\"d_model\":48,\"n_layers\":2,\"n_heads\":4,\"d_ff\":256,\"dropout\":0.1,\"loss_w\":0.02,\"epochs\":30},\"reason\":\"...\"}\n"
    "- SELECT_DATA e.g. {\"action\":\"SELECT_DATA\",\"scene_filter\":{\"wall_material\":\"concrete\",\"max_scenes\":12},\"reason\":\"...\"} or {\"action\":\"SELECT_DATA\",\"scene_ids\":[\"scene_0001\",\"scene_0005\"],\"reason\":\"...\"} (MUST cover >=3 wall materials and >=4 scenes per selected material; val scenes forbidden)\n"
    "- AUGMENT e.g. {\"action\":\"AUGMENT\",\"mode_mix\":{\"clean\":2,\"mild\":2,\"severe\":2},\"custom\":[{\"noise_snr_db\":20,\"jitter_ps\":50,\"gain_jitter\":0.05,\"dropout\":0.05,\"count\":2}],\"reason\":\"...\"}\n"
    "- TRAIN_EVAL {\"action\":\"TRAIN_EVAL\",\"reason\":\"...\"} (ONLY action that trains/evaluates; costs 1 trial)\n"
    "- DIAGNOSE {\"action\":\"DIAGNOSE\",\"reason\":\"...\"} (free; at most once per trial)\n"
    "- SIMULATE_SCENE e.g. {\"action\":\"SIMULATE_SCENE\",\"scene_id\":\"scene_0003\",\"reason\":\"...\"} (max 1; only from sim_candidates; on success the new scene is automatically added to the current recipe if cache/coverage allow, otherwise it is pending and must be selected with SELECT_DATA)\n"
    "- STOP {\"action\":\"STOP\",\"reason\":\"...\"}\n"
    "The default data recipe = baseline data (44 train scenes, mode 2/2/2); changing only HPO rarely gives large gains. "
    "You are strongly encouraged to try a data action (SELECT_DATA / AUGMENT / SIMULATE_SCENE) before TRAIN_EVAL, "
    "but always keep >=3 wall materials and >=4 scenes per selected material. "
    "SET_HPO/SELECT_DATA/AUGMENT only configure; they do NOT train or score. Do not repeat an HPO/data combination "
    "already evaluated or set; AUGMENT/SELECT_DATA producing an unchanged or previously used recipe are rejected "
    "without consuming an action, and duplicate TRAIN_EVAL is also rejected without training. Never mention or "
    "assume test_v1/v3/OOD data."
)
def _cfg_key(cfg):
    return json.dumps({k: cfg[k] for k in SPACE}, sort_keys=True)


def _sanitize_hpo(cfg):
    if not isinstance(cfg, dict):
        return None
    out = {}
    try:
        for k, choices in SPACE.items():
            if k not in cfg:
                return None
            v = float(cfg[k])
            if k in FLOAT_KEYS:
                out[k] = min(choices, key=lambda c: abs(float(c) - v))
            else:
                out[k] = int(min(choices, key=lambda c: abs(int(c) - int(round(v)))))
        if out["d_model"] % out["n_heads"] != 0:
            return None
        return out
    except Exception:
        return None


def _extract_json(text):
    s = text.strip()
    s = re.sub(r"^```(?:json)?\s*", "", s)
    s = re.sub(r"\s*```$", "", s)
    try:
        return json.loads(s)
    except Exception:
        pass
    m = re.search(r"\{.*\}", s, flags=re.S)
    if not m:
        raise ValueError("no JSON object")
    return json.loads(m.group(0))


def _loss_components_w(model, batch, device, loss_w):
    feats = torch.tensor(np.stack([b["features"] for b in batch]), device=device)
    J = np.stack([b["J"] for b in batch]).astype(np.float32)
    J = torch.tensor(J, device=device).reshape(len(batch), batch[0]["J"].shape[0], -1)
    G = torch.tensor(np.stack([b["G"] for b in batch]), device=device)
    locf = torch.tensor(np.stack([b["loc"] for b in batch]), device=device, dtype=torch.float32)
    w = model(feats)
    I = torch.einsum("bi,bip->bp", w, J)
    I_loc = I * locf
    G_loc = G * locf
    G_hat = G_loc / (G_loc.norm(dim=1, keepdim=True) + 1e-8)
    I_hat = I_loc / (I_loc.norm(dim=1, keepdim=True) + 1e-8)
    loss_cos = (1.0 - (I_hat * G_hat).sum(dim=1)).mean()
    E_in = I_loc.sum(dim=1) / (I.sum(dim=1) + 1e-8)
    loss_energy = (1.0 - E_in).mean()
    loss_wt = ((w - 1.0) ** 2).mean()
    total = loss_cos + 1.0 * loss_energy + float(loss_w) * loss_wt
    return total, loss_cos, loss_energy, loss_wt


def _mean_loss_groups(model, samples, device, loss_w):
    if not samples:
        return None
    model.eval()
    with torch.no_grad():
        vals = []
        for s in range(0, len(samples), 8):
            t, *_ = _loss_components_w(model, samples[s:s + 8], device, loss_w)
            vals.append(float(t.cpu()))
    return float(np.mean(vals))


def _loss_breakdown(model, samples, device, loss_w):
    model.eval()
    tot = cos = en = wt = 0.0
    with torch.no_grad():
        n = 0
        for s in range(0, len(samples), 8):
            b = samples[s:s + 8]
            t, c, e, w = _loss_components_w(model, b, device, loss_w)
            tot += float(t.cpu()) * len(b); cos += float(c.cpu()) * len(b)
            en += float(e.cpu()) * len(b); wt += float(w.cpu()) * len(b); n += len(b)
    return {"total": tot / n, "cos": cos / n, "energy": en / n, "weight": wt / n}


def _loc_records(model, loc_samples, device):
    """Localization errors (cm) on samples with 1 cm J maps (J shape 60x281x141)."""
    model.eval()
    recs = []
    with torch.no_grad():
        for s in loc_samples:
            ft = torch.tensor(s["features"][None], device=device)
            w = model(ft)[0]
            J = torch.tensor(s["J"].astype(np.float32), device=device)
            img = torch.tensordot(w, J, dims=([0], [0])).cpu().numpy()
            m = _metrics_for_targets(img, s["entry"]["targets"], s["entry"]["wall_back"])
            recs.append({"scene": s["entry"]["scene_id"], "mode": s["mode"],
                         "wall_material": s["entry"]["meta"]["wall"]["material"],
                         "n_targets": len(s["entry"]["targets"]),
                         "err_cm": None if m["err_dist_m"] in ("", None) else float(m["err_dist_m"]) * 100})
    return recs


def _mean_loc_cm(model, loc_samples, device):
    rs = _loc_records(model, loc_samples, device)
    vals = [r["err_cm"] for r in rs if r["err_cm"] is not None]
    return float(np.mean(vals)) if vals else float("inf")


def _loc_group_means(recs, key):
    out = {}
    for k in sorted({str(r[key]) for r in recs}):
        vals = [r["err_cm"] for r in recs if str(r[key]) == k and r["err_cm"] is not None]
        out[k] = float(np.mean(vals)) if vals else None
    return out


def _loc_stats_clean(loc_recs):
    """Score from clean single-target localization records.

    Returns plain mean, macro mean over materials, per-material means,
    worst material, and score = macro_mean + 0.3 * worst_material_mean (cm).
    """
    clean = [r for r in loc_recs if r["mode"] == "clean" and r["err_cm"] is not None]
    vals = [r["err_cm"] for r in clean]
    plain_mean = float(np.mean(vals)) if vals else float("inf")
    mat_err = {}
    for m in MATERIALS:
        mv = [r["err_cm"] for r in clean if r["wall_material"] == m and r["err_cm"] is not None]
        mat_err[m] = float(np.mean(mv)) if mv else float("nan")
    valid = {m: v for m, v in mat_err.items() if np.isfinite(v)}
    macro_mean = float(np.mean(list(valid.values()))) if valid else float("inf")
    worst_mat = max(valid, key=valid.get) if valid else None
    worst_val = float(valid[worst_mat]) if valid else float("inf")
    score = float(macro_mean + 0.3 * worst_val) if valid else float("inf")
    return {"plain_mean_err_cm": plain_mean, "macro_mean_err_cm": macro_mean,
            "mat_err_cm": mat_err, "worst_mat": worst_mat,
            "worst_mat_err_cm": worst_val, "score": float(score)}


def _train_seed_diag_v6(hpo, train_samples, val_all, val_clean, val_all_loc, val_clean_loc,
                        double_diag_loc, device, seed):
    """Train one seed; select best epoch by score = macro_mean + 0.3*max_material_err.

    Only the 12 single-target clean val scenes participate in selection.
    double_diag_loc (4 double-target scenes) is evaluated after training only for reporting.
    """
    torch.manual_seed(seed); np.random.seed(seed)
    n_feat = train_samples[0]["features"].shape[1]
    model = TraceTransformerWeightHead(
        n_tokens=60, n_feat=n_feat, d_model=hpo["d_model"], n_heads=hpo["n_heads"],
        n_layers=hpo["n_layers"], d_ff=hpo["d_ff"], dropout=hpo["dropout"],
    ).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=hpo["lr"], weight_decay=1e-4)
    rng = np.random.default_rng(seed)
    model.eval()
    with torch.no_grad():
        init_stats = _loc_stats_clean(_loc_records(model, val_clean_loc, device))
        best_score = init_stats["score"]
        best_clean_loss = _mean_loss_groups(model, val_clean, device, hpo["loss_w"])
        best_stats = init_stats
    best_epoch = 0
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    log = []
    t0 = time.perf_counter()
    for ep in range(1, hpo["epochs"] + 1):
        model.train(); idx = rng.permutation(len(train_samples)); losses = []
        for s_idx in range(0, len(idx), 16):
            batch = [train_samples[j] for j in idx[s_idx:s_idx + 16]]
            opt.zero_grad()
            loss, *_ = _loss_components_w(model, batch, device, hpo["loss_w"])
            loss.backward(); opt.step()
            losses.append(float(loss.detach().cpu()))
        model.eval()
        with torch.no_grad():
            clean_loss = _mean_loss_groups(model, val_clean, device, hpo["loss_w"])
            st = _loc_stats_clean(_loc_records(model, val_clean_loc, device))
        if (st["score"] < best_score - 1e-12) or (abs(st["score"] - best_score) <= 1e-12 and clean_loss < best_clean_loss - 1e-12):
            best_score, best_clean_loss = st["score"], clean_loss
            best_stats = st
            best_epoch = ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        log.append({"epoch": ep, "train_loss": float(np.mean(losses)),
                    "clean_val_loss": float(clean_loss),
                    "clean_loc_err_cm": float(st["plain_mean_err_cm"]),
                    "clean_macro_mean_cm": float(st["macro_mean_err_cm"]),
                    "clean_score": float(st["score"]),
                    "worst_mat_err_cm": float(st["worst_mat_err_cm"])})
    model.load_state_dict(best_state); model.eval()
    mixed = _mean_loss_groups(model, val_all, device, hpo["loss_w"])
    comp_clean = _loss_breakdown(model, val_clean, device, hpo["loss_w"])
    comp_mixed = _loss_breakdown(model, val_all, device, hpo["loss_w"])
    mode_loss = {m: _mean_loss_groups(model, [s for s in val_all if s["mode"] == m], device, hpo["loss_w"])
                 for m in ["clean", "mild", "severe"]}
    grp_mat = {}; grp_nt = {}
    for mat in sorted({s["entry"]["meta"]["wall"]["material"] for s in val_clean}):
        grp_mat[mat] = _mean_loss_groups(model, [s for s in val_clean if s["entry"]["meta"]["wall"]["material"] == mat], device, hpo["loss_w"])
    for ntg in sorted({len(s["entry"]["targets"]) for s in val_clean}):
        grp_nt[str(ntg)] = _mean_loss_groups(model, [s for s in val_clean if len(s["entry"]["targets"]) == ntg], device, hpo["loss_w"])
    per_scene_loss = {sid: _mean_loss_groups(model, [s for s in val_clean if s["entry"]["scene_id"] == sid], device, hpo["loss_w"])
                      for sid in sorted({s["entry"]["scene_id"] for s in val_clean})}
    loc_recs = _loc_records(model, val_all_loc, device) if val_all_loc else []
    loc_clean_recs = _loc_records(model, val_clean_loc, device)
    st = _loc_stats_clean(loc_clean_recs)
    # diagnostic only: 4 double-target clean scenes, never used in selection
    double_recs = _loc_records(model, double_diag_loc, device) if double_diag_loc else []
    double_vals = [r["err_cm"] for r in double_recs if r["err_cm"] is not None]
    double_mean = float(np.mean(double_vals)) if double_vals else float("nan")
    double_per_scene = {r["scene"]: r["err_cm"] for r in double_recs}
    double_per_mat = _loc_group_means(double_recs, "wall_material")
    mode_loc = _loc_group_means(loc_recs, "mode")
    wall_loc = _loc_group_means(loc_clean_recs, "wall_material")
    nt_loc = _loc_group_means(loc_clean_recs, "n_targets")
    per_scene_loc = {r["scene"]: r["err_cm"] for r in loc_clean_recs}
    train_at_best = log[best_epoch - 1]["train_loss"] if best_epoch > 0 and log else log[-1]["train_loss"]
    return {"seed": seed,
            "clean_loc_err_cm": float(st["plain_mean_err_cm"]),
            "macro_mean_err_cm": float(st["macro_mean_err_cm"]),
            "clean_mat_err_cm": st["mat_err_cm"], "worst_mat": st["worst_mat"],
            "worst_mat_err_cm": float(st["worst_mat_err_cm"]),
            "score": float(st["score"]), "clean_val_loss": float(best_clean_loss),
            "mixed_val_loss": float(mixed), "best_epoch": int(best_epoch),
            "train_loss_best": float(train_at_best), "train_loss_last": float(log[-1]["train_loss"]),
            "components_clean": comp_clean, "components_mixed": comp_mixed,
            "mode_val_loss": mode_loss, "group_wall_material": grp_mat,
            "group_n_targets": grp_nt, "per_scene_clean_val_loss": per_scene_loss,
            "mode_loc_err_cm": mode_loc, "group_wall_material_loc_err_cm": wall_loc,
            "group_n_targets_loc_err_cm": nt_loc, "per_scene_clean_loc_err_cm": per_scene_loc,
            "double_diag_loc_err_cm": double_mean, "double_diag_per_scene_cm": double_per_scene,
            "double_diag_per_material_cm": double_per_mat,
            "loc_records": loc_recs, "elapsed_s": time.perf_counter() - t0,
            "log": log, "model": model}


def _avg_dict_list(ds):
    keys = ds[0].keys(); out = {}
    for k in keys:
        vals = [d[k] for d in ds if d[k] is not None]
        out[k] = float(np.mean(vals)) if vals else None
    return out


def _recipe_summary(recipe):
    return {"scene_ids": recipe["scene_ids"], "n_scenes": len(recipe["scene_ids"]),
            "mode_mix": recipe["mode_mix"], "custom": recipe["custom"]}


def _recipe_key(recipe):
    canon = {"scene_ids": sorted(recipe["scene_ids"]),
             "mode_mix": {k: int(recipe["mode_mix"].get(k, 0)) for k in ["clean", "mild", "severe"]},
             "custom": sorted([json.dumps(c, sort_keys=True) for c in recipe["custom"]])}
    h = hashlib.md5(json.dumps(canon, sort_keys=True).encode()).hexdigest()[:12]
    return h, canon


def _fallback_custom_validate(custom):
    if not isinstance(custom, list):
        return None
    out = []
    for c in custom:
        if not isinstance(c, dict):
            return None
        try:
            spec = {"noise_snr_db": float(c.get("noise_snr_db", 30)),
                    "jitter_ps": float(c.get("jitter_ps", 0)),
                    "gain_jitter": float(c.get("gain_jitter", 0.0)),
                    "dropout": float(c.get("dropout", 0.0)),
                    "count": int(c.get("count", 1))}
        except Exception:
            return None
        if spec["count"] < 1 or spec["count"] > 6:
            return None
        if spec["noise_snr_db"] < 5 or spec["noise_snr_db"] > 60:
            return None
        if spec["jitter_ps"] < 0 or spec["jitter_ps"] > 200:
            return None
        if spec["gain_jitter"] < 0 or spec["gain_jitter"] > 0.5:
            return None
        if spec["dropout"] < 0 or spec["dropout"] > 0.5:
            return None
        out.append(spec)
    return out


def _make_stratified_split(train40_ids, val12_ids):
    """Deterministically split 60 simulated v1_full scenes by wall material.

    Per material: 3 single-target main-val + 1 double-target diagnostic + 11 train.
    The double-target scene is NOT part of score/selection and NOT in the train pool.
    """
    import random
    all_ids = list(dict.fromkeys(list(train40_ids) + list(val12_ids)))
    groups = {}
    for sid in sorted(all_ids):
        m = json.loads((VF / sid / "meta.json").read_text(encoding="utf-8"))
        mat = m["wall"]["material"]
        nt = len(m.get("targets", []))
        groups.setdefault(mat, {1: [], 2: [], 0: []})[nt].append(sid)
    val_single = []; val_double = []; train_ids = []; stats = {}
    seed_used = {}
    for mi, mat in enumerate(sorted(groups)):
        g = groups[mat]
        rng = random.Random(SPLIT_SEED + mi)
        pool_single = list(g.get(1, [])); rng.shuffle(pool_single)
        picks_single = sorted(pool_single[:min(3, len(pool_single))])
        pool_double = list(g.get(2, [])); rng.shuffle(pool_double)
        picks_double = sorted(pool_double[:min(1, len(pool_double))])
        picks = set(picks_single) | set(picks_double)
        val_single.extend(picks_single); val_double.extend(picks_double)
        rest = sorted([s for s in all_ids if s not in picks and
                       json.loads((VF / s / "meta.json").read_text(encoding="utf-8"))["wall"]["material"] == mat])
        train_ids.extend(rest)
        stats[mat] = {"total": len(g[1]) + len(g[2]) + len(g[0]),
                      "train": len(rest), "val_single": len(picks_single),
                      "val_double_diag": len(picks_double),
                      "source_counts": {str(k): len(g.get(k, [])) for k in [0, 1, 2]},
                      "val_single_ids": picks_single, "val_double_ids": picks_double}
        seed_used[mat] = SPLIT_SEED + mi
    return sorted(train_ids), sorted(val_single), sorted(val_double), stats, seed_used


class HPOAgentV6:
    def __init__(self, out_dir: Path, max_actions=MAX_ACTIONS, max_trials=MAX_TRIALS, max_sim=MAX_SIM):
        self.out_dir = out_dir
        self.logs_dir = out_dir / "logs"; self.logs_dir.mkdir(parents=True, exist_ok=True)
        self.sim_logs = out_dir / "sim_logs"; self.sim_logs.mkdir(parents=True, exist_ok=True)
        self.max_actions = max_actions; self.max_trials = max_trials; self.max_sim = max_sim
        self.actions_used = 0; self.trials_used = 0; self.sim_used = 0
        self.t_start = time.perf_counter()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        man = json.loads(MANIFEST.read_text(encoding="utf-8"))
        train_ids, val_single, val_double, split_stats, split_seeds = _make_stratified_split(man["train48"], man["val12"])
        self.train_ids = train_ids
        self.val_single_ids = val_single; self.val_double_ids = val_double
        self.val_ids = sorted(set(val_single) | set(val_double))
        self.train48 = list(train_ids); self.val12 = list(val_single)
        self.val_forbidden = set(self.val_ids)
        self.split_info = {
            "source": "data/sim/v1_full/trainval60_manifest.json train48+val12 (60 simulated scenes)",
            "split_seed": SPLIT_SEED, "per_material_seed": split_seeds,
            "rule": "per wall material: 3 single-target main-val + 1 double-target diagnostic + 11 train; double-target is diagnostic only (not in score/selection/train pool)",
            "train_ids": train_ids, "val_ids": self.val_ids,
            "val_single_ids": val_single, "val_double_ids": val_double,
            "val_target_ids": val_single, "val_empty_ids": [],
            "per_material": split_stats,
            "n_train": len(train_ids), "n_val_single": len(val_single),
            "n_val_double_diag": len(val_double), "n_val_total": len(self.val_ids),
        }
        (out_dir / "split.json").write_text(json.dumps(self.split_info, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"stratified split: train={len(train_ids)} val_single={len(val_single)} val_double_diag={len(val_double)} per_material={split_stats}", flush=True)
        # candidates for SIMULATE_SCENE: un-simulated, split=train, n_targets=1
        self.sim_candidates = self._make_sim_candidates()
        (out_dir / "sim_candidates.json").write_text(json.dumps(self.sim_candidates, indent=2, ensure_ascii=False), encoding="utf-8")
        self.pool = list(self.train48)  # 44 train scenes (empties included; sample builder skips empty)
        self.pool_meta = {s: self._scene_meta_quick(s) for s in self.pool}
        # caches
        self.entry_cache = {}
        self.unit_cache = {}  # unit key -> sample dict
        self.recipe_cache = {}  # recipe hash -> list sample dicts
        # main validation samples: 12 single-target scenes; clean 12 samples drive score
        print("building single-target validation samples ...", flush=True)
        val_entries = [_prepare_scene_entry("v1_full", VF, s) for s in self.val_single_ids]
        val_entries = [e for e in val_entries if len(e.get("targets", [])) == 1]
        print(f"single-target val scenes={len(val_entries)} (clean val samples={len(val_entries)})", flush=True)
        self.val_all = _make_samples(val_entries, [("clean", 1), ("mild", 1), ("severe", 1)], 70000, X2, Y2)
        self.val_clean = [s for s in self.val_all if s["mode"] == "clean"]
        print("building 1 cm clean/mild/severe validation J maps for localization error ...", flush=True)
        self.val_all_loc = _make_samples(val_entries, [("clean", 1), ("mild", 1), ("severe", 1)], 70000, X_COMMON, Y_COMMON)
        self.val_clean_loc = [s for s in self.val_all_loc if s["mode"] == "clean"]
        print("building 1 cm clean J maps for 4 double-target diagnostic scenes ...", flush=True)
        double_entries = [_prepare_scene_entry("v1_full", VF, s) for s in self.val_double_ids]
        double_entries = [e for e in double_entries if len(e.get("targets", [])) == 2]
        self.val_double_loc = _make_samples(double_entries, [("clean", 1)], 70000, X_COMMON, Y_COMMON)
        print(f"val_all={len(self.val_all)} val_clean={len(self.val_clean)} "
              f"val_all_loc={len(self.val_all_loc)} val_clean_loc={len(self.val_clean_loc)} "
              f"val_double_diag={len(self.val_double_loc)}", flush=True)
        # default recipe and current state
        self.default_recipe = self._normalize_recipe({"scene_ids": list(self.train_ids), "mode_mix": dict(DEFAULT_MODE_MIX), "custom": []})
        self.recipe = json.loads(json.dumps(self.default_recipe))
        self.hpo = dict(BASELINE_HPO)
        self.trials = []
        self.memory = []
        self.tried_combos = set()
        self.last_trial = None
        self.last_diag = None
        self.last_diag_trial_id = None
        self.last_action_info = None
        self.last_action_name = None
        self.best = None
        self.recipes_seen = {}
        self.no_improve = 0
        self.setup_streak = 0
        self.stop_reason = None
        self.seen_set_hpos = set()
        self.action_counts = {}
        self.duplicate_rejections = 0
        self.retry_count = 0
        self.fallback_count = 0
        self.data_action_used = False
        self.simulated_scene_id = None
        self.simulated_scene_pending = False
        self.auto_added_sim_scene = False
        self.recipe_hashes_seen = {_recipe_key(self.default_recipe)[0]}
        self.llm_calls = 0; self.llm_errors = 0
        self.llm_available = bool(os.environ.get("ANTHROPIC_AUTH_TOKEN") or os.environ.get("DEEPSEEK_API_KEY"))
        self.key = os.environ.get("ANTHROPIC_AUTH_TOKEN") or os.environ.get("DEEPSEEK_API_KEY")
        self.base_url = os.environ.get("ANTHROPIC_BASE_URL", "https://api.deepseek.com/anthropic")
        self.model_name = os.environ.get("ANTHROPIC_MODEL", "deepseek-chat")
        # baseline reference (default data + baseline HPO), not counted in trial budget
        print("baseline reference ...", flush=True)
        self.baseline = self.run_trial_eval(self.default_recipe, dict(BASELINE_HPO), tag="baseline", source="baseline_ref")
        self.baseline.pop("model_states", None)
        self.tried_combos.add((self.baseline["recipe_hash"], _cfg_key(BASELINE_HPO)))
        self.seen_set_hpos.add((self.baseline["recipe_hash"], _cfg_key(BASELINE_HPO)))
        self.recipes_seen[self.baseline["recipe_hash"]] = {"recipe": self.default_recipe, "trial": 0,
                                                             "clean_score_mean": self.baseline["clean_score_mean"],
                                                             "macro_mean_err_cm": self.baseline["macro_mean_err_cm"],
                                                             "clean_loc_err_cm_mean": self.baseline["clean_loc_err_cm_mean"],
                                                             "worst_mat": self.baseline["worst_mat"],
                                                             "worst_mat_err_cm": self.baseline["worst_mat_err_cm"],
                                                             "clean_val_loss_mean": self.baseline["clean_val_loss_mean"]}
        print(f"baseline score={self.baseline['clean_score_mean']:.4f} ± {self.baseline['clean_score_std']:.4f} "
              f"macro={self.baseline['macro_mean_err_cm']:.4f} plain={self.baseline['clean_loc_err_cm_mean']:.4f} "
              f"worst={self.baseline['worst_mat']}:{self.baseline['worst_mat_err_cm']:.4f} cm "
              f"clean_val={self.baseline['clean_val_loss_mean']:.6f} mixed={self.baseline['mixed_val_loss_mean']:.6f} "
              f"double_diag={self.baseline['double_diag_loc_err_cm_mean']:.4f} "
              f"elapsed={self.baseline['elapsed_s']:.1f}s", flush=True)

    # ---------- pool / simulation helpers ----------
    def _scene_meta_quick(self, sid):
        p = VF / sid / "meta.json"
        if not p.exists():
            return None
        m = json.loads(p.read_text(encoding="utf-8"))
        return {"scene_id": sid, "wall_material": m.get("wall", {}).get("material"),
                "wall_thickness_m": m.get("wall", {}).get("thickness_actual_m"),
                "n_targets": len(m.get("targets", [])), "split": m.get("split", "")}

    def _make_sim_candidates(self):
        rows = list(csv.DictReader(CONFIG_CSV.open(encoding="utf-8-sig")))
        unsim = []
        for r in rows:
            sid = r["scene_id"]
            if (VF / sid / "scene.npy").exists():
                continue
            if r["split"] != "train" or int(r["n_targets"]) != 1 or r["is_ood_wall"].lower() == "true":
                continue
            if sid in self.val_forbidden:
                continue
            unsim.append(r)
        # pick 6 covering different materials/thickness: one per material then next different thickness
        chosen = []
        used = set()
        for mat in ["gypsum", "plywood", "brick", "concrete"]:
            cands = [r for r in unsim if r["wall_material"] == mat and r["scene_id"] not in used]
            for r in cands[:2]:
                chosen.append({"scene_id": r["scene_id"], "wall_material": mat,
                               "wall_thickness_m": float(r["wall_thickness_m"]),
                               "n_targets": int(r["n_targets"]), "split": r["split"],
                               "wall_config": r.get("wall_config", "")})
                used.add(r["scene_id"])
                if len([c for c in chosen if c["wall_material"] == mat]) >= 2:
                    break
            if len(chosen) >= 6:
                break
        # ensure at least 4
        if len(chosen) < 4:
            for r in unsim:
                if r["scene_id"] not in used:
                    chosen.append({"scene_id": r["scene_id"], "wall_material": r["wall_material"],
                                   "wall_thickness_m": float(r["wall_thickness_m"]),
                                   "n_targets": int(r["n_targets"]), "split": r["split"],
                                   "wall_config": r.get("wall_config", "")})
                    used.add(r["scene_id"])
                    if len(chosen) >= 6: break
        return chosen[:6]

    def elapsed(self):
        return time.perf_counter() - self.t_start

    def time_left(self):
        return WALL_BUDGET_S - self.elapsed()

    def _get_entry(self, sid):
        if sid in self.entry_cache:
            return self.entry_cache[sid]
        e = _prepare_scene_entry("v1_full", VF, sid)
        self.entry_cache[sid] = e
        return e

    def _normalize_recipe(self, r):
        sc = [s for s in r.get("scene_ids", [])]
        mm = {k: int(r.get("mode_mix", DEFAULT_MODE_MIX).get(k, 0)) for k in ["clean", "mild", "severe"]}
        mm = {k: max(0, min(6, v)) for k, v in mm.items()}
        custom = _fallback_custom_validate(r.get("custom", [])) or []
        return {"scene_ids": sorted(sc), "mode_mix": mm, "custom": custom}

    def _unit_keys_for_recipe(self, recipe):
        keys = []
        for sid in recipe["scene_ids"]:
            e = self._get_entry(sid)
            if not e["targets"]:
                continue
            for mode in ["clean", "mild", "severe"]:
                cnt = int(recipe["mode_mix"].get(mode, 0))
                for k in range(cnt):
                    keys.append((sid, mode, "standard", k))
            for ci, c in enumerate(recipe["custom"]):
                spec_key = json.dumps(c, sort_keys=True)
                for k in range(int(c["count"])):
                    keys.append((sid, f"custom_{ci}", spec_key, k))
        return keys

    def _unit_sample(self, sid, mode, spec_key, k):
        key = (sid, mode, spec_key, k)
        if key in self.unit_cache:
            return self.unit_cache[key]
        if len(self.unit_cache) >= MAX_CACHE:
            raise RuntimeError(f"total sample cache limit {MAX_CACHE} exceeded")
        e = self._get_entry(sid)
        if not e["targets"]:
            return None
        scene_num = int(sid.split("_")[1])
        if mode in ("clean", "mild", "severe"):
            seed = 50000 + scene_num * 1000 + {"clean": 0, "mild": 100, "severe": 300}[mode] + k
            scene_p = _apply_perturb(e["arr"], e["meta"], mode, seed)
            sample_mode = mode
        else:
            spec = json.loads(spec_key)
            seed = 60000 + scene_num * 1000 + (zlib.crc32(spec_key.encode()) % 900) + k
            ref = float(np.sqrt(np.mean(e["arr"].astype(np.float64) ** 2)))
            sigma = ref / (10.0 ** (float(spec["noise_snr_db"]) / 20.0))
            args = SimpleNamespace(time_jitter_ns=float(spec["jitter_ps"]) / 1000.0,
                                   gain_jitter=float(spec["gain_jitter"]),
                                   dropout=float(spec["dropout"]),
                                   noise_snr_db=float(spec["noise_snr_db"]))
            scene_p = _perturb(e["arr"], np.random.default_rng(seed), args, float(e["meta"]["data"]["dt_s"]), sigma)
            sample_mode = mode
        resid = _residual(scene_p)
        feat = _trace_features(scene_p, resid)
        J = _compute_J(resid, e["meta"], X2, Y2).astype(np.float16)
        Xg, Yg = np.meshgrid(X2, Y2, indexing="ij")
        G = np.zeros_like(Xg, dtype=np.float32); loc = np.zeros_like(Xg, dtype=bool)
        for tx, ty in e["targets"]:
            G += np.exp(-((Xg - tx) ** 2 + (Yg - ty) ** 2) / (2 * 0.08 ** 2)).astype(np.float32)
            loc |= (np.abs(Xg - tx) <= 0.40) & (np.abs(Yg - ty) <= 0.40)
        s = {"entry": e, "mode": sample_mode, "seed": seed, "features": feat, "J": J,
             "G": G.reshape(-1), "loc": loc.reshape(-1),
             "x_grid": Xg.reshape(-1).astype(np.float32), "y_grid": Yg.reshape(-1).astype(np.float32)}
        self.unit_cache[key] = s
        return s

    def build_samples(self, recipe):
        h, canon = _recipe_key(recipe)
        if h in self.recipe_cache:
            return self.recipe_cache[h]
        keys = self._unit_keys_for_recipe(recipe)
        if len(keys) > MAX_CACHE:
            raise RuntimeError(f"recipe has {len(keys)} samples > {MAX_CACHE}")
        samples = []
        for sid, mode, spec_key, k in keys:
            s = self._unit_sample(sid, mode, spec_key, k)
            if s is not None:
                samples.append(s)
        self.recipe_cache[h] = samples
        return samples

    # ---------- evaluation ----------
    def run_trial_eval(self, recipe, hpo, tag, source):
        h, canon = _recipe_key(recipe)
        samples = self.build_samples(recipe)
        if not samples:
            raise RuntimeError("recipe yields zero training samples (no target scenes)")
        outs = []
        for seed in SEEDS:
            o = _train_seed_diag_v6(hpo, samples, self.val_all, self.val_clean,
                                    self.val_all_loc, self.val_clean_loc, self.val_double_loc, self.device, seed)
            with (self.logs_dir / f"{tag}_seed{seed}.csv").open("w", newline="", encoding="utf-8-sig") as f:
                wr = csv.DictWriter(f, fieldnames=["epoch", "train_loss", "clean_val_loss", "clean_loc_err_cm",
                                                   "clean_macro_mean_cm", "clean_score", "worst_mat_err_cm"])
                wr.writeheader(); wr.writerows(o["log"])
            o.pop("log", None)
            outs.append(o)
        scores = [o["score"] for o in outs]
        macro_errs = [o["macro_mean_err_cm"] for o in outs]
        plain_errs = [o["clean_loc_err_cm"] for o in outs]
        clean_vals = [o["clean_val_loss"] for o in outs]
        mixed_vals = [o["mixed_val_loss"] for o in outs]
        mat_err_mean = {}
        for m in MATERIALS:
            mv = [o["clean_mat_err_cm"][m] for o in outs if o["clean_mat_err_cm"].get(m) is not None and np.isfinite(o["clean_mat_err_cm"].get(m, np.nan))]
            mat_err_mean[m] = float(np.mean(mv)) if mv else None
        valid_mat = {m: v for m, v in mat_err_mean.items() if v is not None}
        worst_mat = max(valid_mat, key=valid_mat.get) if valid_mat else None
        worst_val = float(valid_mat[worst_mat]) if worst_mat else float("inf")
        mode_avg = {m: float(np.mean([o["mode_val_loss"][m] for o in outs])) for m in ["clean", "mild", "severe"]}
        mode_loc = {m: float(np.mean([o["mode_loc_err_cm"][m] for o in outs if o["mode_loc_err_cm"].get(m) is not None]))
                    for m in ["clean", "mild", "severe"]}
        comp_clean = _avg_dict_list([o["components_clean"] for o in outs])
        comp_mixed = _avg_dict_list([o["components_mixed"] for o in outs])
        wall_avg = {mat: float(np.mean([o["group_wall_material"][mat] for o in outs])) for mat in outs[0]["group_wall_material"]}
        nt_avg = {k: float(np.mean([o["group_n_targets"][k] for o in outs])) for k in outs[0]["group_n_targets"]}
        wall_loc = {mat: float(np.mean([o["group_wall_material_loc_err_cm"][mat] for o in outs if o["group_wall_material_loc_err_cm"].get(mat) is not None]))
                    for mat in outs[0]["group_wall_material_loc_err_cm"]}
        nt_loc = {k: float(np.mean([o["group_n_targets_loc_err_cm"][k] for o in outs if o["group_n_targets_loc_err_cm"].get(k) is not None]))
                  for k in outs[0]["group_n_targets_loc_err_cm"]}
        per_scene = {sid: float(np.mean([o["per_scene_clean_val_loss"][sid] for o in outs])) for sid in outs[0]["per_scene_clean_val_loss"]}
        per_scene_loc = {sid: float(np.mean([o["per_scene_clean_loc_err_cm"][sid] for o in outs])) for sid in outs[0]["per_scene_clean_loc_err_cm"]}
        train_best = float(np.mean([o["train_loss_best"] for o in outs]))
        # double-target diagnostics: recorded only, never part of score/selection
        dd_seeds = [o["double_diag_loc_err_cm"] for o in outs]
        dd_scene_seeds = [o["double_diag_per_scene_cm"] for o in outs]
        dd_scenes = sorted({k for d in dd_scene_seeds for k in d})
        dd_per_scene = {}
        for sid in dd_scenes:
            vals = [d[sid] for d in dd_scene_seeds if d.get(sid) is not None]
            dd_per_scene[sid] = float(np.mean(vals)) if vals else None
        dd_mat = {}
        for side in outs:
            for m, v in side["double_diag_per_material_cm"].items():
                dd_mat.setdefault(m, []).append(v)
        dd_per_mat = {m: float(np.mean([x for x in vs if x is not None])) if any(x is not None for x in vs) else None for m, vs in dd_mat.items()}
        res = {
            "recipe_hash": h, "recipe": json.loads(json.dumps(recipe)), "source": source,
            "clean_score_mean": float(np.mean(scores)),
            "clean_score_std": float(np.std(scores, ddof=1)),
            "score_seed1": scores[0], "score_seed2": scores[1],
            "macro_mean_err_cm": float(np.mean(macro_errs)),
            "macro_mean_err_cm_std": float(np.std(macro_errs, ddof=1)),
            "macro_seed1": macro_errs[0], "macro_seed2": macro_errs[1],
            "clean_loc_err_cm_mean": float(np.mean(plain_errs)),
            "clean_loc_err_cm_std": float(np.std(plain_errs, ddof=1)),
            "clean_loc_seed1": plain_errs[0], "clean_loc_seed2": plain_errs[1],
            "clean_mat_err_cm": mat_err_mean,
            "clean_mat_err_seed1": outs[0]["clean_mat_err_cm"],
            "clean_mat_err_seed2": outs[1]["clean_mat_err_cm"],
            "worst_mat": worst_mat, "worst_mat_err_cm": worst_val,
            "worst_mat_seed1": outs[0]["worst_mat"], "worst_mat_seed2": outs[1]["worst_mat"],
            "worst_mat_err_seed1": outs[0]["worst_mat_err_cm"], "worst_mat_err_seed2": outs[1]["worst_mat_err_cm"],
            "double_diag_loc_err_cm_mean": float(np.mean([x for x in dd_seeds if np.isfinite(x)])) if any(np.isfinite(x) for x in dd_seeds) else None,
            "double_diag_loc_err_cm_seeds": dd_seeds,
            "double_diag_per_scene_cm": dd_per_scene,
            "double_diag_per_material_cm": dd_per_mat,
            "clean_val_loss_mean": float(np.mean(clean_vals)),
            "clean_val_loss_std": float(np.std(clean_vals, ddof=1)),
            "clean_seed1": clean_vals[0], "clean_seed2": clean_vals[1],
            "mixed_val_loss_mean": float(np.mean(mixed_vals)),
            "train_loss_mean": train_best,
            "train_val_gap": float(train_best - np.mean(clean_vals)),
            "best_epoch_seed1": outs[0]["best_epoch"], "best_epoch_seed2": outs[1]["best_epoch"],
            "mode_val_loss": mode_avg, "mode_loc_err_cm": mode_loc,
            "components_clean": comp_clean, "components_mixed": comp_mixed,
            "group_wall_material": wall_avg, "group_wall_material_loc_err_cm": wall_loc,
            "group_n_targets": nt_avg, "group_n_targets_loc_err_cm": nt_loc,
            "per_scene_clean_val_loss": per_scene, "per_scene_clean_loc_err_cm": per_scene_loc,
            "n_samples": len(samples), "elapsed_s": float(sum([o["elapsed_s"] for o in outs])),
            "seed_elapsed_s": [outs[0]["elapsed_s"], outs[1]["elapsed_s"]],
            "model_states": [o["model"].state_dict() for o in outs],
        }
        for o in outs:
            del o["model"]
        return res

    # ---------- simulation ----------
    def simulate_scene(self, sid):
        if self.sim_used >= self.max_sim:
            return {"ok": False, "error": "max_simulate reached"}
        if sid not in [c["scene_id"] for c in self.sim_candidates]:
            return {"ok": False, "error": f"scene {sid} not in sim_candidates"}
        if self.time_left() < 900:
            return {"ok": False, "error": f"wall-clock budget left {self.time_left():.0f}s < 900s; refuse SIMULATE_SCENE"}
        self.sim_used += 1
        self.sim_logs.mkdir(exist_ok=True)
        t0 = time.perf_counter()
        logf = self.sim_logs / f"{sid}_simulate.log"
        with logf.open("w", encoding="utf-8") as lf:
            try:
                cmd = [sys.executable, str(PROJECT_ROOT / "scripts" / "run_sims.py"), "--data-dir", str(VF),
                       "--scenes", sid, "--workers", "1", "--omp-threads", "2", "--skip-existing", "--no-keep-h5"]
                lf.write("CMD: " + " ".join(cmd) + "\n"); lf.flush()
                p = subprocess.run(cmd, cwd=str(PROJECT_ROOT), stdout=lf, stderr=subprocess.STDOUT, timeout=720)
                lf.write(f"\nrun_sims returncode={p.returncode}\n"); lf.flush()
                if p.returncode != 0:
                    return {"ok": False, "error": f"run_sims failed rc={p.returncode}", "scene_id": sid,
                            "elapsed_s": round(time.perf_counter() - t0, 1), "log": str(logf)}
                for script in ["relabel.py", "check_dataset.py"]:
                    cmd2 = [sys.executable, str(PROJECT_ROOT / "scripts" / script), "--data-dir", str(VF), "--scenes", sid]
                    lf.write("\nCMD: " + " ".join(cmd2) + "\n"); lf.flush()
                    p2 = subprocess.run(cmd2, cwd=str(PROJECT_ROOT), stdout=lf, stderr=subprocess.STDOUT, timeout=120)
                    lf.write(f"{script} returncode={p2.returncode}\n"); lf.flush()
                    if p2.returncode != 0:
                        return {"ok": False, "error": f"{script} failed rc={p2.returncode}", "scene_id": sid,
                                "elapsed_s": round(time.perf_counter() - t0, 1), "log": str(logf)}
            except subprocess.TimeoutExpired:
                return {"ok": False, "error": "simulation timeout (>720s)", "scene_id": sid,
                        "elapsed_s": round(time.perf_counter() - t0, 1), "log": str(logf)}
            except Exception as e:
                return {"ok": False, "error": f"{type(e).__name__}: {e}", "scene_id": sid,
                        "elapsed_s": round(time.perf_counter() - t0, 1), "log": str(logf)}
        if not (VF / sid / "scene.npy").exists() or not (VF / sid / "meta.json").exists():
            return {"ok": False, "error": "scene files missing after simulation", "scene_id": sid,
                    "elapsed_s": round(time.perf_counter() - t0, 1), "log": str(logf)}
        # verify meta
        m = json.loads((VF / sid / "meta.json").read_text(encoding="utf-8"))
        if m.get("split") != "train" or len(m.get("targets", [])) != 1:
            return {"ok": False, "error": f"unexpected simulated meta split/targets", "scene_id": sid,
                    "elapsed_s": round(time.perf_counter() - t0, 1), "log": str(logf)}
        if sid not in self.pool:
            self.pool.append(sid)
            self.pool_meta[sid] = self._scene_meta_quick(sid)
        return {"ok": True, "scene_id": sid, "shape": m["data"]["shape"], "split": m["split"],
                "n_targets": len(m["targets"]), "elapsed_s": round(time.perf_counter() - t0, 1),
                "log": str(logf), "added_to_pool": True}

    # ---------- actions ----------
    def _action_result(self, action, args, ok, payload=None, error=None):
        rec = {"action_id": self.actions_used, "action": action, "args": args, "ok": bool(ok),
               "error": error, "elapsed_s": round(self.elapsed(), 1), "payload": payload or {}}
        return rec

    def execute(self, action, args, count_action=True):
        if count_action:
            self.actions_used += 1
        setup_actions = ("SELECT_DATA", "AUGMENT", "SET_HPO")
        try:
            if action == "SELECT_DATA":
                res = self._do_select_data(args)
            elif action == "AUGMENT":
                res = self._do_augment(args)
            elif action == "SET_HPO":
                res = self._do_set_hpo(args)
            elif action == "TRAIN_EVAL":
                res = self._do_train_eval(args)
            elif action == "DIAGNOSE":
                res = self._do_diagnose(args)
            elif action == "SIMULATE_SCENE":
                res = self._do_simulate(args)
            elif action == "STOP":
                self.stop_reason = "llm_stop"
                res = self._action_result(action, args, True, {"stop": True, "reason": args.get("reason", "")})
            else:
                res = self._action_result(action, args, False, error=f"unknown action {action}")
            if res.get("ok"):
                if action in setup_actions:
                    self.setup_streak += 1
                    res.setdefault("payload", {})["next"] = "setup only; call TRAIN_EVAL to evaluate this recipe + HPO"
                    res["payload"]["setup_streak"] = self.setup_streak
                elif action == "TRAIN_EVAL":
                    self.setup_streak = 0
            return res
        except Exception as e:
            return self._action_result(action, args, False, error=f"{type(e).__name__}: {e}")

    def _cache_info(self, recipe=None):
        recipe = recipe or self.recipe
        keys = set(self._unit_keys_for_recipe(recipe))
        cached = set(self.unit_cache)
        new_keys = keys - cached
        used = len(cached); remaining = max(0, MAX_CACHE - used)
        return {"cache_used": used, "cache_remaining": remaining,
                "max_new_now": min(MAX_NEW_PER_ACTION, remaining),
                "current_recipe_samples": len(keys),
                "current_recipe_new_samples": len(new_keys)}

    def _material_counts(self, ids):
        counts = {m: 0 for m in MATERIALS}
        for s in ids:
            meta = self.pool_meta.get(s) or self._scene_meta_quick(s)
            if meta and meta.get("wall_material") in counts:
                counts[meta["wall_material"]] += 1
        return counts

    def _check_material_coverage(self, ids):
        counts = self._material_counts(ids)
        selected = [m for m in MATERIALS if counts.get(m, 0) > 0]
        msgs = []
        if len(selected) < 3:
            msgs.append(f"仅覆盖 {len(selected)} 种墙材（{selected}），至少需要 3 种")
        for m in selected:
            if counts[m] < 4:
                msgs.append(f"{m} 只有 {counts[m]} 个场景，每种已选墙材至少需要 4 个")
        if msgs:
            return False, counts, ("SELECT_DATA 墙材覆盖不合格：" + "; ".join(msgs)
                                   + f"；当前各类场景数={counts}，要求≥3种墙材且每种≥4场景；"
                                     "当前可用 train 场景分布见 pool_summary")
        return True, counts, None

    def _do_select_data(self, args):
        if self.time_left() < 300:
            return self._action_result("SELECT_DATA", args, False, error="wall-clock budget low")
        ids = None
        if "scene_ids" in args and isinstance(args["scene_ids"], list):
            ids = [str(s) for s in args["scene_ids"]]
            bad = [s for s in ids if s not in self.pool]
            forb = [s for s in ids if s in self.val_forbidden]
            if bad:
                return self._action_result("SELECT_DATA", args, False, error=f"unknown scene_ids {bad[:5]}")
            if forb:
                return self._action_result("SELECT_DATA", args, False, error=f"val scenes forbidden: {forb}")
        elif "scene_filter" in args and isinstance(args["scene_filter"], dict):
            f = args["scene_filter"]; ids = []
            for s in self.pool:
                m = self.pool_meta.get(s)
                if not m:
                    continue
                if "wall_material" in f and m["wall_material"] != f["wall_material"]:
                    continue
                if "wall_thickness_m" in f:
                    try:
                        if abs(float(m["wall_thickness_m"]) - float(f["wall_thickness_m"])) > 0.01:
                            continue
                    except Exception:
                        continue
                if "n_targets" in f and int(m["n_targets"]) != int(f["n_targets"]):
                    continue
                ids.append(s)
            try:
                ms = int(f.get("max_scenes", len(ids)))
                ids = ids[:max(1, ms)]
            except Exception:
                pass
        else:
            return self._action_result("SELECT_DATA", args, False, error="need scene_filter or scene_ids")
        if not ids:
            return self._action_result("SELECT_DATA", args, False, error="selection empty")
        if any(s in self.val_forbidden for s in ids):
            return self._action_result("SELECT_DATA", args, False, error="val scenes forbidden")
        ok_cov, counts, cov_err = self._check_material_coverage(ids)
        if not ok_cov:
            return self._action_result("SELECT_DATA", args, False, error=cov_err)
        new_recipe = self._normalize_recipe({**self.recipe, "scene_ids": ids})
        old_hash, _ = _recipe_key(self.recipe)
        new_hash, _ = _recipe_key(new_recipe)
        if new_hash == old_hash:
            self.duplicate_rejections += 1
            return self._action_result("SELECT_DATA", args, False,
                error="重复配方：与当前配方完全相同（配方未变化），请更换场景选择/模式配比后再试")
        if new_hash in self.recipe_hashes_seen:
            self.duplicate_rejections += 1
            return self._action_result("SELECT_DATA", args, False,
                error=f"重复配方：该配方（hash {new_hash}）此前已使用/评估过，请换新的场景选择/模式配比")
        old_keys = set(self._unit_keys_for_recipe(self.recipe))
        new_keys = set(self._unit_keys_for_recipe(new_recipe))
        new_units = len(new_keys - old_keys)
        if new_units > MAX_NEW_PER_ACTION:
            ci = self._cache_info()
            return self._action_result("SELECT_DATA", args, False,
                error=(f"new samples {new_units} > 单次上限 {MAX_NEW_PER_ACTION}; remaining cache={ci['cache_remaining']}, "
                       f"max_new_now={ci['max_new_now']}; 建议减少场景数或降低 mode_mix/custom count，或分多次扩增"))
        if len(set(self.unit_cache) | new_keys) > MAX_CACHE:
            ci = self._cache_info()
            return self._action_result("SELECT_DATA", args, False,
                error=(f"total sample cache {len(set(self.unit_cache))}+{new_units} > {MAX_CACHE}; "
                       f"remaining={ci['cache_remaining']}, max_new_now={ci['max_new_now']}; "
                       "建议减少场景数/样本配方，或改用已缓存/筛选得到的子集"))
        if not any(self._get_entry(s)["targets"] for s in ids):
            return self._action_result("SELECT_DATA", args, False, error="selected scenes contain no targets")
        self.recipe = new_recipe
        h, _ = _recipe_key(self.recipe)
        self.recipe_hashes_seen.add(h)
        if self.simulated_scene_pending and self.simulated_scene_id in ids:
            self.simulated_scene_pending = False
        ci = self._cache_info()
        return self._action_result("SELECT_DATA", args, True, {
            "recipe_hash": h, "n_scenes": len(ids), "scenes": ids,
            "wall_material_counts": counts, "new_samples": new_units,
            "cache_used": ci["cache_used"], "cache_remaining": ci["cache_remaining"],
            "max_new_now": ci["max_new_now"], "current_recipe_samples": ci["current_recipe_samples"],
            "contains_simulated_scene": any(s == self.simulated_scene_id for s in ids),
            "simulated_scene_pending": self.simulated_scene_pending,
            "message": "data selection updated; coverage ok (>=3 materials, >=4 per selected material)"})

    def _do_augment(self, args):
        if self.time_left() < 300:
            return self._action_result("AUGMENT", args, False, error="wall-clock budget low")
        mm = dict(self.recipe["mode_mix"])
        if "mode_mix" in args and isinstance(args["mode_mix"], dict):
            for k in ["clean", "mild", "severe"]:
                if k in args["mode_mix"]:
                    try:
                        mm[k] = int(args["mode_mix"][k])
                    except Exception:
                        return self._action_result("AUGMENT", args, False, error=f"bad mode_mix {k}")
        custom = args.get("custom", self.recipe["custom"])
        custom = _fallback_custom_validate(custom)
        if custom is None:
            return self._action_result("AUGMENT", args, False, error="invalid custom perturbation list")
        new_recipe = self._normalize_recipe({**self.recipe, "mode_mix": mm, "custom": custom})
        old_hash, _ = _recipe_key(self.recipe)
        new_hash, _ = _recipe_key(new_recipe)
        if new_hash == old_hash:
            self.duplicate_rejections += 1
            return self._action_result("AUGMENT", args, False,
                error="重复配方：与当前配方完全相同（配方未变化），请更换 mode_mix/custom 后再试或改用 SELECT_DATA/SET_HPO/TRAIN_EVAL")
        if new_hash in self.recipe_hashes_seen:
            self.duplicate_rejections += 1
            return self._action_result("AUGMENT", args, False,
                error=f"重复配方：该配方（hash {new_hash}）此前已使用/评估过，请换新的 mode_mix/custom 配方")
        old_keys = set(self._unit_keys_for_recipe(self.recipe))
        new_keys = set(self._unit_keys_for_recipe(new_recipe))
        new_units = len(new_keys - old_keys)
        if new_units > MAX_NEW_PER_ACTION:
            ci = self._cache_info()
            return self._action_result("AUGMENT", args, False,
                error=(f"new samples {new_units} > 单次上限 {MAX_NEW_PER_ACTION}; remaining cache={ci['cache_remaining']}, "
                       f"max_new_now={ci['max_new_now']}; 建议降低 mode_mix 或 custom count（例如 count≤{max(1, int(MAX_NEW_PER_ACTION / 32))}）"))
        if len(set(self.unit_cache) | new_keys) > MAX_CACHE:
            ci = self._cache_info()
            return self._action_result("AUGMENT", args, False,
                error=(f"total sample cache {len(set(self.unit_cache))}+{new_units} > {MAX_CACHE}; "
                       f"remaining={ci['cache_remaining']}, max_new_now={ci['max_new_now']}; "
                       "建议减少 mode_mix/custom count"))
        if not new_keys:
            return self._action_result("AUGMENT", args, False, error="recipe yields zero samples")
        self.recipe = new_recipe
        h, _ = _recipe_key(self.recipe)
        self.recipe_hashes_seen.add(h)
        ci = self._cache_info()
        return self._action_result("AUGMENT", args, True, {
            "recipe_hash": h, "mode_mix": self.recipe["mode_mix"], "custom": self.recipe["custom"],
            "wall_material_counts": self._material_counts(self.recipe["scene_ids"]),
            "n_scenes": len(self.recipe["scene_ids"]), "n_samples": ci["current_recipe_samples"],
            "new_samples": new_units, "cache_used": ci["cache_used"],
            "cache_remaining": ci["cache_remaining"], "max_new_now": ci["max_new_now"]})

    def _do_set_hpo(self, args):
        cfg = _sanitize_hpo(args.get("config"))
        if cfg is None:
            return self._action_result("SET_HPO", args, False, error="invalid HPO config")
        h, _ = _recipe_key(self.recipe)
        key = _cfg_key(cfg)
        if cfg == self.hpo:
            return self._action_result("SET_HPO", args, False,
                                       error="重复配置：与当前 HPO 相同，请换新 HPO 或改用数据动作 SELECT_DATA/AUGMENT/SIMULATE_SCENE")
        if (h, key) in self.seen_set_hpos or (h, key) in self.tried_combos:
            return self._action_result("SET_HPO", args, False,
                                       error="重复配置：该数据配方+HPO 已设置/评估过，请换新 HPO 或改用数据动作 SELECT_DATA/AUGMENT/SIMULATE_SCENE")
        self.hpo = cfg
        self.seen_set_hpos.add((h, key))
        return self._action_result("SET_HPO", args, True, {"hpo": cfg,
                                   "data_hash": h, "note": "config set; call TRAIN_EVAL to evaluate"})

    def _do_train_eval(self, args):
        if self.trials_used >= self.max_trials:
            return self._action_result("TRAIN_EVAL", args, False, error="max_train_trials reached")
        if self.time_left() < 300:
            return self._action_result("TRAIN_EVAL", args, False, error=f"wall-clock time left {self.time_left():.0f}s too low")
        h, _ = _recipe_key(self.recipe)
        ck = _cfg_key(self.hpo)
        if (h, ck) in self.tried_combos or (self.last_trial is not None and self.last_trial["recipe_hash"] == h and _cfg_key(self.last_trial["hpo"]) == ck):
            self.duplicate_rejections += 1
            return self._action_result("TRAIN_EVAL", args, False,
                                       error="重复配置：(数据配方+HPO) 组合已评估过；请换新 HPO 或改用数据动作 SELECT_DATA/AUGMENT/SIMULATE_SCENE")
        new_keys = set(self._unit_keys_for_recipe(self.recipe)) - set(self.unit_cache)
        if len(new_keys) > MAX_NEW_PER_ACTION:
            ci = self._cache_info()
            return self._action_result("TRAIN_EVAL", args, False,
                error=(f"trial needs {len(new_keys)} new samples (>单次上限 {MAX_NEW_PER_ACTION}); "
                       f"remaining={ci['cache_remaining']}, max_new_now={ci['max_new_now']}; adjust recipe"))
        if len(set(self.unit_cache) | new_keys) > MAX_CACHE:
            ci = self._cache_info()
            return self._action_result("TRAIN_EVAL", args, False,
                error=(f"sample cache would be {len(set(self.unit_cache))}+{len(new_keys)} > {MAX_CACHE}; "
                       f"remaining={ci['cache_remaining']}, max_new_now={ci['max_new_now']}; adjust recipe"))
        self.trials_used += 1
        trial_id = self.trials_used
        res = self.run_trial_eval(self.recipe, self.hpo, tag=f"trial_{trial_id:02d}", source="llm")
        res.pop("model_states", None)
        res["trial"] = trial_id; res["hpo"] = dict(self.hpo); res["source"] = "llm"
        res["wall_elapsed_s"] = round(self.elapsed(), 1)
        is_best = self.best is None or res["clean_score_mean"] < self.best["clean_score_mean"] - 1e-12
        res["keep"] = bool(is_best)
        if is_best:
            self.best = res; self.no_improve = 0
        else:
            self.no_improve += 1
        self.tried_combos.add((h, ck))
        self.seen_set_hpos.add((h, ck))
        self.recipes_seen[h] = {"recipe": json.loads(json.dumps(self.recipe)), "trial": trial_id,
                                "clean_score_mean": res["clean_score_mean"],
                                "macro_mean_err_cm": res["macro_mean_err_cm"],
                                "clean_loc_err_cm_mean": res["clean_loc_err_cm_mean"],
                                "worst_mat": res["worst_mat"], "worst_mat_err_cm": res["worst_mat_err_cm"],
                                "clean_val_loss_mean": res["clean_val_loss_mean"]}
        self.trials.append(res); self.last_trial = res; self.last_diag = None; self.last_diag_trial_id = None
        self.memory.append({"trial": trial_id, "data_hash": h, "n_scenes": len(self.recipe["scene_ids"]),
                            "wall_material_counts": self._material_counts(self.recipe["scene_ids"]),
                            "mode_mix": self.recipe["mode_mix"], "custom": self.recipe["custom"],
                            "hpo": dict(self.hpo),
                            "clean_score": res["clean_score_mean"],
                            "macro_mean_err_cm": res["macro_mean_err_cm"],
                            "clean_loc_err_cm": res["clean_loc_err_cm_mean"],
                            "clean_loc_std": res["clean_loc_err_cm_std"],
                            "worst_mat": res["worst_mat"], "worst_mat_err_cm": res["worst_mat_err_cm"],
                            "clean_val_loss": res["clean_val_loss_mean"],
                            "mixed_val_loss": res["mixed_val_loss_mean"],
                            "keep": res["keep"]})
        payload = {k: v for k, v in res.items() if k not in ("recipe",)}
        payload["recipe_hash"] = h
        return self._action_result("TRAIN_EVAL", args, True, payload)

    def _do_diagnose(self, args):
        if self.last_trial is None:
            return self._action_result("DIAGNOSE", args, False, error="no TRAIN_EVAL yet")
        t = self.last_trial
        if self.last_diag_trial_id == t["trial"]:
            return self._action_result("DIAGNOSE", args, False,
                                       error="already diagnosed this trial; choose SELECT_DATA/AUGMENT/SET_HPO/TRAIN_EVAL/SIMULATE_SCENE/STOP")
        payload = {
            "trial": t["trial"],
            "primary_metric": "score = macro_mean_err + 0.3*max_material_err (cm, lower is better) on 12 clean single-target val scenes",
            "clean_score_mean": t["clean_score_mean"], "clean_score_std": t["clean_score_std"],
            "macro_mean_err_cm": t["macro_mean_err_cm"], "macro_mean_err_cm_std": t["macro_mean_err_cm_std"],
            "clean_loc_err_cm_mean": t["clean_loc_err_cm_mean"], "clean_loc_err_cm_std": t["clean_loc_err_cm_std"],
            "clean_mat_err_cm": t["clean_mat_err_cm"], "worst_mat": t["worst_mat"],
            "worst_mat_err_cm": t["worst_mat_err_cm"],
            "clean_val_loss_mean": t["clean_val_loss_mean"], "clean_val_loss_std": t["clean_val_loss_std"],
            "mixed_val_loss_mean": t["mixed_val_loss_mean"],
            "train_loss_mean": t["train_loss_mean"], "train_val_gap": t["train_val_gap"],
            "best_epoch": [t["best_epoch_seed1"], t["best_epoch_seed2"]],
            "components_clean": t["components_clean"], "components_mixed": t["components_mixed"],
            "mode_val_loss": t["mode_val_loss"], "mode_loc_err_cm": t["mode_loc_err_cm"],
            "group_wall_material_loc_err_cm": t["group_wall_material_loc_err_cm"],
            "group_n_targets_loc_err_cm": t["group_n_targets_loc_err_cm"],
            "group_wall_material_val_loss": t["group_wall_material"],
            "group_n_targets_val_loss": t["group_n_targets"],
            "per_scene_clean_loc_err_cm": t["per_scene_clean_loc_err_cm"],
            "per_scene_clean_val_loss": t["per_scene_clean_val_loss"],
            "config_history": [{"trial": x["trial"], "hpo": x["hpo"], "data_hash": x["recipe_hash"],
                                "clean_score_mean": x["clean_score_mean"],
                                "clean_loc_err_cm_mean": x["clean_loc_err_cm_mean"],
                                "worst_mat": x["worst_mat"], "keep": x["keep"]}
                               for x in self.trials],
            "data_recipe_summary": {"hash": t["recipe_hash"], "n_scenes": len(t["recipe"]["scene_ids"]),
                                    "wall_material_counts": self._material_counts(t["recipe"]["scene_ids"]),
                                    "mode_mix": t["recipe"]["mode_mix"], "custom": t["recipe"]["custom"],
                                    "n_samples": t["n_samples"]},
            "interpretation_hint": "Primary=score macro_mean+0.3*worst-material on 12 single-target clean val scenes (lower better). Check clean_mat_err_cm and worst_mat; fix weak material via SELECT_DATA (>=3 materials, >=4 scenes/material) or AUGMENT. Double-target scenes are only diagnostic and never scored.",
        }
        self.last_diag = payload
        self.last_diag_trial_id = t["trial"]
        payload["already_diagnosed_current_trial"] = True
        payload["next_hint"] = "Diagnosis returned; change data/HPO or run next TRAIN_EVAL (do not call DIAGNOSE again for this trial)."
        return self._action_result("DIAGNOSE", args, True, payload)

    def _do_simulate(self, args):
        sid = str(args.get("scene_id", ""))
        res = self.simulate_scene(sid)
        if not res.get("ok"):
            return self._action_result("SIMULATE_SCENE", args, False, error=res.get("error"), payload=res)
        self.simulated_scene_id = sid
        added = False; pending = False
        new_units = 0; coverage_ok = None; coverage_note = None
        new_hash = None; counts = self._material_counts(self.recipe["scene_ids"])
        if sid not in self.recipe["scene_ids"]:
            cand_recipe = self._normalize_recipe({**self.recipe, "scene_ids": list(self.recipe["scene_ids"]) + [sid]})
            ok_cov, counts, cov_err = self._check_material_coverage(cand_recipe["scene_ids"])
            coverage_ok = bool(ok_cov); coverage_note = cov_err
            old_keys = set(self._unit_keys_for_recipe(self.recipe))
            new_keys = set(self._unit_keys_for_recipe(cand_recipe))
            new_units = len(new_keys - old_keys)
            total_after = len(set(self.unit_cache) | new_keys)
            nh, _ = _recipe_key(cand_recipe)
            can_add = (ok_cov and new_units > 0 and new_units <= MAX_NEW_PER_ACTION
                       and total_after <= MAX_CACHE and nh not in self.recipe_hashes_seen)
            if can_add:
                self.recipe = cand_recipe
                self.recipe_hashes_seen.add(nh)
                added = True; self.auto_added_sim_scene = True
                new_hash = nh
                coverage_note = None
            else:
                pending = True
                if not ok_cov:
                    coverage_note = cov_err
                elif new_units > MAX_NEW_PER_ACTION:
                    coverage_note = f"单次新增样本 {new_units} > {MAX_NEW_PER_ACTION}"
                elif total_after > MAX_CACHE:
                    coverage_note = f"总缓存 {total_after} > {MAX_CACHE}"
                elif nh in self.recipe_hashes_seen:
                    coverage_note = f"新配方 hash {nh} 已存在"
                else:
                    coverage_note = "新配方无新增样本或无效"
        else:
            added = True
        self.simulated_scene_pending = pending
        ci = self._cache_info()
        if added:
            note = ("simulated scene automatically added to current recipe; call TRAIN_EVAL to evaluate this recipe + HPO "
                    "(or adjust data first)")
            nxt = "auto-added to current recipe; call TRAIN_EVAL to evaluate this recipe + HPO"
        else:
            note = ("simulated scene added to pool but NOT auto-added to current recipe; it is pending. "
                    "Next you MUST use SELECT_DATA including scene_id to add it (coverage >=3 materials and >=4 scenes/material required).")
            nxt = "pending: use SELECT_DATA including this scene_id (respect coverage/cache limits)"
        payload = {"scene_id": sid, "elapsed_s": res["elapsed_s"], "shape": res["shape"],
                   "n_targets": res["n_targets"], "added_to_pool": True,
                   "simulated_scene_id": sid,
                   "auto_added_sim_scene": bool(added),
                   "added_to_current_recipe": bool(added),
                   "simulated_scene_pending": bool(pending),
                   "contains_simulated_scene": any(s == sid for s in self.recipe["scene_ids"]),
                   "recipe_hash": _recipe_key(self.recipe)[0],
                   "n_scenes": len(self.recipe["scene_ids"]),
                   "n_samples": ci["current_recipe_samples"],
                   "new_samples": new_units,
                   "wall_material_counts": counts,
                   "coverage_ok": coverage_ok, "coverage_note": coverage_note,
                   "cache_used": ci["cache_used"], "cache_remaining": ci["cache_remaining"],
                   "max_new_now": ci["max_new_now"], "next": nxt, "note": note}
        return self._action_result("SIMULATE_SCENE", args, True, payload)

    # ---------- state for LLM ----------
    def state(self):
        pool_summary = {}
        for sid in self.pool:
            m = self.pool_meta.get(sid, {}) or {}
            key = f"{m.get('wall_material')}|{m.get('wall_thickness_m')}|n{m.get('n_targets')}"
            pool_summary[key] = pool_summary.get(key, 0) + 1
        rh, _ = _recipe_key(self.recipe)
        default_hash, _ = _recipe_key(self.default_recipe)
        sim_ids = {c["scene_id"] for c in self.sim_candidates}
        if self.simulated_scene_id:
            sim_ids.add(self.simulated_scene_id)
        ci = self._cache_info()
        wc = self._material_counts(self.recipe["scene_ids"])
        data_is_default = (rh == default_hash)
        sim_left_s = max(0.0, self.time_left() - 900.0)
        prompt_state = {
            "policy": "llm",
            "elapsed_s": round(self.elapsed(), 1), "time_left_s": round(self.time_left(), 1),
            "budgets": {"actions_left": self.max_actions - self.actions_used,
                        "trials_left": self.max_trials - self.trials_used,
                        "simulate_left": self.max_sim - self.sim_used},
            "objective": "MINIMIZE score = macro_mean_err + 0.3*max_material_err (cm) on 12 clean single-target val samples "
                         "(12 single-target val scenes, 4 materials x 3); mean over seeds [20261229,20261230]; lower is better. "
                         "Double-target 4 scenes are diagnostic only and never scored.",
            "baseline": {"clean_score_mean": round(self.baseline["clean_score_mean"], 4),
                         "macro_mean_err_cm": round(self.baseline["macro_mean_err_cm"], 4),
                         "clean_loc_err_cm_mean": round(self.baseline["clean_loc_err_cm_mean"], 4),
                         "worst_mat": self.baseline["worst_mat"],
                         "worst_mat_err_cm": round(self.baseline["worst_mat_err_cm"], 4),
                         "clean_mat_err_cm": {k: round(v, 4) if v is not None else None for k, v in self.baseline["clean_mat_err_cm"].items()},
                         "clean_val_loss_mean": round(self.baseline["clean_val_loss_mean"], 6),
                         "mixed_val_loss_mean": round(self.baseline["mixed_val_loss_mean"], 6),
                         "hpo": BASELINE_HPO,
                         "data": "default recipe: 44 train scenes, mode_mix 2/2/2, no custom (baseline data)"},
            "data_is_default": data_is_default,
            "simulated_scene_id": self.simulated_scene_id,
            "auto_added_sim_scene": bool(self.auto_added_sim_scene),
            "simulated_scene_pending": bool(self.simulated_scene_pending),
            "simulated_scene_in_current_recipe": (self.simulated_scene_id in self.recipe["scene_ids"]) if self.simulated_scene_id else False,
            "current_recipe": {"hash": rh, "n_scenes": len(self.recipe["scene_ids"]),
                               "n_samples": ci["current_recipe_samples"],
                               "wall_material_counts": wc,
                               "mode_mix": self.recipe["mode_mix"], "custom": self.recipe["custom"],
                               "contains_simulated_scene": any(s in sim_ids for s in self.recipe["scene_ids"])},
            "cache": {"cache_used": ci["cache_used"], "cache_remaining": ci["cache_remaining"],
                      "max_new_now": ci["max_new_now"], "max_new_per_action": MAX_NEW_PER_ACTION,
                      "max_cache": MAX_CACHE, "current_recipe_new_samples": ci["current_recipe_new_samples"]},
            "sim_available": (self.sim_used < self.max_sim and self.time_left() >= 900),
            "sim_seconds_left_before_15min_guard": round(sim_left_s, 1),
            "current_hpo": self.hpo,
            "search_space": SPACE,
            "pool_size": len(self.pool), "pool_summary": pool_summary,
            "sim_candidates": self.sim_candidates,
            "val_info": {"val_scenes_single_target": len(self.val_single_ids),
                         "val_scenes_double_target_diagnostic": len(self.val_double_ids),
                         "val_clean_samples": len(self.val_clean_loc),
                         "val_double_diag_samples": len(self.val_double_loc),
                         "note": "score uses 12 single-target clean val scenes only (3/material); 4 double-target scenes are diagnostic/reporting only, never scored or in train pool"},
            "memory": self.memory[-6:],
            "tried_combos": [{"data_hash": h, "hpo": json.loads(c)} for h, c in list(self.tried_combos)[-12:]],
            "best": ({"trial": self.best["trial"], "data_hash": self.best["recipe_hash"], "hpo": self.best["hpo"],
                      "clean_score_mean": round(self.best["clean_score_mean"], 4),
                      "clean_score_std": round(self.best["clean_score_std"], 4),
                      "macro_mean_err_cm": round(self.best["macro_mean_err_cm"], 4),
                      "clean_loc_err_cm_mean": round(self.best["clean_loc_err_cm_mean"], 4),
                      "worst_mat": self.best["worst_mat"],
                      "worst_mat_err_cm": round(self.best["worst_mat_err_cm"], 4),
                      "clean_val_loss_mean": round(self.best["clean_val_loss_mean"], 6)} if self.best else None),
            "last_action_result": self.last_action_info,
            "diagnosed_current_trial": (self.last_diag_trial_id is not None and self.last_trial is not None
                                        and self.last_diag_trial_id == self.last_trial["trial"]),
            "last_diagnosis": self.last_diag,
            "action_stats": {"counts": self.action_counts, "duplicate_rejections": self.duplicate_rejections,
                             "retries": self.retry_count, "fallbacks": self.fallback_count,
                             "data_actions_used": self.data_action_used},
            "soft_guidance": "Default data recipe (44 train scenes, mode 2/2/2) is baseline data; HPO-only changes rarely help much. "
                             "Strongly encouraged to try a data action (SELECT_DATA / AUGMENT / SIMULATE_SCENE) before TRAIN_EVAL. "
                             "SELECT_DATA must cover >=3 wall materials and >=4 scenes per selected material; keep all 4 materials if possible. "
                             "SIMULATE_SCENE success auto-adds the scene to the current recipe when cache/coverage allow; otherwise it is pending and must be added via SELECT_DATA.",
            "action_examples": {
                "SELECT_DATA": {"action": "SELECT_DATA", "scene_filter": {"max_scenes": 24}, "reason": "..."},
                "SELECT_DATA_scene_ids": {"action": "SELECT_DATA", "scene_ids": ["scene_0001", "scene_0005"], "reason": "..."},
                "AUGMENT": {"action": "AUGMENT", "mode_mix": {"clean": 2, "mild": 2, "severe": 2},
                            "custom": [{"noise_snr_db": 20, "jitter_ps": 50, "gain_jitter": 0.05, "dropout": 0.05, "count": 2}],
                            "reason": "..."},
                "SIMULATE_SCENE": {"action": "SIMULATE_SCENE", "scene_id": (self.sim_candidates[0]["scene_id"] if self.sim_candidates else "scene_0003"), "reason": "..."},
                "SET_HPO": {"action": "SET_HPO", "config": {"lr": 0.003, "d_model": 48, "n_layers": 2, "n_heads": 4, "d_ff": 256, "dropout": 0.1, "loss_w": 0.02, "epochs": 30}, "reason": "..."},
                "TRAIN_EVAL": {"action": "TRAIN_EVAL", "reason": "..."},
                "DIAGNOSE": {"action": "DIAGNOSE", "reason": "..."},
                "STOP": {"action": "STOP", "reason": "..."},
            },
            "rules": [
                "Return ONLY one strict action JSON with top-level fields, e.g. {\"action\":\"SET_HPO\",\"config\":{...},\"reason\":\"...\"}.",
                "TRAIN_EVAL is the only action that trains and returns score/mean_err/mat_err; SET_HPO/SELECT_DATA/AUGMENT only configure.",
                "SELECT_DATA must select >=3 wall materials with >=4 scenes for EVERY selected material; otherwise rejected without consuming an action.",
                "Do NOT repeat an HPO/data combo already set or evaluated; do NOT set the current HPO again; AUGMENT/SELECT_DATA that leave the recipe unchanged or produce a previously used recipe are rejected WITHOUT consuming an action; duplicate TRAIN_EVAL is also rejected without training; you may retry up to 2 times, then fallback acts.",
                "Call DIAGNOSE at most once per trial; act on per-material loc errors on single-target val (score = macro_mean + 0.3*worst material).",
                "Respect cache limits: total <= %d, max new per action <= %d; check cache.cache_remaining / max_new_now before AUGMENT/SELECT_DATA." % (MAX_CACHE, MAX_NEW_PER_ACTION),
                "Never mention or assume test_v1/v3/OOD data.",
            ],
        }
        if self.last_trial:
            t = self.last_trial
            prompt_state["last_trial"] = {
                "trial": t["trial"],
                "clean_score_mean": round(t["clean_score_mean"], 4), "clean_score_std": round(t["clean_score_std"], 4),
                "macro_mean_err_cm": round(t["macro_mean_err_cm"], 4),
                "macro_mean_err_cm_std": round(t["macro_mean_err_cm_std"], 4),
                "clean_loc_err_cm_mean": round(t["clean_loc_err_cm_mean"], 4),
                "clean_loc_err_cm_std": round(t["clean_loc_err_cm_std"], 4),
                "clean_mat_err_cm": {k: round(v, 4) if v is not None else None for k, v in t["clean_mat_err_cm"].items()},
                "worst_mat": t["worst_mat"], "worst_mat_err_cm": round(t["worst_mat_err_cm"], 4),
                "clean_val_loss_mean": round(t["clean_val_loss_mean"], 6),
                "mixed_val_loss_mean": round(t["mixed_val_loss_mean"], 6),
                "train_val_gap": round(t["train_val_gap"], 6),
                "mode_loc_err_cm": t["mode_loc_err_cm"],
                "group_wall_material_loc_err_cm": t["group_wall_material_loc_err_cm"],
                "group_n_targets_loc_err_cm": t["group_n_targets_loc_err_cm"],
                "per_scene_clean_loc_err_cm": t["per_scene_clean_loc_err_cm"],
                "n_samples": t["n_samples"], "keep": t["keep"],
            }
        return prompt_state

    def _call_llm(self, state, feedback=None):
        prompt = "Current Agent state (JSON):\n" + json.dumps(state, ensure_ascii=False) + "\n\nReturn one action JSON."
        if feedback:
            prompt += ("\n\nPrevious attempt in this same step was rejected: " + str(feedback) +
                       "\nChoose a DIFFERENT, valid, untried action. Do not repeat the rejected action.")
        payload = {"model": self.model_name,
                   "messages": [{"role": "system", "content": SYSTEM_PROMPT},
                                {"role": "user", "content": prompt}],
                   "temperature": 0.0, "max_tokens": 500}
        root = self.base_url.replace("/anthropic", "").rstrip("/")
        t0 = time.perf_counter()
        r = requests.post(root + "/chat/completions",
                          headers={"Authorization": "Bearer " + self.key, "Content-Type": "application/json"},
                          json=payload, timeout=90)
        elapsed = time.perf_counter() - t0
        r.raise_for_status()
        data = r.json()
        return data["choices"][0]["message"]["content"], elapsed, data.get("model"), prompt, data.get("usage")

    def _fallback_recipe_ok(self, new_recipe):
        old_hash, _ = _recipe_key(self.recipe)
        nh, _ = _recipe_key(new_recipe)
        if nh == old_hash or nh in self.recipe_hashes_seen:
            return False
        ok_cov, _, _ = self._check_material_coverage(new_recipe["scene_ids"])
        if not ok_cov:
            return False
        if not any(self._get_entry(s)["targets"] for s in new_recipe["scene_ids"]):
            return False
        old_keys = set(self._unit_keys_for_recipe(self.recipe))
        new_keys = set(self._unit_keys_for_recipe(new_recipe))
        new_units = len(new_keys - old_keys)
        if new_units > MAX_NEW_PER_ACTION:
            return False
        if len(set(self.unit_cache) | new_keys) > MAX_CACHE:
            return False
        return True

    def fallback_candidates(self):
        """Untried valid fallback actions in rotation: data action -> new HPO -> STOP."""
        out = []
        h, _ = _recipe_key(self.recipe)
        # 1) data actions: SELECT_DATA (pending sim / coverage subsets), then AUGMENT presets
        if self.simulated_scene_pending and self.simulated_scene_id:
            ids = {self.simulated_scene_id}
            for mat in MATERIALS:
                cands = sorted([s for s in self.pool if (self.pool_meta.get(s) or {}).get("wall_material") == mat
                                and (self.pool_meta.get(s) or {}).get("n_targets", 0) > 0])
                ids.update(cands[:4])
            rr = self._normalize_recipe({**self.recipe, "scene_ids": sorted(ids)})
            if self._fallback_recipe_ok(rr):
                out.append({"action": "SELECT_DATA", "scene_ids": sorted(ids),
                            "reason": "fallback: include pending simulated scene with coverage >=3 materials and >=4 scenes/material"})
        for mats in [MATERIALS, ["gypsum", "brick", "concrete"], ["gypsum", "plywood", "brick"]]:
            ids = []
            for mat in mats:
                cands = sorted([s for s in self.pool if (self.pool_meta.get(s) or {}).get("wall_material") == mat
                                and (self.pool_meta.get(s) or {}).get("n_targets", 0) > 0])
                ids.extend(cands[:4])
            if len(ids) >= 12:
                rr = self._normalize_recipe({**self.recipe, "scene_ids": sorted(set(ids))})
                if self._fallback_recipe_ok(rr):
                    out.append({"action": "SELECT_DATA", "scene_ids": sorted(set(ids)),
                                "reason": f"fallback: coverage-valid SELECT_DATA ({len(mats)} materials x 4 scenes)"})
        aug_presets = [
            (dict(self.recipe["mode_mix"]), [{"noise_snr_db": 20, "jitter_ps": 50, "gain_jitter": 0.05, "dropout": 0.05, "count": 2}]),
            ({"clean": 3, "mild": 2, "severe": 1}, list(self.recipe["custom"])),
            (dict(self.recipe["mode_mix"]), list(self.recipe["custom"]) + [{"noise_snr_db": 15, "jitter_ps": 50, "gain_jitter": 0.05, "dropout": 0.03, "count": 2}]),
            ({"clean": 2, "mild": 2, "severe": 2}, [{"noise_snr_db": 20, "jitter_ps": 50, "gain_jitter": 0.05, "dropout": 0.05, "count": 1}]),
            ({"clean": 3, "mild": 2, "severe": 1}, [{"noise_snr_db": 25, "jitter_ps": 30, "gain_jitter": 0.03, "dropout": 0.02, "count": 2},
                                                      {"noise_snr_db": 15, "jitter_ps": 80, "gain_jitter": 0.08, "dropout": 0.08, "count": 1}]),
        ]
        for mm, cu in aug_presets:
            cuv = _fallback_custom_validate(cu)
            if cuv is None:
                continue
            rr = self._normalize_recipe({**self.recipe, "mode_mix": mm, "custom": cuv})
            if self._fallback_recipe_ok(rr):
                out.append({"action": "AUGMENT", "mode_mix": rr["mode_mix"], "custom": rr["custom"],
                            "reason": "fallback: untried AUGMENT preset"})
        # 2) untried HPO for the current recipe
        seq = [{"lr": 3e-3, "d_model": 32, "n_layers": 2, "n_heads": 4, "d_ff": 128, "dropout": 0.0, "loss_w": 0.02, "epochs": 30},
               {"lr": 3e-3, "d_model": 48, "n_layers": 2, "n_heads": 4, "d_ff": 256, "dropout": 0.0, "loss_w": 0.02, "epochs": 30},
               {"lr": 3e-3, "d_model": 32, "n_layers": 2, "n_heads": 4, "d_ff": 128, "dropout": 0.1, "loss_w": 0.02, "epochs": 20},
               {"lr": 1e-3, "d_model": 48, "n_layers": 2, "n_heads": 4, "d_ff": 256, "dropout": 0.1, "loss_w": 0.02, "epochs": 30},
               {"lr": 1e-3, "d_model": 48, "n_layers": 2, "n_heads": 4, "d_ff": 256, "dropout": 0.1, "loss_w": 0.1, "epochs": 30}]
        for cfg in seq:
            ck = _cfg_key(cfg)
            if cfg != self.hpo and (h, ck) not in self.seen_set_hpos and (h, ck) not in self.tried_combos:
                out.append({"action": "SET_HPO", "config": cfg, "reason": "fallback: try untried HPO"})
                break
        # 3) STOP
        out.append({"action": "STOP", "reason": "fallback: no untried data/HPO action remains"})
        return out

    def fallback_action(self):
        """Backward-compatible single fallback action (first untried valid action)."""
        return self.fallback_candidates()[0]

    def _validate_and_prepare(self, obj):
        """Return (action, args, reason, error). Validates JSON action and duplicate SET_HPO."""
        if not isinstance(obj, dict):
            return None, None, "", "JSON root is not object"
        action = str(obj.get("action", "")).strip()
        if action not in ("SELECT_DATA", "AUGMENT", "SET_HPO", "TRAIN_EVAL", "DIAGNOSE", "SIMULATE_SCENE", "STOP"):
            return None, None, "", f"invalid action {action!r}"
        if isinstance(obj.get("args"), dict):
            args = dict(obj["args"])
            for k, v in obj.items():
                if k not in ("action", "reason", "source", "args"):
                    args.setdefault(k, v)
        else:
            args = {k: v for k, v in obj.items() if k not in ("action", "reason", "source")}
        reason = str(obj.get("reason", ""))
        if action == "SET_HPO":
            cfg = _sanitize_hpo(args.get("config"))
            if cfg is None:
                return None, None, reason, "invalid HPO config"
            h, _ = _recipe_key(self.recipe)
            ck = _cfg_key(cfg)
            if cfg == self.hpo:
                self.duplicate_rejections += 1
                return None, None, reason, "重复配置：与当前 HPO 相同，请换新 HPO 或改用数据动作 SELECT_DATA/AUGMENT/SIMULATE_SCENE"
            if (h, ck) in self.seen_set_hpos or (h, ck) in self.tried_combos:
                self.duplicate_rejections += 1
                return None, None, reason, "重复配置：该数据配方+HPO 已设置/评估过，请换新 HPO 或改用数据动作 SELECT_DATA/AUGMENT/SIMULATE_SCENE"
            args["config"] = cfg
        return action, args, reason, None

    def run(self):
        actions_log = []
        while True:
            if self.actions_used >= self.max_actions:
                self.stop_reason = "max_actions"; break
            if self.trials_used >= self.max_trials:
                self.stop_reason = "max_trials"; break
            if self.elapsed() > WALL_BUDGET_S - 240:
                self.stop_reason = "wall_clock_guard"; break
            if self.no_improve >= 2 and self.trials:
                self.stop_reason = "two_trials_no_improvement"; break
            state = self.state()
            attempts = []
            final_res = None; final_action = None; final_args = None; final_reason = ""
            prompt_first = None; returned_model = None; usage_last = None
            fallback_used = False; source = "llm"
            # up to 3 LLM attempts (original + 2 retries); duplicate/invalid attempts do NOT consume action
            for attempt in range(1, 4):
                if not self.llm_available:
                    break
                raw = None; err = None; prompt = None; llm_elapsed = 0.0; returned = None; usage = None
                obj = None
                feedback = attempts[-1].get("error") if attempts else None
                try:
                    raw, llm_elapsed, returned, prompt, usage = self._call_llm(state, feedback=feedback)
                    self.llm_calls += 1
                    if prompt_first is None:
                        prompt_first = prompt; returned_model = returned
                    usage_last = usage
                    obj = _extract_json(raw)
                except Exception as e:
                    self.llm_errors += 1
                    err = f"LLM call/parse error: {type(e).__name__}: {e}"
                    attempts.append({"attempt": attempt, "response": raw, "action": None, "error": err})
                    if attempt < 3:
                        self.retry_count += 1
                    continue
                action, args, reason, verr = self._validate_and_prepare(obj)
                if verr is not None:
                    err = verr
                    attempts.append({"attempt": attempt, "response": raw, "action": str(obj.get("action", "")) if isinstance(obj, dict) else None,
                                     "args": {k: v for k, v in obj.items() if k not in ("action", "reason", "source")} if isinstance(obj, dict) else None,
                                     "error": err})
                    if attempt < 3:
                        self.retry_count += 1
                    continue
                # execute without counting yet; only valid effective action counts
                res = self.execute(action, args, count_action=False)
                attempts.append({"attempt": attempt, "response": raw, "action": action,
                                 "args": {k: v for k, v in args.items() if k != "config"} if action != "SET_HPO" else {"config": args.get("config")},
                                 "error": res.get("error")})
                if res.get("ok"):
                    final_res = res; final_action = action; final_args = args; final_reason = reason
                    break
                # tool rejected (e.g. duplicate TRAIN_EVAL / invalid filter / sim not allowed): retry
                if attempt < 3:
                    self.retry_count += 1
            if final_res is None:
                # after 3 LLM failures or no LLM key: fallback chooses an untried valid action
                fb_chosen = None
                fallback_stop = False
                for fb in self.fallback_candidates():
                    fb_action = fb["action"]
                    fb_args = {k: v for k, v in fb.items() if k not in ("action", "reason", "source")}
                    if fb_action == "STOP":
                        rec = {"type": "action", "action_id": self.actions_used + 1, "action": "STOP",
                               "args": {}, "ok": False, "error": "fallback_stop: " + str(fb.get("reason", "")),
                               "elapsed_s": round(self.elapsed(), 1), "payload": {}, "source": "fallback",
                               "reason": fb.get("reason", ""), "attempts": attempts, "fallback_used": True,
                               "llm_prompt": prompt_first, "llm_model_returned": returned_model, "usage": usage_last}
                        actions_log.append(rec)
                        with (self.out_dir / "actions.jsonl").open("a", encoding="utf-8") as f:
                            f.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
                        self.stop_reason = "fallback_stop"
                        fallback_stop = True
                        break
                    res = self.execute(fb_action, fb_args, count_action=False)
                    if res.get("ok"):
                        fb_chosen = (fb, res, fb_args)
                        break
                if fallback_stop:
                    break
                if fb_chosen is None:
                    self.stop_reason = "fallback_exhausted"; break
                fb, res, fb_args = fb_chosen
                final_res = res; final_action = fb["action"]; final_args = fb_args
                final_reason = fb.get("reason", "fallback after 3 invalid/duplicate attempts")
                fallback_used = True; source = "fallback"; self.fallback_count += 1
                self.actions_used += 1
            else:
                # valid effective action: consume one action
                self.actions_used += 1
            # stats
            if final_action in ("SELECT_DATA", "AUGMENT", "SIMULATE_SCENE"):
                self.data_action_used = True
            self.action_counts[final_action] = self.action_counts.get(final_action, 0) + 1
            self.last_action_info = {"action": final_action, "ok": final_res.get("ok"),
                                     "error": final_res.get("error"),
                                     "next": (final_res.get("payload") or {}).get("next")}
            self.last_action_name = final_action
            rec = {"type": "action", "step": len(actions_log) + 1, **final_res,
                   "action_id": self.actions_used, "action": final_action, "args": final_args,
                   "source": source, "reason": final_reason, "attempts": attempts,
                   "fallback_used": fallback_used, "llm_prompt": prompt_first,
                   "llm_model_requested": self.model_name if self.llm_available else None,
                   "llm_model_returned": returned_model, "usage": usage_last,
                   "elapsed_total_s": round(self.elapsed(), 1)}
            actions_log.append(rec)
            with (self.out_dir / "actions.jsonl").open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
            print(f"action {self.actions_used}: {final_action} source={source} ok={final_res.get('ok')} "
                  f"err={final_res.get('error')} attempts={len(attempts)} trials={self.trials_used} "
                  f"actions={self.actions_used} elapsed={self.elapsed():.1f}s", flush=True)
            if final_action == "STOP":
                break
            if self.trials and self.no_improve >= 2:
                self.stop_reason = "two_trials_no_improvement"; break
        self.actions_log = actions_log
        self.stop_reason = self.stop_reason or "budget_exhausted"
        return actions_log

    # ---------- outputs & final test ----------
    def save_trials(self):
        fields = ["trial", "source", "data_hash", "n_scenes", "n_samples", "wall_material_counts",
                  "mode_mix", "custom", "lr", "d_model", "n_layers", "n_heads", "d_ff", "dropout",
                  "loss_w", "epochs", "clean_score_mean", "clean_score_std", "score_seed1", "score_seed2",
                  "macro_mean_err_cm", "macro_mean_err_cm_std", "macro_seed1", "macro_seed2",
                  "clean_loc_err_cm_mean", "clean_loc_err_cm_std", "clean_loc_seed1", "clean_loc_seed2",
                  "double_diag_err_cm",
                  "gypsum_err_cm", "plywood_err_cm", "brick_err_cm", "concrete_err_cm",
                  "worst_mat", "worst_mat_err_cm", "clean_val_loss_mean", "clean_val_loss_std",
                  "mixed_val_loss_mean", "train_loss_mean", "train_val_gap", "best_epoch_seed1",
                  "best_epoch_seed2", "elapsed_s", "keep"]
        with (self.out_dir / "trials.csv").open("w", newline="", encoding="utf-8-sig") as f:
            wr = csv.DictWriter(f, fieldnames=fields); wr.writeheader()
            for t in self.trials:
                row = {"trial": t["trial"], "source": t["source"], "data_hash": t["recipe_hash"],
                       "n_scenes": len(t["recipe"]["scene_ids"]), "n_samples": t["n_samples"],
                       "wall_material_counts": json.dumps(self._material_counts(t["recipe"]["scene_ids"])),
                       "mode_mix": json.dumps(t["recipe"]["mode_mix"]),
                       "custom": json.dumps(t["recipe"]["custom"]),
                       "clean_score_mean": round(t["clean_score_mean"], 4),
                       "clean_score_std": round(t["clean_score_std"], 4),
                       "score_seed1": round(t["score_seed1"], 4), "score_seed2": round(t["score_seed2"], 4),
                       "macro_mean_err_cm": round(t["macro_mean_err_cm"], 4),
                       "macro_mean_err_cm_std": round(t["macro_mean_err_cm_std"], 4),
                       "macro_seed1": round(t["macro_seed1"], 4), "macro_seed2": round(t["macro_seed2"], 4),
                       "clean_loc_err_cm_mean": round(t["clean_loc_err_cm_mean"], 4),
                       "clean_loc_err_cm_std": round(t["clean_loc_err_cm_std"], 4),
                       "clean_loc_seed1": round(t["clean_loc_seed1"], 4),
                       "clean_loc_seed2": round(t["clean_loc_seed2"], 4),
                       "double_diag_err_cm": (round(t["double_diag_loc_err_cm_mean"], 4) if t.get("double_diag_loc_err_cm_mean") is not None else ""),
                       "gypsum_err_cm": round(t["clean_mat_err_cm"]["gypsum"], 4) if t["clean_mat_err_cm"].get("gypsum") is not None else "",
                       "plywood_err_cm": round(t["clean_mat_err_cm"]["plywood"], 4) if t["clean_mat_err_cm"].get("plywood") is not None else "",
                       "brick_err_cm": round(t["clean_mat_err_cm"]["brick"], 4) if t["clean_mat_err_cm"].get("brick") is not None else "",
                       "concrete_err_cm": round(t["clean_mat_err_cm"]["concrete"], 4) if t["clean_mat_err_cm"].get("concrete") is not None else "",
                       "worst_mat": t["worst_mat"], "worst_mat_err_cm": round(t["worst_mat_err_cm"], 4),
                       "clean_val_loss_mean": round(t["clean_val_loss_mean"], 6),
                       "clean_val_loss_std": round(t["clean_val_loss_std"], 6),
                       "mixed_val_loss_mean": round(t["mixed_val_loss_mean"], 6),
                       "train_loss_mean": round(t["train_loss_mean"], 6),
                       "train_val_gap": round(t["train_val_gap"], 6),
                       "best_epoch_seed1": t["best_epoch_seed1"], "best_epoch_seed2": t["best_epoch_seed2"],
                       "elapsed_s": round(t["elapsed_s"], 2), "keep": t["keep"]}
                row.update(t["hpo"]); wr.writerow(row)
        recipes = {"best_recipe_hash": (self.best["recipe_hash"] if self.best else None),
                   "recipes": list(self.recipes_seen.values())}
        (self.out_dir / "data_recipes.json").write_text(json.dumps(recipes, indent=2, ensure_ascii=False), encoding="utf-8")

    def final_test(self):
        if self.best is None:
            best_recipe = self.default_recipe; best_hpo = dict(BASELINE_HPO)
        else:
            best_recipe = self.best["recipe"]; best_hpo = self.best["hpo"]
        print("final test_v1 clean evaluation ...", flush=True)
        models = []; per_model = {}
        configs = [("best_v6", best_recipe, best_hpo), ("baseline", self.default_recipe, dict(BASELINE_HPO))]
        for label, recipe, hpo in configs:
            samples = self.build_samples(recipe)
            outs = []
            for seed in SEEDS:
                o = _train_seed_diag_v6(hpo, samples, self.val_all, self.val_clean,
                                        self.val_all_loc, self.val_clean_loc, self.val_double_loc, self.device, seed)
                with (self.logs_dir / f"final_{label}_seed{seed}.csv").open("w", newline="", encoding="utf-8-sig") as f:
                    wr = csv.DictWriter(f, fieldnames=["epoch", "train_loss", "clean_val_loss",
                                                       "clean_loc_err_cm", "clean_macro_mean_cm",
                                                       "clean_score", "worst_mat_err_cm"])
                    wr.writeheader(); wr.writerows(o["log"])
                outs.append(o)
                models.append((f"{label}_seed{seed}", o["model"]))
            val_stats = []; dd_stats = []
            for o in outs:
                recs = _loc_records(o["model"], self.val_clean_loc, self.device)
                st = _loc_stats_clean(recs)
                val_stats.append({"seed": o["seed"], "score": st["score"],
                                  "macro_mean_err_cm": st["macro_mean_err_cm"],
                                  "plain_mean_err_cm": st["plain_mean_err_cm"],
                                  "mat_err_cm": st["mat_err_cm"],
                                  "worst_mat": st["worst_mat"],
                                  "worst_mat_err_cm": st["worst_mat_err_cm"],
                                  "clean_val_loss": o["clean_val_loss"]})
                drecs = _loc_records(o["model"], self.val_double_loc, self.device)
                dvals = [r["err_cm"] for r in drecs if r["err_cm"] is not None]
                dd_stats.append({"seed": o["seed"],
                                 "mean_err_cm": float(np.mean(dvals)) if dvals else None,
                                 "per_scene_cm": {r["scene"]: r["err_cm"] for r in drecs},
                                 "per_material_cm": _loc_group_means(drecs, "wall_material")})
            mat_mean = {m: float(np.mean([v["mat_err_cm"][m] for v in val_stats if v["mat_err_cm"].get(m) is not None]))
                        for m in MATERIALS}
            worst_mat = max(mat_mean, key=mat_mean.get) if mat_mean else None
            dd_scene_seeds = [v["per_scene_cm"] for v in dd_stats]
            dd_scenes = sorted({k for d in dd_scene_seeds for k in d})
            dd_per_scene = {}
            for sid in dd_scenes:
                vals = [d[sid] for d in dd_scene_seeds if d.get(sid) is not None]
                dd_per_scene[sid] = float(np.mean(vals)) if vals else None
            dd_mats = {}
            for v in dd_stats:
                for m, x in v["per_material_cm"].items():
                    dd_mats.setdefault(m, []).append(x)
            dd_per_mat = {m: float(np.mean([x for x in xs if x is not None])) for m, xs in dd_mats.items() if any(x is not None for x in xs)}
            dd_means = [v["mean_err_cm"] for v in dd_stats if v["mean_err_cm"] is not None]
            per_model[label] = {
                "hpo": hpo, "data_hash": _recipe_key(recipe)[0],
                "clean_loc_err_cm": [o["clean_loc_err_cm"] for o in outs],
                "macro_mean_err_cm": [o["macro_mean_err_cm"] for o in outs],
                "clean_val_loss": [o["clean_val_loss"] for o in outs],
                "mixed_val_loss": [o["mixed_val_loss"] for o in outs],
                "val_12_single": {
                    "score_seeds": [v["score"] for v in val_stats],
                    "score_mean": float(np.mean([v["score"] for v in val_stats])),
                    "score_std": float(np.std([v["score"] for v in val_stats], ddof=1)),
                    "macro_mean_err_cm_seeds": [v["macro_mean_err_cm"] for v in val_stats],
                    "macro_mean_err_cm_mean": float(np.mean([v["macro_mean_err_cm"] for v in val_stats])),
                    "plain_mean_err_cm_mean": float(np.mean([v["plain_mean_err_cm"] for v in val_stats])),
                    "mat_err_cm_mean": mat_mean,
                    "worst_mat": worst_mat,
                    "worst_mat_err_cm_mean": float(mat_mean[worst_mat]) if worst_mat else None,
                    "per_seed": val_stats,
                },
                "val_4_double_diag": {
                    "mean_err_cm_seeds": dd_means,
                    "mean_err_cm_mean": float(np.mean(dd_means)) if dd_means else None,
                    "per_scene_cm_mean": dd_per_scene,
                    "per_material_cm_mean": dd_per_mat,
                    "per_seed": dd_stats,
                },
            }
        rows = []
        entries = [_prepare_scene_entry("v1", V1, f"scene_{i:04d}") for i in [1, 3, 5, 7, 9, 11, 13, 15, 17]]
        for e in entries:
            scene_p = e["arr"].astype(np.float32).copy()
            resid = _residual(scene_p); feat = _trace_features(scene_p, resid)
            J = _compute_J(resid, e["meta"], X_COMMON, Y_COMMON)
            ft = torch.tensor(feat[None], device=self.device)
            wall_mat = e["meta"]["wall"]["material"]
            for label, model in models:
                model.eval()
                with torch.no_grad():
                    w = model(ft).cpu().numpy()[0]
                img = np.tensordot(w, J, axes=(0, 0))
                m = _metrics_for_targets(img, e["targets"], e["wall_back"])
                rows.append({"method": label, "scene": e["scene_id"], "wall_material": wall_mat,
                             "err_dist_m": m["err_dist_m"]})
        with (self.out_dir / "test_v1_clean_eval.csv").open("w", newline="", encoding="utf-8-sig") as f:
            wr = csv.DictWriter(f, fieldnames=["method", "scene", "wall_material", "err_dist_m"])
            wr.writeheader(); wr.writerows(rows)
        summary = {}
        for label in ["best_v6", "baseline"]:
            rs = [r for r in rows if r["method"].startswith(label + "_")]
            per_seed = {}
            for seed in SEEDS:
                e_arr = [float(r["err_dist_m"]) for r in rs if r["method"] == f"{label}_seed{seed}"]
                per_seed[str(seed)] = {"mean_cm": round(float(np.mean(e_arr)) * 100, 2),
                                       "std_cm": round(float(np.std(e_arr)) * 100, 2), "n": len(e_arr)}
            smeans = [per_seed[str(s)]["mean_cm"] for s in SEEDS]
            per_mat = {}
            for mat in sorted({r["wall_material"] for r in rs}):
                m_seed_means = {}
                for seed in SEEDS:
                    vals = [float(r["err_dist_m"]) for r in rs if r["method"] == f"{label}_seed{seed}" and r["wall_material"] == mat]
                    m_seed_means[str(seed)] = round(float(np.mean(vals)) * 100, 2) if vals else None
                sm = [v for v in m_seed_means.values() if v is not None]
                per_mat[mat] = {"per_seed_cm": m_seed_means,
                                "seed_mean_cm": round(float(np.mean(sm)), 2) if sm else None,
                                "seed_std_cm": round(float(np.std(sm, ddof=1)), 2) if len(sm) > 1 else 0.0}
            summary[label] = {"per_seed": per_seed, "seed_mean_cm": round(float(np.mean(smeans)), 2),
                              "seed_std_cm": round(float(np.std(smeans, ddof=1)), 2),
                              "per_material": per_mat,
                              "val_12_single": per_model[label]["val_12_single"],
                              "val_4_double_diag": per_model[label]["val_4_double_diag"],
                              "config": per_model[label]}
        for label, v in summary.items():
            print(f"test_v1 clean {label}: {v['seed_mean_cm']} ± {v['seed_std_cm']} cm {v['per_seed']} "
                  f"per_mat={ {k: x['seed_mean_cm'] for k, x in v['per_material'].items()} }", flush=True)
            print(f"val12 {label}: score={v['val_12_single']['score_mean']:.4f} "
                  f"macro={v['val_12_single']['macro_mean_err_cm_mean']:.4f} "
                  f"worst={v['val_12_single']['worst_mat']}:{v['val_12_single']['worst_mat_err_cm_mean']:.4f} "
                  f"mat={v['val_12_single']['mat_err_cm_mean']} "
                  f"double_diag={v['val_4_double_diag']['mean_err_cm_mean']}", flush=True)
        return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=str(OUT))
    ap.add_argument("--max-actions", type=int, default=MAX_ACTIONS)
    ap.add_argument("--max-trials", type=int, default=MAX_TRIALS)
    ap.add_argument("--max-simulate", type=int, default=MAX_SIM)
    ap.add_argument("--no-eval-test", action="store_true")
    args = ap.parse_args()
    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    if (out_dir / "actions.jsonl").exists():
        (out_dir / "actions.jsonl").unlink()
    agent = HPOAgentV6(out_dir, max_actions=args.max_actions, max_trials=args.max_trials, max_sim=args.max_simulate)
    actions_log = agent.run()
    agent.save_trials()
    test_summary = None if args.no_eval_test else agent.final_test()

    if agent.best is not None:
        best_recipe = agent.best["recipe"]; best_hpo = agent.best["hpo"]
        best_score = agent.best["clean_score_mean"]; best_score_std = agent.best["clean_score_std"]
        best_macro = agent.best["macro_mean_err_cm"]; best_macro_std = agent.best["macro_mean_err_cm_std"]
        best_mean = agent.best["clean_loc_err_cm_mean"]; best_worst_mat = agent.best["worst_mat"]
        best_worst = agent.best["worst_mat_err_cm"]
        best_dd = agent.best.get("double_diag_loc_err_cm_mean")
        best_val = agent.best["clean_val_loss_mean"]; best_val_std = agent.best["clean_val_loss_std"]
        best_trial = agent.best["trial"]; best_hash = agent.best["recipe_hash"]
        best_mat = agent.best["clean_mat_err_cm"]
    else:
        best_recipe = agent.default_recipe; best_hpo = dict(BASELINE_HPO)
        best_score = agent.baseline["clean_score_mean"]; best_score_std = agent.baseline["clean_score_std"]
        best_macro = agent.baseline["macro_mean_err_cm"]; best_macro_std = agent.baseline["macro_mean_err_cm_std"]
        best_mean = agent.baseline["clean_loc_err_cm_mean"]; best_worst_mat = agent.baseline["worst_mat"]
        best_worst = agent.baseline["worst_mat_err_cm"]
        best_dd = agent.baseline.get("double_diag_loc_err_cm_mean")
        best_val = agent.baseline["clean_val_loss_mean"]; best_val_std = agent.baseline["clean_val_loss_std"]
        best_trial = None; best_hash = _recipe_key(best_recipe)[0]
        best_mat = agent.baseline["clean_mat_err_cm"]
    sim_ids = {c["scene_id"] for c in agent.sim_candidates}
    if agent.simulated_scene_id:
        sim_ids.add(agent.simulated_scene_id)
    sim_in_best = sorted(s for s in best_recipe["scene_ids"] if s in sim_ids)
    wc = agent._material_counts(best_recipe["scene_ids"])
    best_data = {
        "best_trial": best_trial, "recipe_hash": best_hash, "recipe": best_recipe,
        "n_scenes": len(best_recipe["scene_ids"]), "scenes": best_recipe["scene_ids"],
        "wall_material_counts": wc,
        "mode_mix": best_recipe["mode_mix"], "custom": best_recipe["custom"],
        "n_samples": len(agent.build_samples(best_recipe)),
        "contains_simulated_scene": bool(sim_in_best),
        "simulated_scene_used": sim_in_best,
        "simulated_scene_id": agent.simulated_scene_id,
        "simulate_used": agent.sim_used,
        "auto_added_sim_scene": bool(agent.auto_added_sim_scene),
        "simulated_scene_pending": bool(agent.simulated_scene_pending),
        "data_is_default": (_recipe_key(best_recipe)[0] == _recipe_key(agent.default_recipe)[0]),
    }
    (out_dir / "best_data.json").write_text(json.dumps(best_data, indent=2, ensure_ascii=False), encoding="utf-8")
    best_config = {
        "objective": "score = macro_mean_err + 0.3*max_material_err (cm) on 12 clean single-target val samples (4 materials x 3); lower is better; double-target 4 scenes diagnostic only",
        "best_trial": best_trial, "best_hpo": best_hpo, "best_data_hash": best_hash,
        "best_clean_score_mean": round(best_score, 4), "best_clean_score_std": round(best_score_std, 4),
        "best_macro_mean_err_cm": round(best_macro, 4),
        "best_macro_mean_err_cm_std": round(best_macro_std, 4),
        "best_clean_loc_err_cm_mean": round(best_mean, 4),
        "best_worst_mat": best_worst_mat, "best_worst_mat_err_cm": round(best_worst, 4),
        "best_clean_mat_err_cm": {k: round(v, 4) if v is not None else None for k, v in best_mat.items()},
        "best_double_diag_loc_err_cm_mean": round(best_dd, 4) if best_dd is not None else None,
        "best_clean_val_loss_mean": round(best_val, 6), "best_clean_val_loss_std": round(best_val_std, 6),
        "baseline": {"hpo": BASELINE_HPO, "data_hash": _recipe_key(agent.default_recipe)[0],
                     "clean_score_mean": round(agent.baseline["clean_score_mean"], 4),
                     "clean_score_std": round(agent.baseline["clean_score_std"], 4),
                     "macro_mean_err_cm": round(agent.baseline["macro_mean_err_cm"], 4),
                     "clean_loc_err_cm_mean": round(agent.baseline["clean_loc_err_cm_mean"], 4),
                     "clean_mat_err_cm": {k: round(v, 4) if v is not None else None for k, v in agent.baseline["clean_mat_err_cm"].items()},
                     "worst_mat": agent.baseline["worst_mat"],
                     "worst_mat_err_cm": round(agent.baseline["worst_mat_err_cm"], 4),
                     "double_diag_loc_err_cm_mean": (round(agent.baseline["double_diag_loc_err_cm_mean"], 4)
                                                      if agent.baseline.get("double_diag_loc_err_cm_mean") is not None else None),
                     "clean_val_loss_mean": round(agent.baseline["clean_val_loss_mean"], 6),
                     "mixed_val_loss_mean": round(agent.baseline["mixed_val_loss_mean"], 6)},
        "trials_run": len(agent.trials), "actions_used": agent.actions_used,
        "action_counts": agent.action_counts, "duplicate_rejections": agent.duplicate_rejections,
        "retries": agent.retry_count, "fallbacks": agent.fallback_count,
        "data_action_used": agent.data_action_used, "sim_used": agent.sim_used,
        "sim_candidates": agent.sim_candidates,
        "simulated_scene_id": agent.simulated_scene_id,
        "auto_added_sim_scene": bool(agent.auto_added_sim_scene),
        "simulated_scene_pending": bool(agent.simulated_scene_pending),
        "stop_reason": agent.stop_reason,
        "llm_available": agent.llm_available, "llm_used": agent.llm_calls > 0,
        "llm_calls": agent.llm_calls, "llm_errors": agent.llm_errors,
        "device": str(agent.device), "total_elapsed_s": round(agent.elapsed(), 1),
        "test_v1_clean_eval": test_summary,
    }
    (out_dir / "best_config.json").write_text(json.dumps(best_config, indent=2, ensure_ascii=False), encoding="utf-8")

    if agent.trials:
        x = [t["trial"] for t in agent.trials]
        yscore = [t["clean_score_mean"] for t in agent.trials]
        ymacro = [t["macro_mean_err_cm"] for t in agent.trials]
        yworst = [t["worst_mat_err_cm"] for t in agent.trials]
        bsf = []; cur = float("inf")
        for v in yscore:
            cur = min(cur, v); bsf.append(cur)
        fig, axes = plt.subplots(1, 2, figsize=(12.8, 5.0), constrained_layout=True)
        ax = axes[0]
        ax.plot(x, yscore, "-o", color="#257de0", lw=1.8, ms=7, label="trial score")
        ax.step(x, bsf, where="post", color="#f47230", lw=2.2, label="best-so-far score")
        ax.axhline(agent.baseline["clean_score_mean"], color="#666666", ls="--", lw=1.5,
                   label=f"baseline score ({agent.baseline['clean_score_mean']:.2f} cm)")
        for t in agent.trials:
            if best_trial is not None and t["trial"] == best_trial:
                ax.annotate(f"best t{t['trial']}: {t['clean_score_mean']:.2f}",
                            (t["trial"], t["clean_score_mean"]), textcoords="offset points",
                            xytext=(14, 12), ha="left", fontsize=8.5, color="#f47230")
        ax.set_xlabel("trial"); ax.set_ylabel("score = macro mean + 0.3*max_material (cm)")
        ax.set_title("HPO Agent v6: primary score (lower is better)")
        ax.set_xticks(x); ax.grid(alpha=0.25, ls="--"); ax.legend(frameon=False, fontsize=8.2)
        ax = axes[1]
        ax.plot(x, ymacro, "-o", color="#00b894", lw=1.6, ms=6.5, label="trial macro mean (cm)")
        ax.plot(x, yworst, "-s", color="#ee7fac", lw=1.6, ms=6.0, label="trial worst-material err (cm)")
        ax.axhline(agent.baseline["macro_mean_err_cm"], color="#666666", ls="--", lw=1.3,
                   label=f"baseline macro ({agent.baseline['macro_mean_err_cm']:.2f})")
        ax.axhline(agent.baseline["worst_mat_err_cm"], color="#999999", ls=":", lw=1.3,
                   label=f"baseline worst ({agent.baseline['worst_mat_err_cm']:.2f})")
        ax.set_xlabel("trial"); ax.set_ylabel("localization error / cm")
        ax.set_title("Macro mean error & worst-material error")
        ax.set_xticks(x); ax.grid(alpha=0.25, ls="--"); ax.legend(frameon=False, fontsize=8.2)
        fig.savefig(out_dir / "agent_hpo_v6_curve.png", dpi=300, bbox_inches="tight")
        plt.close(fig)
    else:
        fig, ax = plt.subplots(figsize=(6, 4)); ax.text(0.5, 0.5, "no trials", ha="center")
        fig.savefig(out_dir / "agent_hpo_v6_curve.png"); plt.close(fig)
    if agent.sim_used == 0:
        (agent.sim_logs / "README.txt").write_text("No SIMULATE_SCENE action was executed in this run.\n", encoding="utf-8")
    print(f"done: actions={agent.actions_used} trials={len(agent.trials)} sim_used={agent.sim_used} "
          f"best_score={best_score:.4f} best_macro={best_macro:.4f} best_plain={best_mean:.4f} worst={best_worst:.4f} "
          f"baseline_score={agent.baseline['clean_score_mean']:.4f} "
          f"llm_calls={agent.llm_calls} llm_errors={agent.llm_errors} total={agent.elapsed():.1f}s", flush=True)


if __name__ == "__main__":
    main()
