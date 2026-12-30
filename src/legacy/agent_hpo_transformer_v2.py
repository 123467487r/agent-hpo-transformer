"""HPO Agent v2: clean-val objective, 2 seeds, LLM vs same-budget random control.

Reads docs/ppt/agent11_prompt_v2.md requirements; does not modify existing scripts/results.
Outputs: results/agent_hpo_v2/
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
import os
import re
import time
from pathlib import Path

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
from taskb_b1_weights import _metrics_for_targets
from common import DATA_DIR, PROJECT_ROOT
from taskb_benchmark import X_COMMON, Y_COMMON

OUT = PROJECT_ROOT / "results" / "agent_hpo_v2"
MANIFEST = PROJECT_ROOT / "data" / "sim" / "v1_full" / "trainval60_manifest.json"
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
BASELINE = {"lr": 1e-3, "d_model": 32, "n_layers": 2, "n_heads": 4,
            "d_ff": 128, "dropout": 0.0, "loss_w": 0.02, "epochs": 30}
FLOAT_KEYS = {"lr", "dropout", "loss_w"}

SYSTEM_PROMPT = (
    "You are an HPO agent tuning a small hand-written Transformer weight head for differentiable "
    "BP on through-wall radar B-scan data. Objective to minimize: clean_val_loss = mean validation "
    "loss on 6 clean validation samples, averaged over two seeds [20261229, 20261230]. "
    "Do not repeat any tried config or the baseline config. Use the discrete search space only. "
    "Return ONLY JSON: {\"action\":\"NEXT\"|\"STOP\",\"config\":{...},\"reason\":\"...\"}. "
    "Use NEXT while remaining_budget > 0; STOP only if clearly converged."
)


def _cfg_key(cfg):
    return json.dumps({k: cfg[k] for k in SPACE}, sort_keys=True)


def _sanitize(cfg):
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


def _loss_batch_w(model, batch, device, loss_w):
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
    return loss_cos + 1.0 * loss_energy + float(loss_w) * loss_wt


def _train_seed(cfg, train_samples, clean_val, mixed_val, device, seed):
    torch.manual_seed(seed); np.random.seed(seed)
    n_feat = train_samples[0]["features"].shape[1]
    model = TraceTransformerWeightHead(
        n_tokens=60, n_feat=n_feat, d_model=cfg["d_model"], n_heads=cfg["n_heads"],
        n_layers=cfg["n_layers"], d_ff=cfg["d_ff"], dropout=cfg["dropout"],
    ).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=1e-4)
    rng = np.random.default_rng(seed)
    model.eval()
    with torch.no_grad():
        init_clean = float(_loss_batch_w(model, clean_val, device, cfg["loss_w"]).cpu())
        best_clean = init_clean; best_epoch = 0
        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    log = []
    t0 = time.perf_counter()
    for ep in range(1, cfg["epochs"] + 1):
        model.train(); idx = rng.permutation(len(train_samples)); losses = []
        for s in range(0, len(idx), 16):
            batch = [train_samples[j] for j in idx[s:s + 16]]
            opt.zero_grad()
            loss = _loss_batch_w(model, batch, device, cfg["loss_w"])
            loss.backward(); opt.step()
            losses.append(float(loss.detach().cpu()))
        model.eval()
        with torch.no_grad():
            clean_loss = float(_loss_batch_w(model, clean_val, device, cfg["loss_w"]).cpu())
        if clean_loss < best_clean:
            best_clean = clean_loss; best_epoch = ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        log.append({"epoch": ep, "train_loss": float(np.mean(losses)), "clean_val_loss": clean_loss})
    model.load_state_dict(best_state); model.eval()
    with torch.no_grad():
        mixed_loss = float(_loss_batch_w(model, mixed_val, device, cfg["loss_w"]).cpu())
    return {"seed": seed, "clean_val_loss": float(best_clean), "mixed_val_loss": float(mixed_loss),
            "best_epoch": int(best_epoch), "train_loss_last": float(log[-1]["train_loss"]),
            "elapsed_s": time.perf_counter() - t0, "log": log, "model": model}


def _eval_config(cfg, train_samples, clean_val, mixed_val, device, logs_dir, tag):
    outs = []
    for seed in SEEDS:
        o = _train_seed(cfg, train_samples, clean_val, mixed_val, device, seed)
        with (logs_dir / f"{tag}_seed{seed}.csv").open("w", newline="", encoding="utf-8-sig") as f:
            wr = csv.DictWriter(f, fieldnames=["epoch", "train_loss", "clean_val_loss"]); wr.writeheader(); wr.writerows(o["log"])
        o.pop("log")
        outs.append(o)
    clean_vals = [o["clean_val_loss"] for o in outs]
    mixed_vals = [o["mixed_val_loss"] for o in outs]
    return {
        "clean_val_loss_mean": float(np.mean(clean_vals)),
        "clean_val_loss_std": float(np.std(clean_vals, ddof=1)),
        "mixed_val_loss_mean": float(np.mean(mixed_vals)),
        "clean_seed1": clean_vals[0], "clean_seed2": clean_vals[1],
        "mixed_seed1": mixed_vals[0], "mixed_seed2": mixed_vals[1],
        "best_epoch_seed1": outs[0]["best_epoch"], "best_epoch_seed2": outs[1]["best_epoch"],
        "elapsed_s": float(sum(o["elapsed_s"] for o in outs)),
        "models": [o["model"] for o in outs],
    }


def _call_llm(state, key, base_url, model_name):
    prompt = "Current HPO state (JSON):\n" + json.dumps(state, ensure_ascii=False) + "\n\nReturn next action JSON."
    payload = {"model": model_name,
               "messages": [{"role": "system", "content": SYSTEM_PROMPT},
                            {"role": "user", "content": prompt}],
               "temperature": 0.0, "max_tokens": 500}
    root = base_url.replace("/anthropic", "").rstrip("/")
    t0 = time.perf_counter()
    r = requests.post(root + "/chat/completions",
                      headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"},
                      json=payload, timeout=90)
    elapsed = time.perf_counter() - t0
    r.raise_for_status()
    data = r.json()
    return data["choices"][0]["message"]["content"], elapsed, data.get("model"), prompt, data.get("usage")


def _all_configs():
    keys = list(SPACE.keys())
    out = []
    for vals in itertools.product(*[SPACE[k] for k in keys]):
        cfg = dict(zip(keys, vals))
        if cfg["d_model"] % cfg["n_heads"] == 0:
            out.append(cfg)
    return out


def _eval_test_v1(models, device):
    """models: list of (label, model). Compute J once per scene."""
    entries = [_prepare_scene_entry("v1", V1, f"scene_{i:04d}") for i in [1, 3, 5, 7, 9, 11, 13, 15, 17]]
    rows = []
    for e in entries:
        scene_p = e["arr"].astype(np.float32).copy()
        resid = _residual(scene_p)
        feat = _trace_features(scene_p, resid)
        J = _compute_J(resid, e["meta"], X_COMMON, Y_COMMON)
        ft = torch.tensor(feat[None], device=device)
        for label, model in models:
            model.eval()
            with torch.no_grad():
                w = model(ft).cpu().numpy()[0]
            img = np.tensordot(w, J, axes=(0, 0))
            m = _metrics_for_targets(img, e["targets"], e["wall_back"])
            rows.append({"method": label, "scene": e["scene_id"], "err_dist_m": m["err_dist_m"]})
    return rows


def _maybe_stop_llm(history, tried, base_key):
    pass


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-trials", type=int, default=8)
    ap.add_argument("--out-dir", default=str(OUT))
    ap.add_argument("--no-eval-test", action="store_true")
    args = ap.parse_args()
    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    logs_dir = out_dir / "logs"; logs_dir.mkdir(exist_ok=True)
    t_start = time.perf_counter()
    torch.manual_seed(SEEDS[0]); np.random.seed(SEEDS[0])
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device, flush=True)

    # ---------- cache samples ----------
    man = json.loads(MANIFEST.read_text(encoding="utf-8"))
    train_entries = [_prepare_scene_entry("v1_full", VF, s) for s in man["train48"]]
    val_entries = [_prepare_scene_entry("v1_full", VF, s) for s in man["val12"]]
    train_entries = [e for e in train_entries if e["targets"]]
    val_entries = [e for e in val_entries if e["targets"]]
    print("building J cache at 2 cm ...", flush=True)
    train_samples = _make_samples(train_entries, [("clean", 2), ("mild", 2), ("severe", 2)], 50000, X2, Y2)
    val_all = _make_samples(val_entries, [("clean", 1), ("mild", 1), ("severe", 1)], 70000, X2, Y2)
    val_clean = [s for s in val_all if s["mode"] == "clean"]
    cache_elapsed = time.perf_counter() - t_start
    print(f"train={len(train_samples)} clean_val={len(val_clean)} mixed_val={len(val_all)} cache={cache_elapsed:.1f}s", flush=True)

    key = os.environ.get("ANTHROPIC_AUTH_TOKEN") or os.environ.get("DEEPSEEK_API_KEY")
    base_url = os.environ.get("ANTHROPIC_BASE_URL", "https://api.deepseek.com/anthropic")
    model_name = os.environ.get("ANTHROPIC_MODEL", "deepseek-chat")
    llm_available = bool(key)

    # ---------- baseline reference (not counted in 8 trials) ----------
    print("baseline reference ...", flush=True)
    base_out = _eval_config(BASELINE, train_samples, val_clean, val_all, device, logs_dir, "baseline")
    print(f"baseline clean_val={base_out['clean_val_loss_mean']:.6f}±{base_out['clean_val_loss_std']:.6f} "
          f"mixed={base_out['mixed_val_loss_mean']:.6f} elapsed={base_out['elapsed_s']:.1f}s", flush=True)
    base_models = base_out.pop("models")

    # ---------- policy runners ----------
    jsonl_records = []
    llm_calls = 0; llm_errors = 0; random_seed = 20261231
    rng_random = np.random.default_rng(random_seed)
    pool = _all_configs(); rng_random.shuffle(pool)

    def run_llm_trials():
        nonlocal llm_calls, llm_errors
        trials = []; tried = {_cfg_key(BASELINE)}
        best = None
        for trial in range(1, args.max_trials + 1):
            rem = args.max_trials - trial + 1
            history = [{"trial": t["trial"], "config": t["config"], "clean_val_loss_mean": t["clean_val_loss_mean"],
                        "clean_val_loss_std": t["clean_val_loss_std"], "mixed_val_loss_mean": t["mixed_val_loss_mean"],
                        "best_epoch": [t["best_epoch_seed1"], t["best_epoch_seed2"]]} for t in trials]
            state = {"policy": "llm", "trial": trial, "max_trials": args.max_trials,
                     "remaining_budget": rem, "search_space": SPACE,
                     "baseline_config": BASELINE, "baseline_clean_val_loss": round(base_out["clean_val_loss_mean"], 6),
                     "baseline_clean_val_loss_std": round(base_out["clean_val_loss_std"], 6),
                     "history": history,
                     "current_best": ({"trial": best["trial"], "config": best["config"],
                                       "clean_val_loss_mean": best["clean_val_loss_mean"]} if best else None),
                     "tried_configs": [t["config"] for t in trials] + [BASELINE]}
            cfg = None; source = "fallback"; reason = ""; raw_resp = None; llm_err = None
            prompt = None; returned_model = None; llm_usage = None; llm_elapsed = 0.0
            if llm_available:
                for attempt in range(2):  # original + 1 retry
                    try:
                        raw_resp, llm_elapsed, returned_model, prompt, llm_usage = _call_llm(state, key, base_url, model_name)
                        llm_calls += 1
                        obj = _extract_json(raw_resp)
                        action = str(obj.get("action", "NEXT")).upper()
                        reason = str(obj.get("reason", ""))
                        if action == "STOP" and trials:
                            jsonl_records.append({"type": "stop", "policy": "llm", "trial": trial,
                                                  "response": raw_resp, "reason": reason, "prompt": prompt,
                                                  "usage": llm_usage, "returned_model": returned_model})
                            return trials, best, "llm_stop"
                        cfg = _sanitize(obj.get("config"))
                        if cfg is None:
                            raise ValueError("invalid config")
                        if _cfg_key(cfg) in tried:
                            raise ValueError("duplicate/baseline config")
                        source = "llm"; llm_err = None
                        break
                    except Exception as e:
                        llm_errors += 1; llm_err = f"attempt {attempt+1}: {type(e).__name__}: {e}"
                        cfg = None
                        print(f"llm trial {trial}: attempt {attempt+1} failed: {llm_err}", flush=True)
            if cfg is None:
                # fallback: baseline on trial 1, otherwise random non-tried config
                if trial == 1:
                    cfg = dict(BASELINE); source = "baseline"
                else:
                    for c in pool:
                        if _cfg_key(c) not in tried:
                            cfg = dict(c); break
                    source = "fallback"
                reason = reason or "fallback policy"
                llm_err = llm_err
            out = _eval_config(cfg, train_samples, val_clean, val_all, device, logs_dir, f"llm_trial_{trial:02d}")
            models = out.pop("models")
            rec = {"policy": "llm", "trial": trial, "source": source, "config": cfg,
                   **{k: round(v, 6) if isinstance(v, float) else v for k, v in out.items()},
                   "reason": reason, "llm_model_requested": model_name if llm_available else None,
                   "llm_model_returned": returned_model, "llm_elapsed_s": round(llm_elapsed, 2),
                   "llm_error": llm_err, "response": raw_resp, "prompt": prompt, "usage": llm_usage}
            trials.append(rec); tried.add(_cfg_key(cfg))
            jsonl_records.append({"type": "trial", **rec})
            # free models
            del models
            print(f"LLM trial {trial}: source={source} clean={out['clean_val_loss_mean']:.6f}±{out['clean_val_loss_std']:.6f} "
                  f"mixed={out['mixed_val_loss_mean']:.6f} cfg={cfg} t={out['elapsed_s']:.1f}s", flush=True)
            if best is None or out["clean_val_loss_mean"] < best["clean_val_loss_mean"]:
                best = dict(rec)
        return trials, best, "budget"

    def run_random_trials():
        trials = []; best = None; used = set()
        for trial in range(1, args.max_trials + 1):
            cfg = None
            while pool:
                c = pool.pop()
                if _cfg_key(c) not in used:
                    cfg = dict(c); break
            if cfg is None:
                cfg = _all_configs()[0]
            used.add(_cfg_key(cfg))
            out = _eval_config(cfg, train_samples, val_clean, val_all, device, logs_dir, f"random_trial_{trial:02d}")
            models = out.pop("models"); del models
            rec = {"policy": "random", "trial": trial, "source": "random", "config": cfg,
                   **{k: round(v, 6) if isinstance(v, float) else v for k, v in out.items()},
                   "reason": "fixed-seed random search (no replacement)"}
            trials.append(rec)
            jsonl_records.append({"type": "trial", **rec})
            print(f"RANDOM trial {trial}: clean={out['clean_val_loss_mean']:.6f}±{out['clean_val_loss_std']:.6f} "
                  f"mixed={out['mixed_val_loss_mean']:.6f} cfg={cfg} t={out['elapsed_s']:.1f}s", flush=True)
            if best is None or out["clean_val_loss_mean"] < best["clean_val_loss_mean"]:
                best = dict(rec)
        return trials, best, "budget"

    print(f"llm_available={llm_available}; running LLM policy ...", flush=True)
    trials_llm, best_llm, llm_stop = run_llm_trials()
    print(f"running random control ...", flush=True)
    trials_random, best_random, _ = run_random_trials()
    t_after_trials = time.perf_counter() - t_start

    # save trial CSVs
    def write_csv(path, trials):
        fields = ["trial", "source", "clean_val_loss_mean", "clean_val_loss_std", "mixed_val_loss_mean",
                  "clean_seed1", "clean_seed2", "mixed_seed1", "mixed_seed2", "best_epoch_seed1",
                  "best_epoch_seed2", "elapsed_s", "reason"] + list(SPACE.keys())
        with path.open("w", newline="", encoding="utf-8-sig") as f:
            wr = csv.DictWriter(f, fieldnames=fields); wr.writeheader()
            for t in trials:
                row = {k: t.get(k, "") for k in fields}; row.update(t["config"]); wr.writerow(row)
    write_csv(out_dir / "trials_llm.csv", trials_llm)
    write_csv(out_dir / "trials_random.csv", trials_random)
    with (out_dir / "trials.jsonl").open("w", encoding="utf-8") as f:
        for r in jsonl_records:
            f.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")

    # optional final test: best LLM, best random, baseline, 2 seeds each
    test_summary = None
    if not args.no_eval_test:
        print("final test_v1 clean evaluation (retrain best_llm, best_random, baseline x 2 seeds) ...", flush=True)
        models = []
        final_info = {}
        for label, cfg in [("best_llm", best_llm["config"]), ("best_random", best_random["config"]),
                           ("baseline", BASELINE)]:
            outs = []
            for seed in SEEDS:
                o = _train_seed(cfg, train_samples, val_clean, val_all, device, seed)
                with (logs_dir / f"final_{label}_seed{seed}.csv").open("w", newline="", encoding="utf-8-sig") as f:
                    wr = csv.DictWriter(f, fieldnames=["epoch", "train_loss", "clean_val_loss"]); wr.writeheader(); wr.writerows(o["log"])
                outs.append(o)
                models.append((f"{label}_seed{seed}", o["model"]))
            final_info[label] = {"config": cfg,
                                 "clean_val_loss": [o["clean_val_loss"] for o in outs],
                                 "mixed_val_loss": [o["mixed_val_loss"] for o in outs]}
        rows = _eval_test_v1(models, device)
        with (out_dir / "test_v1_clean_eval.csv").open("w", newline="", encoding="utf-8-sig") as f:
            wr = csv.DictWriter(f, fieldnames=["method", "scene", "err_dist_m"]); wr.writeheader(); wr.writerows(rows)
        # aggregate by label (mean over 9 scenes x seeds)
        summary = {}
        for label in ["best_llm", "best_random", "baseline"]:
            rs = [r for r in rows if r["method"].startswith(label + "_")]
            per_seed = {}
            for seed in SEEDS:
                e = [float(r["err_dist_m"]) for r in rs if r["method"] == f"{label}_seed{seed}"]
                per_seed[str(seed)] = {"mean_cm": round(float(np.mean(e)) * 100, 2),
                                       "std_cm": round(float(np.std(e)) * 100, 2), "n": len(e)}
            # seed-level means
            sm = [per_seed[str(s)]["mean_cm"] for s in SEEDS]
            summary[label] = {"per_seed": per_seed, "seed_mean_cm": round(float(np.mean(sm)), 2),
                              "seed_std_cm": round(float(np.std(sm, ddof=1)), 2),
                              "clean_val_loss": final_info[label]["clean_val_loss"],
                              "config": final_info[label]["config"]}
        test_summary = summary
        for label, v in summary.items():
            print(f"test_v1 clean {label}: {v['seed_mean_cm']} ± {v['seed_std_cm']} cm (seeds: {v['per_seed']})", flush=True)
        # free models
        del models

    total_elapsed_end = time.perf_counter() - t_start
    llm_best_clean = best_llm["clean_val_loss_mean"]
    rand_best_clean = best_random["clean_val_loss_mean"]
    best_config = {
        "objective": "clean_val_loss (6 clean val samples, mean over seeds 20261229 & 20261230)",
        "seeds": SEEDS,
        "search_space": SPACE,
        "baseline": {"config": BASELINE, "clean_val_loss_mean": round(base_out["clean_val_loss_mean"], 6),
                     "clean_val_loss_std": round(base_out["clean_val_loss_std"], 6),
                     "mixed_val_loss_mean": round(base_out["mixed_val_loss_mean"], 6),
                     "clean_seed1": round(base_out["clean_seed1"], 6), "clean_seed2": round(base_out["clean_seed2"], 6)},
        "best_config": best_llm["config"], "best_trial": best_llm["trial"],
        "best_clean_val_loss_mean": round(llm_best_clean, 6),
        "best_clean_val_loss_std": round(best_llm["clean_val_loss_std"], 6),
        "best_mixed_val_loss_mean": round(best_llm["mixed_val_loss_mean"], 6),
        "best_random_config": best_random["config"],
        "best_random_clean_val_loss_mean": round(rand_best_clean, 6),
        "best_random_clean_val_loss_std": round(best_random["clean_val_loss_std"], 6),
        "llm_available": llm_available, "llm_used": llm_calls > 0, "llm_calls": llm_calls,
        "llm_errors": llm_errors, "llm_stop": llm_stop,
        "trials_llm": len(trials_llm), "trials_random": len(trials_random),
        "cache_elapsed_s": round(cache_elapsed, 1),
        "trials_elapsed_s": round(t_after_trials, 1),
        "total_elapsed_s": round(total_elapsed_end, 1),
        "device": str(device), "test_v1_clean_eval": test_summary,
    }
    (out_dir / "best_config.json").write_text(json.dumps(best_config, indent=2, ensure_ascii=False), encoding="utf-8")

    # curve
    def bsf(vals):
        out = []; cur = float("inf")
        for v in vals:
            cur = min(cur, v); out.append(cur)
        return out
    xl = [t["trial"] for t in trials_llm]; yl = [t["clean_val_loss_mean"] for t in trials_llm]
    xr = [t["trial"] for t in trials_random]; yr = [t["clean_val_loss_mean"] for t in trials_random]
    fig, ax = plt.subplots(figsize=(9.2, 5.4), constrained_layout=True)
    ax.plot(xl, yl, "-o", color="#257de0", lw=1.5, ms=6.5, label="LLM trial clean_val_loss")
    ax.step(xl, bsf(yl), where="post", color="#257de0", lw=2.4, ls="-", alpha=0.75, label="LLM best-so-far")
    ax.plot(xr, yr, "-s", color="#f47230", lw=1.5, ms=6.0, label="random trial clean_val_loss")
    ax.step(xr, bsf(yr), where="post", color="#f47230", lw=2.4, ls="--", alpha=0.8, label="random best-so-far")
    ax.axhline(base_out["clean_val_loss_mean"], color="#666666", ls="--", lw=1.5,
               label=f"baseline clean_val_loss ({base_out['clean_val_loss_mean']:.5f})")
    ax.set_xlabel("trial"); ax.set_ylabel("clean_val_loss (mean of 2 seeds)")
    ax.set_title("HPO v2: LLM vs same-budget random (objective = clean_val_loss)")
    ax.set_xticks(range(1, max(len(xl), len(xr)) + 1)); ax.grid(alpha=0.25, ls="--")
    ax.legend(frameon=False, fontsize=8.3)
    fig.savefig(out_dir / "agent_hpo_v2_curve.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"done: llm_trials={len(trials_llm)} random_trials={len(trials_random)} "
          f"best_llm={llm_best_clean:.6f} best_random={rand_best_clean:.6f} baseline={base_out['clean_val_loss_mean']:.6f} "
          f"llm_calls={llm_calls} llm_errors={llm_errors} total={total_elapsed_end:.1f}s", flush=True)


if __name__ == "__main__":
    main()
