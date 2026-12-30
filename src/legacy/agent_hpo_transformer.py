"""LLM-policy + tool-layer HPO agent for the hand-written Transformer weight head.

Executes the prompt in docs/ppt/agent11_prompt.md without modifying existing scripts.
Outputs go to results/agent_hpo/.
"""
from __future__ import annotations

import argparse
import csv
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
    _apply_perturb, _trace_features, _compute_J, _residual, X2, Y2,
)
from taskb_b1_weights import _metrics_for_targets
from common import DATA_DIR, PROJECT_ROOT, scene_dir
from taskb_benchmark import X_COMMON, Y_COMMON

OUT = PROJECT_ROOT / "results" / "agent_hpo"
MANIFEST = PROJECT_ROOT / "data" / "sim" / "v1_full" / "trainval60_manifest.json"
V1 = DATA_DIR
VF = DATA_DIR.parent / "v1_full"

SPACE = {
    "lr": [3e-4, 1e-3, 3e-3],
    "d_model": [16, 32, 48],
    "n_layers": [1, 2],
    "n_heads": [2, 4],
    "d_ff": [64, 128, 256],
    "dropout": [0.0, 0.1],
    "loss_w": [0.02, 0.1],
    "epochs": [20, 30, 45],
}
BASELINE = {"lr": 1e-3, "d_model": 32, "n_layers": 2, "n_heads": 4,
            "d_ff": 128, "dropout": 0.0, "loss_w": 0.02, "epochs": 45}
FLOAT_KEYS = {"lr", "dropout", "loss_w"}

SYSTEM_PROMPT = (
    "You are an automatic hyper-parameter optimization (HPO) agent for a small hand-written "
    "Transformer weight head used with differentiable BP on through-wall radar B-scan data. "
    "Objective: minimize validation loss (val_loss) within the remaining trial budget. "
    "Only choose configs from the discrete search space. Prefer diverse configs early and "
    "exploit near the current best later; do not repeat an identical config. "
    "Return ONLY a JSON object: {\"action\":\"NEXT\"|\"STOP\", \"config\":{...}, \"reason\":\"...\"}. "
    "Use action NEXT while remaining_budget > 0; only use STOP if clearly converged."
)


def _sanitize_config(cfg, fallback=BASELINE):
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


def _extract_json(text: str):
    s = text.strip()
    s = re.sub(r"^```(?:json)?\s*", "", s)
    s = re.sub(r"\s*```$", "", s)
    try:
        return json.loads(s)
    except Exception:
        pass
    m = re.search(r"\{.*\}", s, flags=re.S)
    if not m:
        raise ValueError("no JSON object in LLM output")
    return json.loads(m.group(0))


def _loss_batch_w(model, batch, device, loss_w: float):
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


def _train_trial(cfg, train_samples, val_samples, device, seed=20261229, batch_size=16):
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
        init_v = [float(_loss_batch_w(model, val_samples[s:s + 8], device, cfg["loss_w"]).cpu())
                  for s in range(0, len(val_samples), 8)]
        best_val = float(np.mean(init_v)); best_epoch = 0
        best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    log = []
    t0 = time.perf_counter()
    for ep in range(1, cfg["epochs"] + 1):
        model.train(); idx = rng.permutation(len(train_samples)); losses = []
        for s in range(0, len(idx), batch_size):
            batch = [train_samples[j] for j in idx[s:s + batch_size]]
            opt.zero_grad()
            loss = _loss_batch_w(model, batch, device, cfg["loss_w"])
            loss.backward(); opt.step()
            losses.append(float(loss.detach().cpu()))
        model.eval()
        with torch.no_grad():
            vl = [float(_loss_batch_w(model, val_samples[s:s + 8], device, cfg["loss_w"]).cpu())
                  for s in range(0, len(val_samples), 8)]
            vloss = float(np.mean(vl))
        if vloss < best_val:
            best_val = vloss; best_epoch = ep
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        log.append({"epoch": ep, "train_loss": float(np.mean(losses)), "val_loss": vloss})
    model.load_state_dict(best_state); model.eval()
    return model, float(log[-1]["train_loss"]), float(best_val), int(best_epoch), log, time.perf_counter() - t0


def _call_llm(state: dict, key: str, base_url: str, model: str):
    prompt = ("Current HPO state (JSON):\n" + json.dumps(state, ensure_ascii=False)
              + "\n\nReturn the next action JSON now.")
    payload = {
        "model": model,
        "messages": [{"role": "system", "content": SYSTEM_PROMPT},
                     {"role": "user", "content": prompt}],
        "temperature": 0.0, "max_tokens": 500,
    }
    root = base_url.replace("/anthropic", "").rstrip("/")
    t0 = time.perf_counter()
    r = requests.post(root + "/chat/completions",
                      headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"},
                      json=payload, timeout=90)
    elapsed = time.perf_counter() - t0
    r.raise_for_status()
    data = r.json()
    return data["choices"][0]["message"]["content"], elapsed, data.get("model"), prompt, data.get("usage")


def _random_config(rng, best=None):
    if best is not None and rng.random() < 0.5:
        cfg = dict(best)
        keys = [k for k in SPACE if k != "epochs"]
        for k in rng.choice(keys, size=int(rng.integers(1, 3)), replace=False):
            cfg[k] = SPACE[k][int(rng.integers(0, len(SPACE[k])))]
        return cfg
    return {k: SPACE[k][int(rng.integers(0, len(SPACE[k])))] for k in SPACE}


def _eval_clean_v1(model, device):
    model.eval(); entries = []
    for i in [1, 3, 5, 7, 9, 11, 13, 15, 17]:
        e = _prepare_scene_entry("v1", V1, f"scene_{i:04d}")
        scene_p = e["arr"].astype(np.float32).copy()
        resid = _residual(scene_p)
        feat = _trace_features(scene_p, resid)
        J = _compute_J(resid, e["meta"], X_COMMON, Y_COMMON)
        with torch.no_grad():
            w = model(torch.tensor(feat[None], device=device)).cpu().numpy()[0]
        img = np.tensordot(w, J, axes=(0, 0))
        m = _metrics_for_targets(img, e["targets"], e["wall_back"])
        entries.append({"scene": f"scene_{i:04d}", "err_dist_m": m["err_dist_m"]})
    return entries


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-trials", type=int, default=8)
    ap.add_argument("--seed", type=int, default=20261229)
    ap.add_argument("--out-dir", default=str(OUT))
    ap.add_argument("--no-eval-test", action="store_true")
    args = ap.parse_args()
    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    logs_dir = out_dir / "logs"; logs_dir.mkdir(exist_ok=True)
    t_start = time.perf_counter()
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device, flush=True)

    # cached samples (same as train_transformer_weights.py: 32 target train scenes x 6 = 192; 6 val x 3 = 18)
    man = json.loads(MANIFEST.read_text(encoding="utf-8"))
    train_entries = [_prepare_scene_entry("v1_full", VF, s) for s in man["train48"]]
    val_entries = [_prepare_scene_entry("v1_full", VF, s) for s in man["val12"]]
    train_entries = [e for e in train_entries if e["targets"]]
    val_entries = [e for e in val_entries if e["targets"]]
    print("building J cache at 2 cm ...", flush=True)
    train_samples = _make_samples(train_entries, [("clean", 2), ("mild", 2), ("severe", 2)], 50000, X2, Y2)
    val_samples = _make_samples(val_entries, [("clean", 1), ("mild", 1), ("severe", 1)], 70000, X2, Y2)
    print(f"train={len(train_samples)} val={len(val_samples)} cache_elapsed={time.perf_counter()-t_start:.1f}s", flush=True)

    key = os.environ.get("ANTHROPIC_AUTH_TOKEN") or os.environ.get("DEEPSEEK_API_KEY")
    base_url = os.environ.get("ANTHROPIC_BASE_URL", "https://api.deepseek.com/anthropic")
    model_name = os.environ.get("ANTHROPIC_MODEL", "deepseek-chat")
    llm_available = bool(key)

    # baseline reference run (for curve dashed line and README)
    print("baseline reference ...", flush=True)
    _, base_train, base_val, base_epoch, base_log, base_elapsed = _train_trial(BASELINE, train_samples, val_samples, device)
    print(f"baseline val_loss={base_val:.5f} train={base_train:.5f} best_epoch={base_epoch} elapsed={base_elapsed:.1f}s", flush=True)
    with (logs_dir / "baseline_train_log.csv").open("w", newline="", encoding="utf-8-sig") as f:
        wr = csv.DictWriter(f, fieldnames=["epoch", "train_loss", "val_loss"]); wr.writeheader(); wr.writerows(base_log)

    trials = []
    jsonl_records = []
    rng = np.random.default_rng(args.seed + 12345)
    llm_calls = 0; llm_errors = 0
    best = None
    for trial in range(1, args.max_trials + 1):
        rem = args.max_trials - trial + 1
        history = [{"trial": t["trial"], "config": t["config"], "source": t["source"],
                    "train_loss": t["train_loss"], "val_loss": t["val_loss"]} for t in trials]
        state = {"trial": trial, "max_trials": args.max_trials, "remaining_budget": rem,
                 "search_space": SPACE, "baseline_config": BASELINE, "baseline_val_loss": round(base_val, 6),
                 "history": history,
                 "current_best": ({"trial": best["trial"], "config": best["config"], "val_loss": best["val_loss"]}
                                  if best else None)}
        source = "fallback"; cfg = None; reason = ""; raw_resp = None; llm_err = None
        prompt = None; llm_elapsed = 0.0; returned_model = None; usage = None
        if llm_available:
            try:
                raw_resp, llm_elapsed, returned_model, prompt, usage = _call_llm(state, key, base_url, model_name)
                llm_calls += 1
                obj = _extract_json(raw_resp)
                action = str(obj.get("action", "NEXT")).upper()
                reason = str(obj.get("reason", ""))
                if action == "STOP" and trials:
                    jsonl_records.append({"type": "stop", "trial": trial, "response": raw_resp,
                                          "reason": reason, "prompt": prompt, "usage": usage})
                    break
                cfg = _sanitize_config(obj.get("config"))
                if cfg is None:
                    raise ValueError("invalid config from LLM: " + json.dumps(obj.get("config")))
                source = "llm"
            except Exception as e:
                llm_errors += 1
                llm_err = f"{type(e).__name__}: {e}"
                print(f"trial {trial}: LLM failed, fallback: {llm_err}", flush=True)
        if cfg is None:
            # fallback: trial 1 baseline; later random/local (seed fixed)
            if trial == 1:
                cfg = dict(BASELINE); source = "baseline"
            else:
                cfg = _random_config(rng, best["config"] if best else None); source = "fallback"
            reason = reason or "fallback policy"

        _, tr_loss, val_loss, best_epoch, log, elapsed = _train_trial(cfg, train_samples, val_samples, device)
        with (logs_dir / f"trial_{trial:02d}_train_log.csv").open("w", newline="", encoding="utf-8-sig") as f:
            wr = csv.DictWriter(f, fieldnames=["epoch", "train_loss", "val_loss"]); wr.writeheader(); wr.writerows(log)
        rec = {"trial": trial, "source": source, "config": cfg, "train_loss": round(tr_loss, 6),
               "val_loss": round(val_loss, 6), "best_epoch": best_epoch, "elapsed_s": round(elapsed, 2),
               "reason": reason, "llm_model_requested": model_name if llm_available else None,
               "llm_model_returned": returned_model, "llm_elapsed_s": round(llm_elapsed, 2),
               "llm_error": llm_err, "response": raw_resp, "prompt": prompt, "usage": usage}
        trials.append(rec)
        jsonl_records.append({"type": "trial", **rec})
        print(f"trial {trial}: source={source} val={val_loss:.5f} train={tr_loss:.5f} "
              f"cfg={cfg} elapsed={elapsed:.1f}s reason={reason[:80]}", flush=True)
        if best is None or val_loss < best["val_loss"]:
            best = dict(rec)
        if time.perf_counter() - t_start > 1020:  # keep <=20 min
            print("time budget guard reached; stopping trials", flush=True)
            break

    total_elapsed = time.perf_counter() - t_start
    best_config = {
        "best_trial": best["trial"], "best_source": best["source"], "best_config": best["config"],
        "best_val_loss": best["val_loss"], "best_train_loss": best["train_loss"],
        "baseline_config": BASELINE, "baseline_val_loss": round(base_val, 6),
        "trials_run": len(trials), "max_trials": args.max_trials,
        "llm_available": llm_available, "llm_used": llm_calls > 0, "llm_calls": llm_calls,
        "llm_errors": llm_errors, "device": str(device),
        "total_elapsed_s": round(total_elapsed, 1),
        "test_v1_clean_eval": None,
    }
    (out_dir / "best_config.json").write_text(json.dumps(best_config, indent=2, ensure_ascii=False), encoding="utf-8")

    # trials.csv
    fields = ["trial", "source", "val_loss", "train_loss", "best_epoch", "elapsed_s", "reason"] + list(SPACE.keys())
    with (out_dir / "trials.csv").open("w", newline="", encoding="utf-8-sig") as f:
        wr = csv.DictWriter(f, fieldnames=fields)
        wr.writeheader()
        for t in trials:
            row = {k: t.get(k, "") for k in fields}
            row.update({k: t["config"][k] for k in SPACE})
            wr.writerow(row)
    with (out_dir / "trials.jsonl").open("w", encoding="utf-8") as f:
        for r in jsonl_records:
            f.write(json.dumps(r, ensure_ascii=False, default=str) + "\n")

    # optional: retrain best and baseline, evaluate on test_v1 clean 9
    if not args.no_eval_test and (time.perf_counter() - t_start) < 900:
        print("optional test_v1 clean evaluation ...", flush=True)
        best_model, *_ = _train_trial(best["config"], train_samples, val_samples, device)
        base_model, *_ = _train_trial(BASELINE, train_samples, val_samples, device)
        ev_best = _eval_clean_v1(best_model, device)
        ev_base = _eval_clean_v1(base_model, device)
        mb = float(np.mean([e["err_dist_m"] for e in ev_best])) * 100
        mba = float(np.mean([e["err_dist_m"] for e in ev_base])) * 100
        best_config["test_v1_clean_eval"] = {"best_mean_err_cm": round(mb, 2), "baseline_mean_err_cm": round(mba, 2),
                                             "best_per_scene": ev_best, "baseline_per_scene": ev_base}
        (out_dir / "best_config.json").write_text(json.dumps(best_config, indent=2, ensure_ascii=False), encoding="utf-8")
        with (out_dir / "test_v1_clean_eval.csv").open("w", newline="", encoding="utf-8-sig") as f:
            wr = csv.DictWriter(f, fieldnames=["method", "scene", "err_dist_m"])
            wr.writeheader()
            for e in ev_best: wr.writerow({"method": "best_config", **e})
            for e in ev_base: wr.writerow({"method": "baseline_config", **e})
        print(f"test_v1 clean mean err: best={mb:.2f} cm, baseline={mba:.2f} cm", flush=True)

    # curve
    x = [t["trial"] for t in trials]
    y = [t["val_loss"] for t in trials]
    bsf = []; cur = math.inf
    for v in y:
        cur = min(cur, v); bsf.append(cur)
    fig, ax = plt.subplots(figsize=(8.5, 5.0), constrained_layout=True)
    ax.plot(x, y, "-o", color="#257de0", lw=1.6, ms=7, label="trial val_loss")
    ax.step(x, bsf, where="post", color="#f47230", lw=2.0, label="best-so-far")
    ax.axhline(base_val, color="#666666", ls="--", lw=1.4, label=f"baseline val_loss ({base_val:.4f})")
    for t in trials:
        if t["trial"] == best["trial"]:
            ax.annotate(f"best t{t['trial']}: {t['val_loss']:.4f}", (t["trial"], t["val_loss"]),
                        textcoords="offset points", xytext=(26, 18), ha="left", fontsize=8.5, color="#f47230")
    ax.set_xlabel("trial"); ax.set_ylabel("val_loss")
    ax.set_title("HPO Agent for Transformer weight head: val_loss vs trial")
    ax.set_xticks(x); ax.grid(alpha=0.25, ls="--"); ax.legend(frameon=False, fontsize=8.5)
    fig.savefig(out_dir / "agent_hpo_curve.png", dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"done: trials={len(trials)} best_trial={best['trial']} best_val={best['val_loss']:.5f} "
          f"baseline_val={base_val:.5f} llm_calls={llm_calls} llm_errors={llm_errors} "
          f"total={total_elapsed:.1f}s", flush=True)


if __name__ == "__main__":
    main()
