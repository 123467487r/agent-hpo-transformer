"""Train a hand-written lightweight Transformer weight head for differentiable BP.

Design
------
Input per scene : 60 traces x 12 hand-crafted trace features (from raw/perturbed scene)
Model           : feature Linear(12->32) + sinusoidal positional encoding
                  -> N x hand-written Pre-LN Transformer encoder layers
                     (multi-head self-attention over 60 trace tokens + FFN)
                  -> per-trace logit -> bounded weights w_i = 1 + 0.5*tanh(logit)
Output image    : I(x,d) = sum_i w_i * J_i(x,d), J_i = precomputed single-trace BP maps
Loss            : same as B1 MLP: Gaussian soft label at geometric front surface(s),
                  local-window cosine shape + energy fraction + 0.02*(w-1)^2
Data            : v1_full train48 (target scenes: 16 single + 16 double; 16 empty excluded
                  from supervised loss), val12 (6 target val used for early stopping),
                  tests: v1 9, v3 5, v1_full OOD smoke (0193 single, 0209 double,
                  0223/0236 empty).

Usage:
    python scripts/train_transformer_weights.py --smoke
    python scripts/train_transformer_weights.py --epochs 60 --n-layers 2
"""
from __future__ import annotations

import argparse
import csv
import gc
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from common import PROJECT_ROOT, DATA_DIR, scene_dir
from taskb_b1_weights import (
    _apply_perturb, _trace_features, _compute_J, _residual, _prepare_scene_entry,
    _metrics_for_targets, X2, Y2, TEST_MODES,
)
from taskb_benchmark import X_COMMON, Y_COMMON

OUT_DIR = PROJECT_ROOT / "results" / "benchmarks" / "taskB" / "b1_transformer"
V1 = DATA_DIR
V3 = DATA_DIR.parent / "v3" / "v3_combined"
VF = DATA_DIR.parent / "v1_full"
MANIFEST = VF / "trainval60_manifest.json"


# --------------------------------------------------------------------------
# hand-written Transformer encoder
# --------------------------------------------------------------------------
class MultiHeadSelfAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.0):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, return_attn: bool = False):
        B, N, D = x.shape
        q = self.q_proj(x).view(B, N, self.n_heads, self.d_k).transpose(1, 2)  # B,H,N,dh
        k = self.k_proj(x).view(B, N, self.n_heads, self.d_k).transpose(1, 2)
        v = self.v_proj(x).view(B, N, self.n_heads, self.d_k).transpose(1, 2)
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_k)    # B,H,N,N
        attn = torch.softmax(scores, dim=-1)
        attn_drop = self.dropout(attn)
        out = torch.matmul(attn_drop, v)                                       # B,H,N,dh
        out = out.transpose(1, 2).contiguous().view(B, N, D)
        out = self.out_proj(out)
        return (out, attn) if return_attn else out


class TransformerEncoderLayer(nn.Module):
    """Pre-LN encoder layer: x + Attn(LN(x)); x + FFN(LN(x))."""
    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = MultiHeadSelfAttention(d_model, n_heads, dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, d_ff), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(d_ff, d_model),
        )
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor, return_attn: bool = False):
        a, attn = self.attn(self.norm1(x), return_attn=True)
        x = x + self.dropout(a)
        x = x + self.dropout(self.ffn(self.norm2(x)))
        return (x, attn) if return_attn else x


class TraceTransformerWeightHead(nn.Module):
    """60 trace tokens -> per-trace bounded weights."""
    def __init__(self, n_tokens: int = 60, n_feat: int = 12, d_model: int = 32,
                 n_heads: int = 4, n_layers: int = 2, d_ff: int = 128,
                 dropout: float = 0.0):
        super().__init__()
        self.n_tokens = n_tokens
        self.d_model = d_model
        self.embed = nn.Linear(n_feat, d_model)
        # sinusoidal positional encoding (fixed, not learned)
        pe = torch.zeros(1, n_tokens, d_model)
        pos = torch.arange(0, n_tokens, dtype=torch.float32).unsqueeze(1)
        div = torch.exp(torch.arange(0, d_model, 2, dtype=torch.float32) * (-math.log(10000.0) / d_model))
        pe[0, :, 0::2] = torch.sin(pos * div)
        pe[0, :, 1::2] = torch.cos(pos * div)
        self.register_buffer("pe", pe)
        self.layers = nn.ModuleList([
            TransformerEncoderLayer(d_model, n_heads, d_ff, dropout) for _ in range(n_layers)
        ])
        self.norm_out = nn.LayerNorm(d_model)
        self.out = nn.Linear(d_model, 1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, feat: torch.Tensor, return_attn: bool = False):
        # feat: B,60,12
        x = self.embed(feat) + self.pe[:, :feat.shape[1], :]
        attns = []
        for layer in self.layers:
            x, attn = layer(x, return_attn=True)
            attns.append(attn)
        logits = self.out(self.norm_out(x)).squeeze(-1)       # B,60
        w = 1.0 + 0.5 * torch.tanh(logits)                    # [0.5, 1.5]
        if return_attn:
            return w, attns[-1]
        return w


class MLPWeightHead(nn.Module):
    """Same MLP baseline as B1 (for same-data comparison)."""
    def __init__(self, n_feat: int = 12, hidden: int = 32):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n_feat, hidden), nn.ReLU(),
                                 nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, 1))
        nn.init.zeros_(self.net[-1].bias)
        nn.init.normal_(self.net[-1].weight, mean=0.0, std=0.01)

    def forward(self, feat):
        logits = self.net(feat).squeeze(-1)
        return 1.0 + 0.5 * torch.tanh(logits)


# --------------------------------------------------------------------------
# data preparation
# --------------------------------------------------------------------------
def _make_samples(entries, counts, base_seed, grid_x, grid_y):
    samples = []
    for ei, e in enumerate(entries):
        if not e["targets"]:
            continue
        for mode, count in counts:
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
                    "entry": e, "mode": mode, "seed": seed,
                    "features": feat, "J": J.astype(np.float16), "G": G.reshape(-1),
                    "loc": loc.reshape(-1),
                    "x_grid": Xg.reshape(-1).astype(np.float32),
                    "y_grid": Yg.reshape(-1).astype(np.float32),
                })
    return samples


def _loss_batch(model, batch, device):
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
    loss_w = ((w - 1.0) ** 2).mean()
    return loss_cos + 1.0 * loss_energy + 0.02 * loss_w


def train_one(model, train_samples, val_samples, epochs, batch_size, lr, seed, device, name):
    torch.manual_seed(seed); np.random.seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-4)
    rng = np.random.default_rng(seed)
    model.eval()
    with torch.no_grad():
        init_v = []
        for s in range(0, len(val_samples), 8):
            init_v.append(float(_loss_batch(model, val_samples[s:s + 8], device).cpu()))
        best_val = float(np.mean(init_v)); best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    print(f"[{name}] initial val_loss={best_val:.4f}")
    log = []
    for ep in range(1, epochs + 1):
        model.train(); idx = rng.permutation(len(train_samples)); losses = []
        for s in range(0, len(idx), batch_size):
            batch = [train_samples[j] for j in idx[s:s + batch_size]]
            opt.zero_grad(); loss = _loss_batch(model, batch, device); loss.backward(); opt.step()
            losses.append(float(loss.detach().cpu()))
        model.eval()
        with torch.no_grad():
            vl = [float(_loss_batch(model, val_samples[s:s + 8], device).cpu()) for s in range(0, len(val_samples), 8)]
            vloss = float(np.mean(vl))
        if vloss < best_val:
            best_val = vloss; best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        log.append({"epoch": ep, "train_loss": round(float(np.mean(losses)), 5), "val_loss": round(vloss, 5)})
        if ep == 1 or ep % 10 == 0:
            print(f"[{name}] epoch {ep:3d} train_loss={np.mean(losses):.4f} val_loss={vloss:.4f}")
    model.load_state_dict(best_state); model.eval()
    return model, log, best_val


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="use a few existing scenes and 1 sample/mode for a quick check")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=20261229)
    ap.add_argument("--models", default="transformer,mlp")
    ap.add_argument("--d-model", type=int, default=32)
    ap.add_argument("--n-heads", type=int, default=4)
    ap.add_argument("--n-layers", type=int, default=2)
    ap.add_argument("--d-ff", type=int, default=128)
    ap.add_argument("--out-dir", default=str(OUT_DIR))
    args = ap.parse_args()

    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device)
    t0 = time.perf_counter()

    if args.smoke:
        train_scenes = ["scene_0001", "scene_0005", "scene_0061", "scene_0065"]
        val_scenes = ["scene_0121", "scene_0125"]
        test_sets = {"smoke_v1": [("v1", V1, "scene_0001")]}
        counts = [("clean", 1), ("mild", 1), ("severe", 1)]
    else:
        man = json.loads(MANIFEST.read_text(encoding="utf-8"))
        train_scenes = man["train48"]
        val_scenes = man["val12"]
        test_sets = {
            "test_v1": [("v1", V1, f"scene_{i:04d}") for i in [1, 3, 5, 7, 9, 11, 13, 15, 17]],
            "test_v3": [("v3", V3, f"scene_{i:04d}") for i in [1, 5, 7, 9, 13]],
            "test_ood_smoke": [("v1_full", VF, s) for s in ["scene_0193", "scene_0209", "scene_0223", "scene_0236"]],
        }
        counts = [("clean", 2), ("mild", 2), ("severe", 2)]

    print("preparing scenes ...")
    train_entries = [_prepare_scene_entry("v1_full", VF, s) for s in train_scenes]
    val_entries = [_prepare_scene_entry("v1_full", VF, s) for s in val_scenes]
    train_entries = [e for e in train_entries if e["targets"]]
    val_entries = [e for e in val_entries if e["targets"]]
    print(f"train target scenes={len(train_entries)}/{len(train_scenes)}, val target scenes={len(val_entries)}/{len(val_scenes)}")

    train_samples = _make_samples(train_entries, counts, 50000, X2, Y2)
    val_samples = _make_samples(val_entries, [("clean", 1), ("mild", 1), ("severe", 1)], 70000, X2, Y2)
    print(f"train samples={len(train_samples)} val samples={len(val_samples)} J={train_samples[0]['J'].shape} elapsed={time.perf_counter()-t0:.1f}s", flush=True)

    models = {}
    logs = {}
    best_vals = {}
    for name in [m.strip() for m in args.models.split(",") if m.strip()]:
        if name == "transformer":
            model = TraceTransformerWeightHead(n_tokens=60, n_feat=train_samples[0]["features"].shape[1],
                                               d_model=args.d_model, n_heads=args.n_heads,
                                               n_layers=args.n_layers, d_ff=args.d_ff).to(device)
        elif name == "mlp":
            model = MLPWeightHead(n_feat=train_samples[0]["features"].shape[1]).to(device)
        else:
            raise ValueError(name)
        n_param = sum(p.numel() for p in model.parameters())
        print(f"[{name}] parameters={n_param}")
        model, log, best_val = train_one(model, train_samples, val_samples, args.epochs,
                                         args.batch_size, args.lr, args.seed, device, name)
        torch.save(model.state_dict(), out_dir / f"{name}.pt")
        with (out_dir / f"{name}_training_log.csv").open("w", newline="", encoding="utf-8-sig") as f:
            wr = csv.DictWriter(f, fieldnames=["epoch", "train_loss", "val_loss"]); wr.writeheader(); wr.writerows(log)
        # save architecture info
        info = {"name": name, "n_params": n_param, "d_model": args.d_model, "n_heads": args.n_heads,
                "n_layers": args.n_layers, "d_ff": args.d_ff, "epochs": args.epochs,
                "best_val_loss": round(best_val, 5), "train_samples": len(train_samples),
                "val_samples": len(val_samples), "train_scenes": len(train_entries), "val_scenes": len(val_entries)}
        (out_dir / f"{name}_model_info.json").write_text(json.dumps(info, indent=2, ensure_ascii=False), encoding="utf-8")
        models[name] = model; logs[name] = log; best_vals[name] = best_val

    # free cached training J maps before 1 cm-grid evaluation
    del train_samples, val_samples
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # ---------------- evaluation on 1 cm grid ----------------
    print("evaluating on 1 cm grid ...", flush=True)
    eval_rows = []; weight_rows = []; eval_counter = 0
    methods = [("fixed mean+BP Snell", None)] + [(f"{n} weights + mean+BP Snell", n) for n in models]
    for set_name, entries in test_sets.items():
        for ds, ddir, sc in entries:
            e = _prepare_scene_entry(ds, ddir, sc)
            for mode in TEST_MODES:
                eval_counter += 1
                if mode == "clean":
                    scene_p = e["arr"].astype(np.float32).copy()
                else:
                    seed = 90000 + eval_counter * 37 + {"mild": 0, "severe": 500}[mode]
                    scene_p = _apply_perturb(e["arr"], e["meta"], mode, seed)
                resid = _residual(scene_p)
                feat = _trace_features(scene_p, resid)
                J = _compute_J(resid, e["meta"], X_COMMON, Y_COMMON)
                imgs = {"fixed mean+BP Snell": J.sum(axis=0)}
                weights = {"fixed mean+BP Snell": np.ones(J.shape[0])}
                ft = torch.tensor(feat[None], device=device)
                for name, model in models.items():
                    with torch.no_grad():
                        w = model(ft).cpu().numpy()[0]
                    imgs[f"{name} weights + mean+BP Snell"] = np.tensordot(w, J, axes=(0, 0))
                    weights[f"{name} weights + mean+BP Snell"] = w
                for method, img in imgs.items():
                    m = _metrics_for_targets(img, e["targets"], e["wall_back"])
                    eval_rows.append({
                        "test_set": set_name, "dataset": ds, "scene": sc, "n_targets": len(e["targets"]),
                        "mode": mode, "method": method,
                        "err_dist_m": m["err_dist_m"], "err_x_m": m["err_x_m"], "err_y_m": m["err_y_m"],
                        "err_t1_m": m.get("err_t1_m", ""), "err_t2_m": m.get("err_t2_m", ""),
                        "err_max_target_m": m.get("err_max_target_m", ""),
                        "FWHM_x_m": m["FWHM_x_m"], "FWHM_y_m": m["FWHM_y_m"],
                        "SLL_dB": m["SLL_dB"], "SCR_dB": m["SCR_dB"],
                        "peak_x_m": m["peak_x_m"], "peak_y_m": m["peak_y_m"],
                    })
                    ww = weights[method]
                    weight_rows.append({"test_set": set_name, "scene": sc, "mode": mode, "method": method,
                                        "w_mean": round(float(np.mean(ww)), 4), "w_std": round(float(np.std(ww)), 4),
                                        "w_min": round(float(np.min(ww)), 4), "w_max": round(float(np.max(ww)), 4)})

    ef = ["test_set", "dataset", "scene", "n_targets", "mode", "method", "err_dist_m", "err_x_m", "err_y_m",
          "err_t1_m", "err_t2_m", "err_max_target_m", "FWHM_x_m", "FWHM_y_m", "SLL_dB", "SCR_dB", "peak_x_m", "peak_y_m"]
    with (out_dir / "eval_metrics.csv").open("w", newline="", encoding="utf-8-sig") as f:
        wr = csv.DictWriter(f, fieldnames=ef); wr.writeheader(); wr.writerows(eval_rows)
    wf = ["test_set", "scene", "mode", "method", "w_mean", "w_std", "w_min", "w_max"]
    with (out_dir / "weight_stats.csv").open("w", newline="", encoding="utf-8-sig") as f:
        wr = csv.DictWriter(f, fieldnames=wf); wr.writeheader(); wr.writerows(weight_rows)

    summ = []
    for ts in test_sets:
        for mode in TEST_MODES:
            for method, _ in methods:
                rs = [r for r in eval_rows if r["test_set"] == ts and r["mode"] == mode and r["method"] == method]
                if not rs:
                    continue
                errs = np.array([float(r["err_dist_m"]) for r in rs if r["err_dist_m"] not in ("", None)])
                scr = np.array([float(r["SCR_dB"]) for r in rs if r["SCR_dB"] not in ("", None) and int(r["n_targets"]) <= 1])
                summ.append({"test_set": ts, "mode": mode, "method": method, "n": len(rs), "n_err": len(errs),
                             "err_mean_cm": round(float(errs.mean()) * 100, 2) if len(errs) else "",
                             "err_median_cm": round(float(np.median(errs)) * 100, 2) if len(errs) else "",
                             "err_max_cm": round(float(errs.max()) * 100, 2) if len(errs) else "",
                             "SCR_mean_dB": round(float(scr.mean()), 2) if len(scr) else ""})
    with (out_dir / "summary.csv").open("w", newline="", encoding="utf-8-sig") as f:
        wr = csv.DictWriter(f, fieldnames=["test_set", "mode", "method", "n", "n_err", "err_mean_cm",
                                          "err_median_cm", "err_max_cm", "SCR_mean_dB"]); wr.writeheader(); wr.writerows(summ)
    print("\nSummary:")
    for r in summ:
        print(f"  {r['test_set']:15s} {r['mode']:6s} {r['method']:34s} err_mean={r['err_mean_cm']} max={r['err_max_cm']} SCR={r['SCR_mean_dB']}")
    print(f"done in {time.perf_counter()-t0:.1f}s; saved to {out_dir}")


if __name__ == "__main__":
    main()
