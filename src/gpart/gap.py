"""GNN-based, non-RL baseline: unsupervised differentiable partitioning in the spirit of GAP
(Nazi et al., 2019). A GraphSAGE network maps every node to a soft assignment P in R^{n x k};
it is trained with the relaxed objective

    loss = E[cut ratio](P) + lam * Var_j( (sum_i w_i P_ij) / avg )

(the same two terms and the same lam as the RL reward) and decoded with argmax followed by the
same capacity repair used for the classical baselines. Node inputs: normalised weight / degree and
the first `pe_dim` non-trivial Laplacian eigenvectors (random sign flips during training) -- the
latter are needed to break symmetry, and make this baseline partly 'spectral'.
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, asdict

import numpy as np
import torch
import torch.nn as nn

from .baselines import _repair, capacity
from .graphs import training_batch, make_dataset, VAL_SEED_BASE
from .models import SAGELayer


@dataclass
class GAPConfig:
    k: int = 4
    eps: float = 0.1
    lam: float = 20.0
    hidden: int = 64
    layers: int = 3
    pe_dim: int = 8
    iters: int = 500
    batch_graphs: int = 32
    lr: float = 1e-3
    n_range: tuple = (24, 64)
    val_every: int = 25
    val_graphs: int = 64


class GAPNet(nn.Module):
    def __init__(self, k, pe_dim, hidden, layers):
        super().__init__()
        self.inp = nn.Linear(2 + pe_dim, hidden)
        self.layers = nn.ModuleList([SAGELayer(hidden) for _ in range(layers)])
        self.out = nn.Sequential(nn.Linear(hidden, hidden), nn.ReLU(), nn.Linear(hidden, k))

    def forward(self, A_norm, feats):
        h = torch.relu(self.inp(feats))
        for layer in self.layers:
            h = layer(h, A_norm)
        return torch.softmax(self.out(h), dim=-1)


def prepare_batch(graphs, pe_dim, random_sign=False, rng=None, device="cpu"):
    B, N = len(graphs), max(g["n"] for g in graphs)
    A = np.zeros((B, N, N), np.float32)
    w = np.zeros((B, N), np.float32)
    valid = np.zeros((B, N), np.float32)
    pe = np.zeros((B, N, pe_dim), np.float32)
    for b, g in enumerate(graphs):
        n = g["n"]
        A[b, :n, :n] = g["adj"]
        w[b, :n] = g["w"]
        valid[b, :n] = 1
        L = np.diag(g["adj"].sum(1)) - g["adj"]
        _, vecs = np.linalg.eigh(L + 1e-9 * np.eye(n))
        m = min(pe_dim, n - 1)
        vv = vecs[:, 1:1 + m]
        if random_sign:
            vv = vv * rng.choice([-1.0, 1.0], size=(1, m))
        pe[b, :n, :m] = vv * np.sqrt(n)
    t = lambda x: torch.as_tensor(x, device=device)
    A, w, valid, pe = t(A), t(w), t(valid), t(pe)
    deg = A.sum(2)
    n_nodes = valid.sum(1, keepdim=True)
    w_norm = w / (w.sum(1, keepdim=True) / n_nodes) * valid
    d_norm = deg / (deg.sum(1, keepdim=True) / n_nodes).clamp(min=1e-6) * valid
    feats = torch.cat([w_norm[:, :, None], d_norm[:, :, None], pe], dim=2)
    A_norm = A / deg.clamp(min=1e-6)[:, :, None]
    return A, A_norm, w, valid, feats


def relaxed_loss(P, A, w, valid, k, lam):
    P = P * valid[:, :, None]
    WE = (A.sum((1, 2)) / 2).clamp(min=1e-6)
    # expected cut: 0.5 * sum_ij A_ij * (1 - sum_p P_ip P_jp)
    same = torch.einsum("bik,bjk->bij", P, P)
    exp_cut = 0.5 * (A * (1.0 - same)).sum((1, 2)) / WE
    loads = torch.einsum("bn,bnk->bk", w, P)
    avg = (w.sum(1) / k)[:, None]
    phi = (((loads - loads.sum(1, keepdim=True) / k) / avg) ** 2).mean(1)
    return (exp_cut + lam * phi).mean(), exp_cut.mean().item(), phi.mean().item()


@torch.no_grad()
def decode(model, graphs, cfg, device="cpu"):
    model.eval()
    A, A_norm, w, valid, feats = prepare_batch(graphs, cfg.pe_dim, device=device)
    P = model(A_norm, feats)
    model.train()
    out = []
    for b, g in enumerate(graphs):
        n = g["n"]
        a = P[b, :n].argmax(1).cpu().numpy()
        a = _repair(a, g["adj"], g["w"], cfg.k, capacity(g["w"], cfg.k, cfg.eps))
        out.append(a)
    return out


def _score(graphs, assigns, cfg):
    from .env import assignment_metrics
    ms = [assignment_metrics(g["adj"], g["w"], a, cfg.k, cfg.eps) for g, a in zip(graphs, assigns)]
    return np.mean([m["cut_ratio"] for m in ms]), np.mean([m["imbalance"] for m in ms])


def train_gap(cfg: GAPConfig, seed: int, out_dir: str, device="cpu", log=print):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    os.makedirs(out_dir, exist_ok=True)
    model = GAPNet(cfg.k, cfg.pe_dim, cfg.hidden, cfg.layers).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    val_graphs = make_dataset("val", cfg.val_graphs, cfg.n_range, base=VAL_SEED_BASE)
    best, best_state, history, t0 = 1e9, None, [], time.time()
    for it in range(cfg.iters):
        graphs = training_batch(seed, it, cfg.batch_graphs, cfg.n_range)
        A, A_norm, w, valid, feats = prepare_batch(graphs, cfg.pe_dim, True, rng, device)
        P = model(A_norm, feats)
        loss, ecut, phi = relaxed_loss(P, A, w, valid, cfg.k, cfg.lam)
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        rec = {"it": it, "loss": loss.item(), "exp_cut": ecut, "phi": phi, "time": time.time() - t0}
        if (it + 1) % cfg.val_every == 0 or it == cfg.iters - 1:
            cut, imb = _score(val_graphs, decode(model, val_graphs, cfg, device), cfg)
            rec.update(val_cut=float(cut), val_imb=float(imb))
            # same selection criterion as PPO: cut + lam * (imbalance-driven variance proxy)
            crit = cut + cfg.lam * (imb / 2) ** 2
            if crit < best:
                best, best_state = crit, {k_: v.detach().clone() for k_, v in model.state_dict().items()}
            log(f"[gap seed {seed}] it {it+1}/{cfg.iters} loss {loss.item():.3f} | val cut {cut:.3f} imb {imb:.3f}")
        history.append(rec)
    torch.save({"state_dict": best_state, "cfg": asdict(cfg), "seed": seed}, os.path.join(out_dir, "model.pt"))
    with open(os.path.join(out_dir, "history.json"), "w") as f:
        json.dump({"cfg": asdict(cfg), "seed": seed, "train_time_s": time.time() - t0, "history": history}, f)
    model.load_state_dict(best_state)
    return model


def load_gap(path, device="cpu"):
    ck = torch.load(path, map_location=device)
    cfg = GAPConfig(**{**ck["cfg"], "n_range": tuple(ck["cfg"]["n_range"])})
    model = GAPNet(cfg.k, cfg.pe_dim, cfg.hidden, cfg.layers).to(device)
    model.load_state_dict(ck["state_dict"])
    model.eval()
    return model, cfg
