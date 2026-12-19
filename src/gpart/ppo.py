"""Masked PPO (clip objective, GAE) for the batched partition environment, plus evaluation."""
from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass, asdict

import numpy as np
import torch

from .env import BatchedPartitionEnv
from .graphs import training_batch, make_dataset, VAL_SEED_BASE
from .models import PartitionPolicy, policy_inputs


@dataclass
class PPOConfig:
    # problem
    k: int = 4
    eps: float = 0.1
    lam: float = 20.0           # weight of the load-balance term in the reward
    rho: float = 1.0            # penalty per infeasible action (only matters without masking)
    mask_actions: bool = True
    # model
    hidden: int = 64
    layers: int = 3
    use_gnn: bool = True
    use_pool_ctx: bool = True
    # optimisation
    iters: int = 500
    batch_graphs: int = 32
    lr: float = 1e-3
    gamma: float = 1.0
    gae_lambda: float = 0.95
    clip: float = 0.2
    epochs: int = 4
    minibatch: int = 256
    ent_coef: float = 0.003
    vf_coef: float = 0.5
    max_grad_norm: float = 0.5
    reward_scale: float = 10.0
    value_norm: bool = True     # normalise critic targets with EMA statistics of the returns
    n_range: tuple = (24, 64)
    # model selection on a held-out validation set
    val_every: int = 25
    val_graphs: int = 64


def _stack(obs_list, key):
    return torch.stack([o[key] for o in obs_list])


@torch.no_grad()
def run_policy(model, graphs, k, eps, lam=20.0, greedy=True, mask_actions=True, device="cpu",
               generator=None):
    """Roll the policy out on a list of graphs. Returns dict of per-graph numpy metric arrays and
    the final assignments."""
    env = BatchedPartitionEnv(graphs, k, eps, lam, mask_actions=mask_actions, device=device)
    obs = env.reset()
    while not env.done:
        logits, _ = model(*policy_inputs(obs))
        if greedy:
            a = logits.argmax(1)
        else:
            a = torch.distributions.Categorical(logits=logits).sample()
        obs, _, _, _ = env.step(a)
    m = {key: val.cpu().numpy() for key, val in env.metrics().items()}
    m["assign"] = env.assign.cpu().numpy()
    return m


def evaluate_model(model, graphs, cfg: PPOConfig, device="cpu", chunk=100, greedy=True):
    model.eval()
    outs = []
    for i in range(0, len(graphs), chunk):
        outs.append(run_policy(model, graphs[i:i + chunk], cfg.k, cfg.eps, cfg.lam, greedy,
                               cfg.mask_actions, device))
    res = {key: np.concatenate([o[key] for o in outs]) for key in outs[0] if key != "assign"}
    res["assign"] = [a for o in outs for a in o["assign"]]
    model.train()
    return res


def train_ppo(cfg: PPOConfig, seed: int, out_dir: str, device="cpu", log=print):
    torch.manual_seed(seed)
    np.random.seed(seed)
    os.makedirs(out_dir, exist_ok=True)
    model = PartitionPolicy(cfg.k, cfg.hidden, cfg.layers, cfg.use_gnn, cfg.use_pool_ctx).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    val_graphs = make_dataset("val", cfg.val_graphs, cfg.n_range, base=VAL_SEED_BASE)
    best_val, best_state, history = -1e9, None, []
    t0 = time.time()
    vmu, vsd = 0.0, 1.0

    for it in range(cfg.iters):
        graphs = training_batch(seed, it, cfg.batch_graphs, cfg.n_range)
        env = BatchedPartitionEnv(graphs, cfg.k, cfg.eps, cfg.lam, cfg.rho, cfg.mask_actions, device)
        obs = env.reset()
        buf = {"obs": [], "act": [], "logp": [], "val": [], "rew": []}
        with torch.no_grad():
            while not env.done:
                logits, v = model(*policy_inputs(obs))
                dist = torch.distributions.Categorical(logits=logits)
                a = dist.sample()
                buf["obs"].append({k_: obs[k_] for k_ in ("x", "cur", "ctx", "mask", "progress", "loads_norm")})
                buf["act"].append(a)
                buf["logp"].append(dist.log_prob(a))
                buf["val"].append(v * vsd + vmu)
                obs, r, _, _ = env.step(a)
                buf["rew"].append(r * cfg.reward_scale)
        T = len(buf["rew"])
        rew, val = torch.stack(buf["rew"]), torch.stack(buf["val"])      # [T, B]
        adv = torch.zeros_like(rew)
        last = torch.zeros(env.B, device=device)
        for t in reversed(range(T)):
            nxt_v = val[t + 1] if t + 1 < T else torch.zeros(env.B, device=device)
            delta = rew[t] + cfg.gamma * nxt_v - val[t]
            last = delta + cfg.gamma * cfg.gae_lambda * last
            adv[t] = last
        ret = adv + val
        mu_used, sd_used = vmu, vsd
        if cfg.value_norm:
            bm, bs = ret.mean().item(), ret.std().item() + 1e-6
            vmu, vsd = (bm, bs) if it == 0 else (0.9 * vmu + 0.1 * bm, 0.9 * vsd + 0.1 * bs)
            mu_used, sd_used = vmu, vsd
            # value predictions were made with the old statistics -> targets use the new ones
        else:
            mu_used, sd_used = 0.0, 1.0
        # flatten rollout
        flat = {k_: torch.cat([o[k_] for o in buf["obs"]]) for k_ in ("x", "cur", "ctx", "mask", "progress", "loads_norm")}
        bidx = torch.arange(env.B, device=device).repeat(T)
        act, logp_old = torch.cat(buf["act"]), torch.cat(buf["logp"])
        adv_f, ret_f = adv.reshape(-1), ((ret - mu_used) / sd_used).reshape(-1)
        adv_f = (adv_f - adv_f.mean()) / (adv_f.std() + 1e-8)
        M = T * env.B
        stats = {}
        for _ in range(cfg.epochs):
            perm = torch.randperm(M, device=device)
            for s in range(0, M, cfg.minibatch):
                idx = perm[s:s + cfg.minibatch]
                b = bidx[idx]
                logits, v = model(env.A_norm[b], flat["x"][idx], flat["cur"][idx], flat["ctx"][idx],
                                  flat["mask"][idx], env.valid[b], flat["progress"][idx],
                                  flat["loads_norm"][idx])
                dist = torch.distributions.Categorical(logits=logits)
                logp = dist.log_prob(act[idx])
                ratio = torch.exp(logp - logp_old[idx])
                pg = -torch.min(ratio * adv_f[idx], torch.clamp(ratio, 1 - cfg.clip, 1 + cfg.clip) * adv_f[idx]).mean()
                vl = 0.5 * (v - ret_f[idx]).pow(2).mean()
                ent = dist.entropy().mean()
                loss = pg + cfg.vf_coef * vl - cfg.ent_coef * ent
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
                opt.step()
                stats = {"pg": pg.item(), "vl": vl.item(), "ent": ent.item()}
        m = env.metrics()
        rec = {"it": it, "train_return": float(m["return"].mean()), "train_cut": float(m["cut_ratio"].mean()),
               "train_imb": float(m["imbalance"].mean()), **stats, "time": time.time() - t0}
        if (it + 1) % cfg.val_every == 0 or it == cfg.iters - 1:
            vr = evaluate_model(model, val_graphs, cfg, device)
            rec["val_return"] = float(vr["return"].mean())
            rec["val_cut"] = float(vr["cut_ratio"].mean())
            rec["val_imb"] = float(vr["imbalance"].mean())
            if rec["val_return"] > best_val:
                best_val = rec["val_return"]
                best_state = {k_: v_.detach().clone() for k_, v_ in model.state_dict().items()}
                rec["best"] = True
            log(f"[seed {seed}] it {it+1}/{cfg.iters} train_ret {rec['train_return']:.3f} cut {rec['train_cut']:.3f} "
                f"| val_ret {rec['val_return']:.3f} cut {rec['val_cut']:.3f} imb {rec['val_imb']:.3f} "
                f"| {rec['time']:.0f}s")
        history.append(rec)

    train_time = time.time() - t0
    torch.save({"state_dict": best_state, "cfg": asdict(cfg), "seed": seed}, os.path.join(out_dir, "model.pt"))
    with open(os.path.join(out_dir, "history.json"), "w") as f:
        json.dump({"cfg": asdict(cfg), "seed": seed, "train_time_s": train_time, "history": history,
                   "best_val_return": best_val}, f)
    model.load_state_dict(best_state)
    return model


def load_model(path, device="cpu"):
    ck = torch.load(path, map_location=device)
    cfg = PPOConfig(**{**ck["cfg"], "n_range": tuple(ck["cfg"]["n_range"])})
    model = PartitionPolicy(cfg.k, cfg.hidden, cfg.layers, cfg.use_gnn, cfg.use_pool_ctx).to(device)
    model.load_state_dict(ck["state_dict"])
    model.eval()
    return model, cfg
