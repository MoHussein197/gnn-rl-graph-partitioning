#!/usr/bin/env python
"""Train one (experiment, method, seed) run.  Usage:
    python scripts/train.py --exp main_k4 --method ppo_gnn --seed 0
Checkpoints/histories go to checkpoints/<exp>/<method>/seed<seed>/."""
import argparse, json, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
import torch
torch.set_num_threads(1)
from gpart.ppo import PPOConfig, train_ppo
from gpart.gap import GAPConfig, train_gap

ap = argparse.ArgumentParser()
ap.add_argument("--exp", required=True)
ap.add_argument("--method", required=True)
ap.add_argument("--seed", type=int, required=True)
ap.add_argument("--iters", type=int, default=None, help="override the iteration budget (debugging)")
ap.add_argument("--config", default=os.path.join(ROOT, "configs", "experiments.json"))
args = ap.parse_args()

C = json.load(open(args.config))
sh, ex, me = C["shared"], C["experiments"][args.exp], C["methods"][args.method]
iters = args.iters or sh["iters"]
out = os.path.join(ROOT, "checkpoints", args.exp, args.method, f"seed{args.seed}")
if me["kind"] == "ppo":
    cfg = PPOConfig(k=ex["k"], eps=ex["eps"], lam=ex["lam"], hidden=sh["hidden"], layers=sh["layers"],
                    use_gnn=me["use_gnn"], use_pool_ctx=me["use_pool_ctx"], mask_actions=me["mask_actions"],
                    iters=iters, batch_graphs=sh["batch_graphs"], lr=sh["lr_ppo"], n_range=tuple(sh["n_range"]))
    train_ppo(cfg, args.seed, out)
else:
    cfg = GAPConfig(k=ex["k"], eps=ex["eps"], lam=ex["lam"], hidden=sh["hidden"], layers=sh["layers"],
                    iters=iters, batch_graphs=sh["batch_graphs"], lr=sh["lr_gap"], n_range=tuple(sh["n_range"]))
    train_gap(cfg, args.seed, out)
print("saved", out)
