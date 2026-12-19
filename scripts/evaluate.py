#!/usr/bin/env python
"""Evaluate every trained run of an experiment plus the classical baselines on all test suites.
    python scripts/evaluate.py --exp main_k4
Writes results/<exp>.json."""
import argparse, glob, json, os, sys, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))
import numpy as np, torch
torch.set_num_threads(1)
from gpart.env import assignment_metrics
from gpart.graphs import (make_dataset, perturb_edges, real_world_graphs, UNSEEN_FAMILIES, TEST_SEED_BASE)
from gpart.baselines import BASELINES, refine
from gpart.ppo import load_model, evaluate_model, run_policy
from gpart.gap import load_gap, decode

ap = argparse.ArgumentParser()
ap.add_argument("--exp", required=True)
ap.add_argument("--quick", action="store_true", help="smaller suites (debugging)")
args = ap.parse_args()
C = json.load(open(os.path.join(ROOT, "configs", "experiments.json")))
ex = C["experiments"][args.exp]
k, eps, lam = ex["k"], ex["eps"], ex["lam"]
full = args.exp in ("main_k4", "main_k2")
q = 0.25 if args.quick else 1.0
cnt = lambda n: max(int(n * q), 8)


def build_suites():
    S = {"id": make_dataset("id", cnt(200), (24, 64), base=TEST_SEED_BASE, offset=0)}
    if not full:
        return S
    S["size100"] = make_dataset("s100", cnt(100), (100, 100), base=TEST_SEED_BASE, offset=1)
    S["size200"] = make_dataset("s200", cnt(40), (200, 200), base=TEST_SEED_BASE, offset=2)
    for i, fam in enumerate(UNSEEN_FAMILIES):
        S[f"unseen_{fam}"] = make_dataset("u", cnt(60), (24, 64), families=[fam], base=TEST_SEED_BASE, offset=10 + i)
    rng = np.random.default_rng(TEST_SEED_BASE + 20)
    base_graphs = S["id"][:cnt(100)]
    S["noise10"] = [perturb_edges(g, 0.10, rng) for g in base_graphs]
    S["noise20"] = [perturb_edges(g, 0.20, rng) for g in base_graphs]
    S["heavy_weights"] = make_dataset("hw", cnt(100), (24, 64), base=TEST_SEED_BASE, offset=30, heavy_nodes=True)
    real = real_world_graphs(cnt(20))
    for name in ("karate", "lesmis", "davis"):
        S[f"real_{name}"] = [g for g in real if g["family"] == name]
    return S


def summarize(graphs, assigns):
    ms = [assignment_metrics(g["adj"], g["w"], a, k, eps) for g, a in zip(graphs, assigns)]
    out = {key: np.array([m[key] for m in ms]) for key in ("cut_ratio", "imbalance", "over_cap", "phi")}
    out["cost"] = out["cut_ratio"] + lam * out["phi"]
    return out


def agg(per_graph):
    return {key: float(v.mean()) for key, v in per_graph.items()}


def time_per_graph(fn, graphs, reps=30):
    sub = graphs[:reps]
    t = time.perf_counter()
    for g in sub:
        fn(g)
    return (time.perf_counter() - t) / len(sub) * 1000.0     # ms


suites = build_suites()
results = {"exp": args.exp, "k": k, "eps": eps, "lam": lam, "suites": {}, "timing_ms_per_graph": {}, "train_time_s": {}}
rng = np.random.default_rng(0)

# ----- load learned models
runs = {}
for path in sorted(glob.glob(os.path.join(ROOT, "checkpoints", args.exp, "*", "seed*", "model.pt"))):
    method, seed = path.split(os.sep)[-3], int(path.split(os.sep)[-2][4:])
    kind = C["methods"][method]["kind"]
    model, cfg = (load_model(path) if kind == "ppo" else load_gap(path))
    hist = json.load(open(os.path.join(os.path.dirname(path), "history.json")))
    results["train_time_s"].setdefault(method, []).append(hist["train_time_s"])
    runs.setdefault(method, []).append((seed, kind, model, cfg))

for suite, graphs in suites.items():
    R = {}
    for name, fn in BASELINES.items():
        asg = [fn(g, k, eps, rng) for g in graphs]
        R[name] = {"deterministic": True, **{kk: v.tolist() for kk, v in summarize(graphs, asg).items()}}
        if name == "ldg":
            asg_fm = [refine(a, g, k, eps) for a, g in zip(asg, graphs)]
            R["ldg+fm"] = {"deterministic": True, **{kk: v.tolist() for kk, v in summarize(graphs, asg_fm).items()}}
    for method, lst in runs.items():
        rr, rr_fm = [], []
        for seed, kind, model, cfg in lst:
            if kind == "ppo":
                res = evaluate_model(model, graphs, cfg)
                asg = [a[:g["n"]] for a, g in zip(res["assign"], graphs)]
            else:
                asg = decode(model, graphs, cfg)
            rr.append({"seed": seed, **agg(summarize(graphs, asg))})
            if method in ("ppo_gnn", "ppo_mlp"):
                rr_fm.append({"seed": seed, **agg(summarize(graphs, [refine(a, g, k, eps) for a, g in zip(asg, graphs)]))})
        R[method] = {"deterministic": False, "runs": rr}
        if rr_fm:
            R[method + "+fm"] = {"deterministic": False, "runs": rr_fm}
    results["suites"][suite] = R
    print("suite", suite, "done", flush=True)

# ----- runtime (single graph at a time, 1 CPU thread), on the id suite
idg = suites["id"]
T = {name: time_per_graph(lambda g, f=fn: f(g, k, eps, rng), idg) for name, fn in BASELINES.items()}
T["ldg+fm"] = time_per_graph(lambda g: refine(BASELINES["ldg"](g, k, eps), g, k, eps), idg)
for method, lst in runs.items():
    seed, kind, model, cfg = lst[0]
    if kind == "ppo":
        T[method] = time_per_graph(lambda g: run_policy(model, [g], k, eps, cfg.lam, True, cfg.mask_actions), idg)
    else:
        T[method] = time_per_graph(lambda g: decode(model, [g], cfg), idg)
results["timing_ms_per_graph"] = T
n_params = {}
for method, lst in runs.items():
    m = lst[0][2]
    n_params[method] = int(sum(p.numel() for p in m.parameters()))
results["n_params"] = n_params
os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
json.dump(results, open(os.path.join(ROOT, "results", f"{args.exp}.json"), "w"))
print("wrote results/%s.json" % args.exp)
