#!/usr/bin/env python
"""Aggregate results/*.json into tables (results/tables.json, results/tables.md) and figures (docs/figures)."""
import glob, json, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

FIG = os.path.join(ROOT, "docs", "figures")
os.makedirs(FIG, exist_ok=True)
NAMES = {"random": "Random (feasible)", "ldg": "LDG streaming greedy", "spectral": "Spectral bisection",
         "spectral_fm": "Spectral + FM refinement", "ldg+fm": "LDG + FM refinement",
         "gap": "GAP-style GNN (non-RL)", "ppo_mlp": "PPO, no GNN (MLP encoder)",
         "ppo_gnn": "GNN + PPO (proposed)", "ppo_noctx": "Ablation: no partition-pool context",
         "ppo_nomask": "Ablation: no action masking", "ppo_gnn+fm": "GNN + PPO + FM refinement",
         "ppo_mlp+fm": "PPO no-GNN + FM refinement"}
COL = {"random": "#9a9a9a", "ldg": "#c9a227", "spectral": "#6aa0c8", "spectral_fm": "#1f5f99", "ldg+fm": "#d9824a",
       "gap": "#5aa55a", "ppo_mlp": "#b57edc", "ppo_gnn": "#d62728", "ppo_noctx": "#e89a9a", "ppo_nomask": "#f2c1c1",
       "ppo_gnn+fm": "#8c1c1c", "ppo_mlp+fm": "#6b3d8c"}
METRICS = ["cut_ratio", "imbalance", "over_cap", "cost"]


def load(exp):
    p = os.path.join(ROOT, "results", f"{exp}.json")
    return json.load(open(p)) if os.path.exists(p) else None


def stat(entry, metric, rng=np.random.default_rng(0)):
    """(mean, spread, kind): learned -> mean/std over seeds; deterministic -> mean / 95% bootstrap half-width over graphs."""
    if entry["deterministic"]:
        v = np.asarray(entry[metric])
        boots = [rng.choice(v, len(v)).mean() for _ in range(300)]
        return float(v.mean()), float((np.percentile(boots, 97.5) - np.percentile(boots, 2.5)) / 2), "ci"
    v = np.array([r[metric] for r in entry["runs"]])
    return float(v.mean()), float(v.std(ddof=1) if len(v) > 1 else 0.0), "std"


def fmt(m, s, kind, d=3):
    return f"{m:.{d}f} ± {s:.{d}f}" + ("*" if kind == "ci" else "")


ORDER = ["random", "ldg", "spectral", "spectral_fm", "ldg+fm", "gap", "ppo_mlp", "ppo_gnn", "ppo_noctx", "ppo_nomask",
         "ppo_mlp+fm", "ppo_gnn+fm"]
tables, md = {}, []

for exp in ("main_k4", "main_k2"):
    R = load(exp)
    if R is None:
        continue
    tables[exp] = {}
    for suite, S in R["suites"].items():
        tables[exp][suite] = {}
        for m in ORDER:
            if m in S:
                tables[exp][suite][m] = {met: stat(S[m], met)[:2] for met in METRICS}
    md.append(f"## {exp} (k={R['k']}, eps={R['eps']}, lambda={R['lam']})\n")
    md.append("`*` = deterministic method: mean ± half-width of the 95% bootstrap CI over test graphs. "
              "Learned methods: mean ± std over independent training seeds.\n")
    for suite, S in R["suites"].items():
        md.append(f"### {suite}\n\n| Method | Cut ratio ↓ | Imbalance ↓ | Over-cap rate ↓ | Cost J ↓ |\n|---|---|---|---|---|")
        for m in ORDER:
            if m in S:
                cells = [fmt(*stat(S[m], met)) for met in METRICS]
                md.append(f"| {NAMES[m]} | " + " | ".join(cells) + " |")
        md.append("")
    md.append("Runtime (ms per graph, single CPU thread, n in [24,64]) and training time (s per run):\n")
    md.append("| Method | ms / graph | train s / run (mean) | #params |\n|---|---|---|---|")
    for m in ORDER:
        if m in R["timing_ms_per_graph"]:
            tt = np.mean(R["train_time_s"][m]) if m in R["train_time_s"] else float("nan")
            md.append(f"| {NAMES[m]} | {R['timing_ms_per_graph'][m]:.1f} | {tt:.0f} | {R['n_params'].get(m, '-')} |")
    md.append("")


def bar_suite(exp, suites, fname, title, methods):
    R = load(exp)
    if R is None:
        return
    suites = [s for s in suites if s in R["suites"]]
    fig, axes = plt.subplots(1, 2, figsize=(max(7, 1.6 * len(suites) + 3), 3.8), sharey=False)
    w = 0.8 / len(methods)
    for ax, met, lab in zip(axes, ["cut_ratio", "imbalance"], ["Cut ratio (lower is better)", "Imbalance = max load / avg − 1"]):
        for i, m in enumerate(methods):
            ms = [stat(R["suites"][s][m], met) if m in R["suites"][s] else (np.nan, 0, "") for s in suites]
            ax.bar(np.arange(len(suites)) + i * w, [x[0] for x in ms], w, yerr=[x[1] for x in ms], color=COL[m],
                   label=NAMES[m], capsize=1.5, error_kw={"lw": 0.8})
        ax.set_xticks(np.arange(len(suites)) + 0.4 - w / 2)
        ax.set_xticklabels([s.replace("_", "\n") for s in suites], fontsize=7)
        ax.set_ylabel(lab, fontsize=8)
        ax.grid(axis="y", alpha=0.3)
    axes[0].legend(fontsize=6, loc="upper left", ncol=1, frameon=False)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, fname), dpi=170)
    plt.close(fig)


MAIN_M = ["random", "ldg", "spectral_fm", "gap", "ppo_mlp", "ppo_gnn"]
bar_suite("main_k4", ["id"], "main_id.png", "In-distribution test (k=4, 200 graphs)", MAIN_M + ["ppo_gnn+fm"])
bar_suite("main_k4", ["id", "size100", "size200", "unseen_ws", "unseen_er", "unseen_grid"], "generalisation.png",
          "Generalisation to unseen sizes and graph families (k=4)", MAIN_M)
bar_suite("main_k4", ["id", "noise10", "noise20", "heavy_weights", "real_karate", "real_lesmis", "real_davis"],
          "robustness.png", "Robustness (edge noise, heavy node weights) and real-world topologies (k=4)", MAIN_M)
bar_suite("main_k4", ["id"], "ablation.png", "Ablation (k=4, in-distribution)",
          ["ppo_mlp", "ppo_noctx", "ppo_nomask", "ppo_gnn"])


# ---- learning curves
def curves(exp, methods, fname, key="val_cut", ylabel="Validation cut ratio"):
    fig, ax = plt.subplots(figsize=(5.2, 3.4))
    for m in methods:
        hs = []
        for p in sorted(glob.glob(os.path.join(ROOT, "checkpoints", exp, m, "seed*", "history.json"))):
            h = json.load(open(p))["history"]
            pts = [(r["it"] + 1, r[key]) for r in h if key in r]
            hs.append(pts)
        if not hs:
            continue
        x = np.array([p[0] for p in hs[0]])
        y = np.array([[p[1] for p in h] for h in hs])
        ax.plot(x, y.mean(0), color=COL[m], label=NAMES[m])
        ax.fill_between(x, y.mean(0) - y.std(0), y.mean(0) + y.std(0), color=COL[m], alpha=0.2)
    R = load(exp)
    if R is not None and key == "val_cut":
        pass
    ax.set_xlabel("Training iteration (32 graphs each)")
    ax.set_ylabel(ylabel)
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, fname), dpi=170)
    plt.close(fig)


curves("main_k4", ["gap"], "tmp_gap.png")  # (GAP logs val_cut as well)
os.remove(os.path.join(FIG, "tmp_gap.png"))
curves("main_k4", ["ppo_mlp", "ppo_gnn", "ppo_noctx", "ppo_nomask", "gap"], "learning_curves.png")

# ---- reward-weight sensitivity / Pareto
pts = {}
for lam_name in ("lam_0", "lam_2", "lam_10", "lam_50", "lam_250"):
    R = load(lam_name)
    if R is None:
        continue
    S = R["suites"]["id"]
    pts[R["lam"]] = {"ppo": [(r["cut_ratio"], r["imbalance"]) for r in S["ppo_gnn"]["runs"]],
                     "ldg": (np.mean(S["ldg"]["cut_ratio"]), np.mean(S["ldg"]["imbalance"])),
                     "spectral_fm": (np.mean(S["spectral_fm"]["cut_ratio"]), np.mean(S["spectral_fm"]["imbalance"]))}
if pts:
    tables["lambda_sweep"] = {str(l): {"cut_mean": float(np.mean([p[0] for p in v["ppo"]])),
                                       "cut_std": float(np.std([p[0] for p in v["ppo"]], ddof=1)),
                                       "imb_mean": float(np.mean([p[1] for p in v["ppo"]])),
                                       "imb_std": float(np.std([p[1] for p in v["ppo"]], ddof=1)),
                                       "ldg": v["ldg"], "spectral_fm": v["spectral_fm"]} for l, v in sorted(pts.items())}
    md.append("## Reward-weight sensitivity (k=4, eps=0.5 capacity, GNN+PPO, 3 seeds)\n\n| lambda | cut ratio | imbalance |\n|---|---|---|")
    for l, v in sorted(pts.items()):
        c = np.array([p[0] for p in v["ppo"]]); i = np.array([p[1] for p in v["ppo"]])
        md.append(f"| {l:g} | {c.mean():.3f} ± {c.std(ddof=1):.3f} | {i.mean():.3f} ± {i.std(ddof=1):.3f} |")
    md.append("")
    fig, ax = plt.subplots(figsize=(4.8, 3.6))
    xs = sorted(pts)
    cm = [np.mean([p[0] for p in pts[l]["ppo"]]) for l in xs]
    im = [np.mean([p[1] for p in pts[l]["ppo"]]) for l in xs]
    ax.plot(im, cm, "-o", color=COL["ppo_gnn"], label="GNN + PPO (labels: λ)")
    for l, x, y in zip(xs, im, cm):
        ax.annotate(f"λ={l:g}", (x, y), textcoords="offset points", xytext=(4, 4), fontsize=7)
    for l in xs:
        for p in pts[l]["ppo"]:
            ax.plot(p[1], p[0], ".", color=COL["ppo_gnn"], alpha=0.3)
    ref = pts[xs[0]]
    ax.plot(*ref["ldg"][::-1], "s", color=COL["ldg"], label="LDG (cap 1.5×)")
    ax.plot(*ref["spectral_fm"][::-1], "^", color=COL["spectral_fm"], label="Spectral+FM (cap 1.5×)")
    ax.set_xlabel("Imbalance (max load / avg − 1)")
    ax.set_ylabel("Cut ratio")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7, frameon=False)
    ax.set_title("Cut / balance trade-off vs. reward weight λ", fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(FIG, "pareto_lambda.png"), dpi=170)
    plt.close(fig)

# ---- qualitative example: one test graph partitioned by three methods
try:
    sys.path.insert(0, os.path.join(ROOT, "src"))
    import networkx as nx, torch
    from gpart.graphs import make_dataset, TEST_SEED_BASE
    from gpart.baselines import ldg, spectral_fm
    from gpart.ppo import load_model, evaluate_model
    from gpart.env import assignment_metrics
    g = [x for x in make_dataset("id", 200, (24, 64), base=TEST_SEED_BASE, offset=0) if x["family"] == "sbm" and 40 <= x["n"] <= 48][0]
    ck = sorted(glob.glob(os.path.join(ROOT, "checkpoints", "main_k4", "ppo_gnn", "seed0", "model.pt")))
    if ck:
        model, cfg = load_model(ck[0])
        a_rl = evaluate_model(model, [g], cfg)["assign"][0][:g["n"]]
        panels = [("LDG", ldg(g, 4, 0.1)), ("GNN + PPO", a_rl), ("Spectral + FM", spectral_fm(g, 4, 0.1))]
        G = nx.from_numpy_array((g["adj"] > 0).astype(int))
        pos = nx.spring_layout(G, seed=3, k=0.9 / np.sqrt(g["n"]))
        pal = ["#d62728", "#1f77b4", "#2ca02c", "#ff7f0e"]
        fig, axs = plt.subplots(1, 3, figsize=(10.5, 3.6))
        for ax, (name, a) in zip(axs, panels):
            m = assignment_metrics(g["adj"], g["w"], a, 4, 0.1)
            ce = [(u, v) for u, v in G.edges if a[u] != a[v]]
            ne = [(u, v) for u, v in G.edges if a[u] == a[v]]
            nx.draw_networkx_edges(G, pos, edgelist=ne, ax=ax, edge_color="#bbbbbb", width=0.8)
            nx.draw_networkx_edges(G, pos, edgelist=ce, ax=ax, edge_color="#222222", width=1.1, style="dashed")
            nx.draw_networkx_nodes(G, pos, ax=ax, node_color=[pal[x] for x in a], node_size=18 * g["w"], linewidths=0)
            ax.set_title(f"{name}: cut {m['cut_ratio']:.2f}, imb {m['imbalance']:.2f}", fontsize=9)
            ax.axis("off")
        fig.suptitle(f"Example test graph (SBM, n={g['n']}): colour = partition, dashed = cut edges, node size ∝ weight", fontsize=8)
        fig.tight_layout()
        fig.savefig(os.path.join(FIG, "example_partitions.png"), dpi=170)
        plt.close(fig)
        # graph-construction figure
        fig, ax = plt.subplots(figsize=(4.2, 3.6))
        nx.draw_networkx_edges(G, pos, ax=ax, edge_color="#999999", width=[0.6 + 0.5 * g["adj"][u, v] for u, v in G.edges])
        nx.draw_networkx_nodes(G, pos, ax=ax, node_color="#4c78a8", node_size=18 * g["w"], linewidths=0)
        ax.set_title("Graph instance: nodes = tasks (size ∝ load), edges = communication (width ∝ weight)", fontsize=6.5)
        ax.axis("off")
        fig.tight_layout()
        fig.savefig(os.path.join(FIG, "graph_instance.png"), dpi=170)
        plt.close(fig)
except Exception as e:  # pragma: no cover
    print("example figure skipped:", e)

json.dump(tables, open(os.path.join(ROOT, "results", "tables.json"), "w"), indent=1)
open(os.path.join(ROOT, "results", "tables.md"), "w").write("\n".join(md))
print("tables + figures written")
