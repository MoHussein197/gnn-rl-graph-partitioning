#!/usr/bin/env python
"""Build docs/Final_Presentation.pptx (12 slides) from results/tables.json and docs/figures."""
import json, os
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
from pptx import Presentation
from pptx.util import Inches, Pt, Emu
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR

T = json.load(open(os.path.join(ROOT, "results", "tables.json")))
FIG = os.path.join(ROOT, "docs", "figures")
NAVY, RED, GREY, LIGHT = RGBColor(0x1F, 0x2A, 0x44), RGBColor(0xD6, 0x27, 0x28), RGBColor(0x55, 0x55, 0x55), RGBColor(0xEE, 0xF2, 0xF8)
prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
blank = prs.slide_layouts[6]


def g(s, m, met, exp="main_k4"):
    return T[exp][s][m][met]


def fm(s, m, met, exp="main_k4"):
    a, b = g(s, m, met, exp)
    return f"{a:.3f} ± {b:.3f}"


def text(slide, x, y, w, h, s, size=18, bold=False, color=NAVY, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame; tf.word_wrap = True; tf.vertical_anchor = anchor
    lines = s if isinstance(s, list) else [s]
    for i, ln in enumerate(lines):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        r = p.add_run(); r.text = ln; r.font.size = Pt(size); r.font.bold = bold; r.font.color.rgb = color; r.font.name = "Calibri"
        p.space_after = Pt(6)
    return tb


def bullets(slide, x, y, w, h, items, size=18):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame; tf.word_wrap = True
    for i, it in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        r = p.add_run(); r.text = "•  " + it; r.font.size = Pt(size); r.font.color.rgb = RGBColor(0x22, 0x22, 0x22); r.font.name = "Calibri"
        p.space_after = Pt(9)
    return tb


def new(title, n):
    s = prs.slides.add_slide(blank)
    bar = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, prs.slide_width, Inches(1.0))
    bar.fill.solid(); bar.fill.fore_color.rgb = NAVY; bar.line.fill.background()
    text(s, 0.5, 0.15, 12.3, 0.7, title, 28, True, RGBColor(255, 255, 255), anchor=MSO_ANCHOR.MIDDLE)
    text(s, 12.2, 7.05, 1, 0.3, str(n), 11, color=GREY, align=PP_ALIGN.RIGHT)
    return s


def pic(s, name, x, y, w=None, h=None):
    kw = {}
    if w: kw["width"] = Inches(w)
    if h: kw["height"] = Inches(h)
    s.shapes.add_picture(os.path.join(FIG, name), Inches(x), Inches(y), **kw)


def box(s, x, y, w, h, label, fill=LIGHT, size=13, color=NAVY, bold=False):
    b = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    b.fill.solid(); b.fill.fore_color.rgb = fill; b.line.color.rgb = NAVY; b.line.width = Pt(1)
    tf = b.text_frame; tf.word_wrap = True; tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    for i, ln in enumerate(label.split("\n")):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = PP_ALIGN.CENTER
        r = p.add_run(); r.text = ln; r.font.size = Pt(size); r.font.color.rgb = color; r.font.bold = bold; r.font.name = "Calibri"
    return b


def arrow(s, x1, y1, x2, y2):
    c = s.shapes.add_connector(1, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
    c.line.color.rgb = NAVY; c.line.width = Pt(2)
    ln = c.line._get_or_add_ln()
    from lxml import etree
    tail = etree.SubElement(ln, "{http://schemas.openxmlformats.org/drawingml/2006/main}tailEnd"); tail.set("type", "triangle")


# 1 title
s = prs.slides.add_slide(blank)
bg = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, 0, 0, prs.slide_width, prs.slide_height); bg.fill.solid(); bg.fill.fore_color.rgb = NAVY; bg.line.fill.background()
text(s, 0.8, 2.0, 11.7, 1.6, "Multi-Objective Graph Partitioning\nUsing GNN + Reinforcement Learning", 40, True, RGBColor(255, 255, 255))
text(s, 0.8, 4.0, 11.7, 0.6, "Project 3 — GNN + RL undergraduate project", 22, False, RGBColor(0xC8, 0xD3, 0xE8))
text(s, 0.8, 5.0, 11.7, 1.2, ["Team: [names / IDs]   •   Instructor: [name]   •   Course: [course]",
                              "Code: github.com/MoHussein197/gnn-rl-graph-partitioning"], 16, False, RGBColor(0xC8, 0xD3, 0xE8))

# 2 motivation
s = new("Problem and research questions", 2)
bullets(s, 0.6, 1.3, 6.4, 5.5, [
    "k-way partitioning: split a weighted graph into k balanced groups, minimise the weight of edges between groups",
    "Used for task placement on processors, sparse linear algebra, graph databases; NP-hard",
    "Idea: stream nodes one by one; a GNN policy trained with RL chooses each node's partition under a hard capacity limit",
    "Not claiming a new algorithm: a controlled study of GNN + PPO with fair baselines",
], 19)
text(s, 7.4, 1.3, 5.4, 0.5, "Research questions", 22, True, RED)
bullets(s, 7.4, 1.9, 5.4, 4.8, [
    "RQ1  Does GNN + PPO beat simple constructive heuristics?",
    "RQ2  Does message passing help (vs. MLP encoder, vs. non-RL GNN)?",
    "RQ3  Does it generalise: larger graphs, unseen families, noise, real graphs?",
    "RQ4  How does the balance weight λ shape the cut/balance trade-off?",
], 17)

# 3 dataset + graph example
s = new("Data and graph construction", 3)
bullets(s, 0.6, 1.3, 7.2, 5.6, [
    "Seeded synthetic generators, no download: SBM, random geometric, Barabási–Albert (train, n = 24–64)",
    "Unseen at test time: Watts–Strogatz, Erdős–Rényi, grids; n = 100 and 200; edge noise; heavy-tailed loads",
    "Real topologies: karate club, Les Misérables, Davis women (NetworkX, topology only)",
    "Nodes = tasks with load ∈ {1,2,3}; edges = communication ∈ {1,2,3}; undirected, weighted, static",
    "Disjoint seed namespaces for train / validation / test (no leakage); 200 in-distribution test graphs",
], 17)
pic(s, "graph_instance.png", 8.2, 1.5, w=4.7)

# 4 architecture
s = new("Proposed architecture: GraphSAGE encoder + partition-equivariant actor-critic", 4)
box(s, 0.5, 2.0, 2.4, 1.2, "Graph + partial\nassignment\n(node feats, one-hot)")
box(s, 3.4, 2.0, 2.6, 1.2, "3 × GraphSAGE\n(mean aggr., residual,\nLayerNorm, 64-d)", RGBColor(0xFD, 0xE3, 0xE3), bold=True)
box(s, 6.5, 1.2, 2.9, 1.2, "Actor: shared MLP per partition j\n[h_v, ctx_j, pool_j, h_v⊙pool_j]")
box(s, 6.5, 2.9, 2.9, 1.2, "Critic: [mean h, mean h assigned,\nprogress, sorted loads]")
box(s, 10.0, 1.2, 2.8, 1.2, "Masked softmax\n→ partition for current node")
box(s, 10.0, 2.9, 2.8, 1.2, "State value V(s)")
arrow(s, 2.9, 2.6, 3.4, 2.6); arrow(s, 6.0, 2.4, 6.5, 1.8); arrow(s, 6.0, 2.8, 6.5, 3.5); arrow(s, 9.4, 1.8, 10.0, 1.8); arrow(s, 9.4, 3.5, 10.0, 3.5)
bullets(s, 0.6, 4.5, 12.2, 2.6, [
    "pool_j = mean embedding of nodes already placed in partition j  →  actor compares the current node with each partition's content",
    "Shared scoring MLP ⇒ equivariant to partition relabelling; embeddings recomputed after every assignment",
    "Training: masked PPO + GAE, 500 iterations × 32 graphs (16 000 graphs), best-validation checkpoint; pure PyTorch, 5 seeds",
], 16)

# 5 MDP
s = new("Environment: state, action, reward, constraints", 5)
rows = [("State", "graph, partial assignment, current node, partition loads"),
        ("Action", "partition for the current node (k = 4); infeasible partitions masked"),
        ("Transition", "deterministic; nodes streamed in BFS order; episode ends after n steps; γ = 1"),
        ("Reward", "r_t = −Δcut / W_E − λ·ΔΦ  (Φ = variance of normalised loads), λ = 20"),
        ("Return", "telescopes to −(cut ratio) − λ·Φ: cut and balance reported separately"),
        ("Constraint", "load ≤ cap = (1+ε)·W/k, ε = 0.1; fallback + violation flag if no partition fits"),
        ("Env type", "synthetic simulator; Gymnasium-compatible; unit-tested")]
for i, (a, b) in enumerate(rows):
    y = 1.35 + i * 0.78
    box(s, 0.6, y, 2.3, 0.62, a, RGBColor(0xFD, 0xE3, 0xE3), 16, bold=True)
    text(s, 3.1, y, 9.8, 0.62, b, 17, anchor=MSO_ANCHOR.MIDDLE)

# 6 setup
s = new("Experimental setup and baselines", 6)
bullets(s, 0.6, 1.3, 6.3, 5.7, [
    "Random feasible • LDG streaming greedy • recursive spectral bisection • spectral + FM refinement • LDG + FM",
    "GAP-style GNN (non-RL): relaxed cut + balance loss, argmax + repair",
    "PPO with MLP encoder (RL without GNN)",
    "GNN + PPO (proposed)",
    "Ablations: no pooled partition context; no action masking",
], 17)
bullets(s, 7.2, 1.3, 5.6, 5.7, [
    "Same training budget and optimiser for all learned methods",
    "5 independent seeds (k = 4); 3 for k = 2 and the λ sweep",
    "Mean ± std over seeds; deterministic baselines: 95 % bootstrap CI over graphs",
    "Metrics: cut ratio, imbalance, over-cap rate, cost J, runtime",
    "CPU only; 49 training runs, 15 in parallel",
], 17)

# 7 main results
s = new("Main result (k = 4, 200 test graphs)", 7)
hdr = ["Method", "Cut ratio ↓", "Imbalance ↓", "Cost J ↓"]
sel = [("random", "Random"), ("ldg", "LDG greedy"), ("spectral_fm", "Spectral + FM"), ("gap", "GAP-style GNN (non-RL)"),
       ("ppo_mlp", "PPO, MLP encoder"), ("ppo_gnn", "GNN + PPO (proposed)"), ("ppo_gnn+fm", "GNN + PPO + FM")]
tbl = s.shapes.add_table(len(sel) + 1, 4, Inches(0.6), Inches(1.4), Inches(6.9), Inches(4.2)).table
tbl.columns[0].width = Inches(2.7)
for j in (1, 2, 3): tbl.columns[j].width = Inches(1.4)
for j, h in enumerate(hdr):
    tbl.cell(0, j).text = h
for i, (m, name) in enumerate(sel, 1):
    tbl.cell(i, 0).text = name
    for j, met in enumerate(["cut_ratio", "imbalance", "cost"], 1):
        tbl.cell(i, j).text = fm("id", m, met)
for r in range(len(sel) + 1):
    for c in range(4):
        for p in tbl.cell(r, c).text_frame.paragraphs:
            for run in p.runs:
                run.font.size = Pt(13); run.font.bold = (r == 6 or r == 0)
text(s, 0.6, 5.75, 6.9, 1.2, "Learned: mean ± std over 5 seeds. Deterministic: ± bootstrap CI half-width over graphs (not comparable to seed std).", 12, color=GREY)
pic(s, "learning_curves.png", 7.8, 1.3, w=5.2)
bullets(s, 7.8, 4.7, 5.2, 2.3, [
    f"GNN + PPO cuts {100*(g('id','ldg','cut_ratio')[0]-g('id','ppo_gnn','cut_ratio')[0])/g('id','ldg','cut_ratio')[0]:.0f} % fewer edges than LDG",
    "Spectral + FM still has the lowest cut; GNN + PPO has lower J than it",
], 15)

# 8 ablation
s = new("Ablation: what matters?", 8)
pic(s, "ablation.png", 0.4, 1.3, w=7.6)
bullets(s, 8.2, 1.4, 4.8, 5.4, [
    f"No message passing (MLP): cut {fm('id','ppo_mlp','cut_ratio')} vs {fm('id','ppo_gnn','cut_ratio')} with GNN (p ≈ 0.05, 5 seeds); GNN better in 12/12 test suites",
    f"No pooled partition context: {fm('id','ppo_noctx','cut_ratio')} (p < 0.001)",
    f"No action masking: {fm('id','ppo_nomask','cut_ratio')} — similar mean, higher variance",
    "Learning curves still falling at 500 iterations: not converged",
], 16)

# 9 generalisation
s = new("Generalisation and robustness (no retraining)", 9)
pic(s, "generalisation.png", 0.3, 1.2, w=8.0)
pic(s, "robustness.png", 0.3, 4.1, w=8.0)
bullets(s, 8.6, 1.4, 4.5, 5.6, [
    "GNN + PPO beats LDG and the MLP variant on every out-of-distribution suite",
    f"Gap to spectral + FM widens with size: cut {g('size100','ppo_gnn','cut_ratio')[0]:.2f} vs {g('size100','spectral_fm','cut_ratio')[0]:.2f} at n = 100",
    "Largest gaps on regular graphs (WS, grid); ER: all methods close",
    "Real topologies (tiny, anecdotal): same ordering vs LDG",
], 15)

# 10 lambda
s = new("Reward-weight sensitivity: the cut/balance Pareto front", 10)
pic(s, "pareto_lambda.png", 0.6, 1.3, w=6.4)
bullets(s, 7.4, 1.4, 5.5, 5.4, [
    "λ sweep with loose cap (ε = 0.5), model retrained per λ, 3 seeds",
    f"λ = 0: cut {T['lambda_sweep']['0.0']['cut_mean']:.2f}, imbalance {T['lambda_sweep']['0.0']['imb_mean']:.2f}",
    f"λ = 250: cut {T['lambda_sweep']['250.0']['cut_mean']:.2f}, imbalance {T['lambda_sweep']['250.0']['imb_mean']:.2f}",
    "Smooth, monotone trade-off; at λ = 0 policy ≈ spectral + FM at the same cap",
    "A weighted sum hides trade-offs → objectives always reported separately",
], 16)

# 11 limitations
s = new("Limitations, conclusion, future work", 11)
text(s, 0.6, 1.2, 6, 0.5, "Limitations", 22, True, RED)
bullets(s, 0.6, 1.8, 6.1, 5.2, [
    "Not state-of-the-art: spectral + FM wins on cut; METIS/KaHIP not compared",
    f"≈3 % of graphs end over the cap (heavy nodes at the end of the stream); LDG 0.5 %",
    "~20–90× slower inference (55 ms vs ≤ 3 ms); ≈35 min CPU training per run",
    "Synthetic data, fixed BFS order, small graphs, 5 seeds; no per-method tuning",
], 16)
text(s, 7.0, 1.2, 6, 0.5, "Conclusion & future work", 22, True, RED)
bullets(s, 7.0, 1.8, 5.8, 5.2, [
    "GNN + PPO learns a constructive partitioner that clearly beats random/LDG and transfers to larger and different graphs",
    "Message passing and partition-pooled context both give measurable gains",
    "Next: larger training graphs & budgets, learned refinement moves, coarsening, k-agnostic policy, METIS/KaHIP and benchmark graphs",
], 16)

# 12 reproducibility
s = new("Reproducibility and references", 12)
bullets(s, 0.6, 1.3, 6.2, 5.6, [
    "Repo: github.com/MoHussein197/gnn-rl-graph-partitioning",
    "bash scripts/run_all.sh → train 49 runs, evaluate, plot (≈ 2 h, 20 cores)",
    "Config: configs/experiments.json; seeds, checkpoints and per-seed metrics included",
    "Unit tests for environment, baselines, Gymnasium API",
    "Code, report and slides produced with AI assistance (Claude); no external code copied",
], 16)
text(s, 7.1, 1.3, 5.8, 0.5, "Key references", 20, True, RED)
text(s, 7.1, 1.9, 5.8, 5, [
    "Hamilton, Ying, Leskovec (2017) GraphSAGE, NeurIPS",
    "Schulman et al. (2017) PPO, arXiv:1707.06347",
    "Nazi et al. (2019) GAP, arXiv:1903.00614",
    "Gatti et al. (2022) JMLR 23(303)",
    "Stanton & Kliot (2012) LDG, KDD",
    "Fiduccia & Mattheyses (1982) DAC",
    "Karypis & Kumar (1998) METIS, SIAM J. Sci. Comput.",
    "Huang & Ontañón (2022) invalid action masking, FLAIRS",
], 14, color=RGBColor(0x33, 0x33, 0x33))

out = os.path.join(ROOT, "docs", "Final_Presentation.pptx")
prs.save(out)
print("saved", out)
