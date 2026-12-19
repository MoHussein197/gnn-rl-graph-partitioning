"""Synthetic graph generators, real-world graphs, perturbations and node orderings.

All generators are written in NumPy so that training batches can be generated on the fly
quickly. A "graph" is a plain dict:

    {"adj":   float32 [n, n]  symmetric weighted adjacency (zero diagonal),
     "w":     float32 [n]     node weights (computational load),
     "order": int64   [n]     node visiting order used by the sequential environment,
     "family": str, "n": int}
"""
from __future__ import annotations

import numpy as np

TRAIN_FAMILIES = ["sbm", "rgg", "ba"]          # seen during training
UNSEEN_FAMILIES = ["ws", "er", "grid"]         # only used for the generalisation experiment

# Seed namespaces -> guarantee that train / val / test graphs never overlap.
TRAIN_SEED_BASE = 10_000_000
VAL_SEED_BASE = 1_000_000
TEST_SEED_BASE = 2_000_000
GEN_SEED_BASE = 3_000_000


# --------------------------------------------------------------------------- topology
def _symmetrise(upper: np.ndarray) -> np.ndarray:
    a = np.triu(upper, 1)
    return (a + a.T).astype(bool)


def _sbm(n, rng):
    nb = int(rng.integers(2, 7))
    block = rng.integers(0, nb, size=n)
    size = max(n / nb, 2.0)
    deg_in = rng.uniform(4.0, 8.0)
    deg_out = rng.uniform(0.5, 3.0)
    p_in = min(deg_in / size, 1.0)
    p_out = min(deg_out / max(n - size, 1.0), 1.0)
    same = block[:, None] == block[None, :]
    p = np.where(same, p_in, p_out)
    return _symmetrise(rng.random((n, n)) < p)


def _rgg(n, rng):
    pts = rng.random((n, 2))
    d = rng.uniform(5.0, 9.0)
    r = np.sqrt(d / (n * np.pi))
    dist = np.linalg.norm(pts[:, None] - pts[None], axis=-1)
    return _symmetrise(dist < r)


def _ba(n, rng):
    m = int(rng.integers(2, 4))
    adj = np.zeros((n, n), dtype=bool)
    m0 = m + 1
    adj[:m0, :m0] = ~np.eye(m0, dtype=bool)
    deg = adj.sum(1).astype(float)
    for v in range(m0, n):
        p = deg[:v] / deg[:v].sum()
        tgt = rng.choice(v, size=min(m, v), replace=False, p=p)
        adj[v, tgt] = True
        adj[tgt, v] = True
        deg[v] = len(tgt)
        deg[tgt] += 1
    return adj


def _ws(n, rng):
    kn = int(rng.choice([4, 6]))
    beta = rng.uniform(0.05, 0.3)
    adj = np.zeros((n, n), dtype=bool)
    for i in range(n):
        for j in range(1, kn // 2 + 1):
            adj[i, (i + j) % n] = adj[(i + j) % n, i] = True
    for i in range(n):
        for j in range(1, kn // 2 + 1):
            if rng.random() < beta:
                t = (i + j) % n
                if adj[i, t]:
                    cand = np.flatnonzero(~adj[i] & (np.arange(n) != i))
                    if len(cand):
                        new = int(rng.choice(cand))
                        adj[i, t] = adj[t, i] = False
                        adj[i, new] = adj[new, i] = True
    return adj


def _er(n, rng):
    d = rng.uniform(4.0, 8.0)
    return _symmetrise(rng.random((n, n)) < d / n)


def _grid(n, rng):
    rows = max(int(np.sqrt(n)), 2)
    cols = int(np.ceil(n / rows))
    adj = np.zeros((n, n), dtype=bool)
    for v in range(n):
        r, c = divmod(v, cols)
        if c + 1 < cols and v + 1 < n:
            adj[v, v + 1] = adj[v + 1, v] = True
        if v + cols < n:
            adj[v, v + cols] = adj[v + cols, v] = True
    extra = _symmetrise(rng.random((n, n)) < 0.02)
    return adj | extra


_GEN = {"sbm": _sbm, "rgg": _rgg, "ba": _ba, "ws": _ws, "er": _er, "grid": _grid}


# --------------------------------------------------------------------------- weights
def random_node_weights(n, rng, heavy: bool = False):
    if heavy:  # heavier-tailed weights used in the robustness experiment
        return rng.integers(1, 9, size=n).astype(np.float32)
    return rng.choice([1.0, 2.0, 3.0], size=n, p=[0.5, 0.3, 0.2]).astype(np.float32)


def random_edge_weights(binary_adj, rng):
    n = binary_adj.shape[0]
    wts = rng.choice([1.0, 2.0, 3.0], size=(n, n), p=[0.6, 0.3, 0.1]).astype(np.float32)
    wts = np.triu(wts, 1)
    wts = wts + wts.T
    return (binary_adj * wts).astype(np.float32)


# --------------------------------------------------------------------------- ordering
def bfs_order(adj: np.ndarray) -> np.ndarray:
    """Streaming order: start from the heaviest node, BFS (high-degree neighbours first);
    restart from the heaviest unvisited node for every new component."""
    n = adj.shape[0]
    deg = adj.sum(1)
    visited = np.zeros(n, dtype=bool)
    order = []
    by_deg = np.argsort(-deg, kind="stable")
    for s in by_deg:
        if visited[s]:
            continue
        visited[s] = True
        queue = [int(s)]
        head = 0
        while head < len(queue):
            v = queue[head]
            head += 1
            order.append(v)
            nb = np.flatnonzero((adj[v] > 0) & ~visited)
            nb = nb[np.argsort(-deg[nb], kind="stable")]
            visited[nb] = True
            queue.extend(int(u) for u in nb)
    return np.asarray(order, dtype=np.int64)


# --------------------------------------------------------------------------- public API
def finalize(adj, w, family):
    adj = np.asarray(adj, dtype=np.float32)
    return {"adj": adj, "w": np.asarray(w, dtype=np.float32), "order": bfs_order(adj),
            "family": family, "n": int(adj.shape[0])}


def make_graph(family: str, n: int, rng: np.random.Generator, heavy_nodes: bool = False):
    binary = _GEN[family](n, rng)
    adj = random_edge_weights(binary, rng)
    w = random_node_weights(n, rng, heavy=heavy_nodes)
    return finalize(adj, w, family)


def sample_batch(rng, batch_size, n, families=TRAIN_FAMILIES):
    return [make_graph(str(rng.choice(families)), n, rng) for _ in range(batch_size)]


def training_batch(seed: int, it: int, batch_size: int, n_range=(24, 64)):
    """The batch used at PPO / GAP iteration `it` of run `seed` (all graphs share the same n)."""
    rng = np.random.default_rng(TRAIN_SEED_BASE + seed * 100_003 + it)
    n = int(rng.integers(n_range[0], n_range[1] + 1))
    return sample_batch(rng, batch_size, n)


def make_dataset(kind: str, count: int, n_range=(24, 64), families=TRAIN_FAMILIES, base=TEST_SEED_BASE,
                 offset=0, heavy_nodes=False):
    rng = np.random.default_rng(base + offset)
    out = []
    for _ in range(count):
        n = int(rng.integers(n_range[0], n_range[1] + 1))
        out.append(make_graph(str(rng.choice(families)), n, rng, heavy_nodes=heavy_nodes))
    return out


def perturb_edges(g, frac: float, rng):
    """Delete `frac` of the edges and insert the same number of random new edges."""
    adj = g["adj"].copy()
    n = g["n"]
    iu = np.triu_indices(n, 1)
    present = np.flatnonzero(adj[iu] > 0)
    absent = np.flatnonzero(adj[iu] == 0)
    m = int(round(frac * len(present)))
    if m > 0:
        rem = rng.choice(present, size=m, replace=False)
        add = rng.choice(absent, size=min(m, len(absent)), replace=False)
        adj[iu[0][rem], iu[1][rem]] = 0
        adj[iu[1][rem], iu[0][rem]] = 0
        adj[iu[0][add], iu[1][add]] = 1.0   # inserted edges get unit weight
        adj[iu[1][add], iu[0][add]] = 1.0
    return finalize(adj, g["w"], g["family"] + "+edgenoise")


def real_world_graphs(num_weight_draws: int = 20):
    """Real graphs bundled with NetworkX (no download). Topology is real; node loads are drawn
    from the same distribution as the synthetic data (`num_weight_draws` independent draws)."""
    import networkx as nx

    sources = {
        "karate": nx.karate_club_graph(),
        "lesmis": nx.les_miserables_graph(),
        "davis": nx.davis_southern_women_graph(),
    }
    out = []
    rng = np.random.default_rng(GEN_SEED_BASE)
    for name, G in sources.items():
        a = nx.to_numpy_array(G, weight=None, dtype=np.float32)
        a = ((a + a.T) > 0).astype(np.float32)
        np.fill_diagonal(a, 0)
        for _ in range(num_weight_draws):
            out.append(finalize(a, random_node_weights(a.shape[0], rng), name))
    return out
