"""Classical (non-learning) partitioning baselines. All respect the same capacity cap as the RL agent.

random      : random feasible partition for each streamed node
ldg         : Linear Deterministic Greedy streaming heuristic (Stanton & Kliot, 2012)
spectral    : recursive spectral bisection (Fiedler vector, weight-balanced split)
spectral_fm : spectral + Fiduccia-Mattheyses-style single-node move refinement  (strongest classical)
"""
from __future__ import annotations

import numpy as np


def capacity(w, k, eps):
    W = float(w.sum())
    return max(np.floor((1 + eps) * W / k), np.ceil(W / k))


# ----------------------------------------------------------------------------- streaming
def random_partition(g, k, eps, rng):
    w, adj, order = g["w"], g["adj"], g["order"]
    cap = capacity(w, k, eps)
    loads = np.zeros(k)
    assign = np.full(g["n"], -1)
    for v in order:
        feas = np.flatnonzero(loads + w[v] <= cap + 1e-6)
        j = int(rng.choice(feas)) if len(feas) else int(loads.argmin())
        assign[v] = j
        loads[j] += w[v]
    return assign


def ldg(g, k, eps, rng=None):
    w, adj, order = g["w"], g["adj"], g["order"]
    cap = capacity(w, k, eps)
    loads = np.zeros(k)
    assign = np.full(g["n"], -1)
    for v in order:
        conn = np.zeros(k)
        nb = np.flatnonzero((adj[v] > 0) & (assign >= 0))
        np.add.at(conn, assign[nb], adj[v, nb])
        score = conn * (1.0 - loads / cap)
        feas = loads + w[v] <= cap + 1e-6
        if not feas.any():
            j = int(loads.argmin())
        else:
            score = np.where(feas, score, -np.inf)
            best = np.flatnonzero(score == score.max())
            j = int(best[loads[best].argmin()])        # tie-break: least loaded
        assign[v] = j
        loads[j] += w[v]
    return assign


# ----------------------------------------------------------------------------- spectral
def _fiedler_split(adj, w, idx, target_frac):
    sub = adj[np.ix_(idx, idx)]
    n = len(idx)
    if n <= 1:
        return idx, idx[:0]
    L = np.diag(sub.sum(1)) - sub
    vals, vecs = np.linalg.eigh(L + 1e-9 * np.eye(n))
    f = vecs[:, 1]
    srt = np.argsort(f, kind="stable")
    cum = np.cumsum(w[idx][srt])
    target = target_frac * cum[-1]
    cut_at = int(np.argmin(np.abs(cum - target))) + 1
    cut_at = min(max(cut_at, 1), n - 1)
    return idx[srt[:cut_at]], idx[srt[cut_at:]]


def spectral_partition(g, k, eps=None, rng=None):
    adj, w = g["adj"], g["w"]
    assign = np.zeros(g["n"], dtype=int)

    def rec_ids(idx, lo, parts):
        if parts == 1 or len(idx) == 0:
            assign[idx] = lo
            return
        lp = parts // 2
        a, b = _fiedler_split(adj, w, idx, lp / parts)
        rec_ids(a, lo, lp)
        rec_ids(b, lo + lp, parts - lp)

    rec_ids(np.arange(g["n"]), 0, k)
    return assign


# ----------------------------------------------------------------------------- refinement
def _repair(assign, adj, w, k, cap):
    """Move nodes out of overloaded partitions (least cut-increase first) until feasible."""
    loads = np.bincount(assign, weights=w, minlength=k)
    for _ in range(10 * len(w)):
        over = np.flatnonzero(loads > cap + 1e-6)
        if len(over) == 0:
            break
        p = over[loads[over].argmax()]
        best = None
        for v in np.flatnonzero(assign == p):
            conn = np.zeros(k)
            np.add.at(conn, assign, adj[v])
            for j in range(k):
                if j != p and loads[j] + w[v] <= cap + 1e-6:
                    loss = conn[p] - conn[j]
                    if best is None or loss < best[0]:
                        best = (loss, v, j)
        if best is None:
            break
        _, v, j = best
        loads[p] -= w[v]
        loads[j] += w[v]
        assign[v] = j
    return assign


def fm_refine(assign, g, k, eps, max_passes=20):
    adj, w = g["adj"], g["w"]
    cap = capacity(w, k, eps)
    assign = _repair(assign.copy(), adj, w, k, cap)
    loads = np.bincount(assign, weights=w, minlength=k)
    n = g["n"]
    for _ in range(max_passes):
        moved = False
        for v in range(n):
            p = assign[v]
            conn = np.zeros(k)
            np.add.at(conn, assign, adj[v])
            gains = conn - conn[p]
            gains[p] = -np.inf
            feas = loads + w[v] <= cap + 1e-6
            feas[p] = False
            gains = np.where(feas, gains, -np.inf)
            j = int(gains.argmax())
            if gains[j] > 1e-9:
                loads[p] -= w[v]
                loads[j] += w[v]
                assign[v] = j
                moved = True
        if not moved:
            break
    return assign


def spectral_fm(g, k, eps, rng=None):
    return fm_refine(spectral_partition(g, k), g, k, eps)


def refine(assign, g, k, eps):
    return fm_refine(assign, g, k, eps)


BASELINES = {"random": random_partition, "ldg": ldg, "spectral": lambda g, k, eps, rng=None: _repair(
    spectral_partition(g, k), g["adj"], g["w"], k, capacity(g["w"], k, eps)), "spectral_fm": spectral_fm}
