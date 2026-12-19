"""Sequential k-way graph-partitioning environment.

Nodes are visited one at a time in a fixed streaming order; the agent assigns the current node to
one of k partitions. A partition may not exceed `cap = max(floor((1+eps) W / k), ceil(W / k))`
(W = total node weight). Infeasible partitions are masked out (hard constraint). If no partition
can take the node (only possible with weighted nodes), the least-loaded one is allowed and the
episode is flagged as a violation.

Reward (undiscounted, gamma = 1):
    r_t = - dcut_t / W_E  -  lam * (Phi_{t+1} - Phi_t)  -  rho * [infeasible action taken]
where dcut_t is the weight of newly cut edges, W_E the total edge weight and
Phi_t = 1/k * sum_j ((L_j - S_t/k) / avg)^2 the (partial) variance of normalised loads
(S_t = assigned weight, avg = W/k). The return telescopes to
-(final cut ratio) - lam * (final load variance) - rho * #violations.

The class is batched (B graphs, padded to N nodes) for fast training; `GymPartitionEnv` wraps it
as a standard Gymnasium environment (B = 1).
"""
from __future__ import annotations

import numpy as np
import torch

try:
    import gymnasium as gym
    from gymnasium import spaces
except Exception:  # pragma: no cover - gymnasium is optional for training
    gym = None

NODE_STATIC = 4  # w_norm, deg_norm, assigned, is_current (then k one-hot columns)
CTX_DIM = 5


class BatchedPartitionEnv:
    def __init__(self, graphs, k: int, eps: float = 0.1, lam: float = 20.0, rho: float = 1.0,
                 mask_actions: bool = True, device="cpu"):
        self.k, self.eps, self.lam, self.rho, self.mask_actions = k, eps, lam, rho, mask_actions
        self.device = torch.device(device)
        B = len(graphs)
        N = max(g["n"] for g in graphs)
        self.B, self.N = B, N
        A = np.zeros((B, N, N), np.float32)
        w = np.zeros((B, N), np.float32)
        order = np.zeros((B, N), np.int64)
        valid = np.zeros((B, N), bool)
        for b, g in enumerate(graphs):
            n = g["n"]
            A[b, :n, :n] = g["adj"]
            w[b, :n] = g["w"]
            order[b, :n] = g["order"]
            valid[b, :n] = True
        t = lambda x: torch.as_tensor(x, device=self.device)
        self.A, self.w, self.order, self.valid = t(A), t(w), t(order), t(valid)
        self.n = self.valid.sum(1)                                       # [B]
        self.W = self.w.sum(1)                                           # [B]
        self.avg = self.W / k
        self.cap = torch.maximum(torch.floor((1 + eps) * self.W / k), torch.ceil(self.W / k))
        self.WE = self.A.sum((1, 2)) / 2                                 # total edge weight
        self.WE = torch.clamp(self.WE, min=1e-6)
        self.deg = self.A.sum(2)                                         # weighted degree
        vf = self.valid.float()
        mean_w = (self.w.sum(1) / self.n)[:, None]
        mean_d = (self.deg.sum(1) / self.n)[:, None].clamp(min=1e-6)
        self.w_norm = self.w / mean_w * vf
        self.deg_norm = self.deg / mean_d * vf
        # row-normalised adjacency used for GraphSAGE mean aggregation
        self.A_norm = self.A / self.deg.clamp(min=1e-6)[:, :, None]
        self.reset()

    # ------------------------------------------------------------------ dynamics
    def reset(self):
        B, N, k = self.B, self.N, self.k
        self.t = 0
        self.assign = torch.full((B, N), -1, dtype=torch.long, device=self.device)
        self.loads = torch.zeros(B, k, device=self.device)
        self.cut = torch.zeros(B, device=self.device)
        self.violations = torch.zeros(B, device=self.device)
        self.ret = torch.zeros(B, device=self.device)
        self._cache = self.obs()
        return self._cache

    @property
    def active(self):
        return self.t < self.n                                           # [B] bool

    @property
    def done(self):
        return self.t >= self.N

    def _phi(self, loads):
        S = loads.sum(1, keepdim=True)
        return (((loads - S / self.k) / self.avg[:, None]) ** 2).mean(1)

    def current(self):
        idx = torch.clamp(torch.tensor(self.t, device=self.device), max=self.N - 1)
        return self.order[:, idx]                                        # [B]

    def obs(self):
        B, N, k = self.B, self.N, self.k
        ar = torch.arange(B, device=self.device)
        cur = self.current()
        assigned = (self.assign >= 0)
        oh = torch.zeros(B, N, k, device=self.device)
        a_clamped = self.assign.clamp(min=0)
        oh.scatter_(2, a_clamped[:, :, None], assigned[:, :, None].float())
        is_cur = torch.zeros(B, N, device=self.device)
        is_cur[ar, cur] = 1.0
        x = torch.cat([self.w_norm[:, :, None], self.deg_norm[:, :, None],
                       assigned[:, :, None].float(), is_cur[:, :, None], oh], dim=2)
        wv = self.w[ar, cur]                                             # [B]
        conn = torch.einsum("bn,bnk->bk", self.A[ar, cur], oh)           # edge weight from v into each partition
        dv = self.deg[ar, cur].clamp(min=1e-6)
        feas = (self.loads + wv[:, None]) <= self.cap[:, None] + 1e-6
        none = ~feas.any(1)
        if none.any():
            feas[none, self.loads[none].argmin(1)] = True
        cnt = oh.sum(1)
        ctx = torch.stack([self.loads / self.avg[:, None],
                           (self.cap[:, None] - self.loads - wv[:, None]) / self.avg[:, None],
                           conn / dv[:, None],
                           cnt / self.n[:, None],
                           feas.float()], dim=2)                         # [B, k, CTX_DIM]
        mask = feas if self.mask_actions else torch.ones_like(feas)
        mask = mask | (~self.active)[:, None]                            # finished envs: anything goes
        return {"A_norm": self.A_norm, "x": x, "cur": cur, "ctx": ctx, "mask": mask,
                "valid": self.valid, "feas": feas, "progress": (self.t / self.n.float()).clamp(max=1.0),
                "loads_norm": self.loads / self.avg[:, None]}

    def step(self, action: torch.Tensor):
        """action: [B] long. Returns (obs, reward[B], done:bool, info)."""
        B = self.B
        ar = torch.arange(B, device=self.device)
        act = self.active
        cur = self.current()
        o = self._cache
        infeasible = (~o["feas"][ar, action]) & act
        wv = self.w[ar, cur]
        # newly cut edge weight: edges from cur to already-assigned nodes in other partitions
        nb_assigned = (self.assign >= 0)
        diff = (self.assign != action[:, None]) & nb_assigned
        dcut = (self.A[ar, cur] * diff.float()).sum(1) * act.float()
        phi_before = self._phi(self.loads)
        add = torch.zeros_like(self.loads)
        add[ar, action] = wv * act.float()
        self.loads = self.loads + add
        phi_after = self._phi(self.loads)
        new_assign = self.assign.clone()
        new_assign[ar, cur] = torch.where(act, action, new_assign[ar, cur])
        self.assign = new_assign
        reward = -(dcut / self.WE) - self.lam * (phi_after - phi_before) - self.rho * infeasible.float()
        reward = reward * act.float()
        self.cut = self.cut + dcut
        self.violations = self.violations + infeasible.float()
        self.ret = self.ret + reward
        self.t += 1
        self._cache = self.obs()
        return self._cache, reward, self.done, {"infeasible": infeasible}

    # ------------------------------------------------------------------ metrics
    def metrics(self):
        """Final per-graph metrics (call after the episode finished)."""
        cut_ratio = self.cut / self.WE
        imbalance = self.loads.max(1).values / self.avg - 1.0
        over_cap = (self.loads > self.cap[:, None] + 1e-6).any(1).float()
        return {"cut_ratio": cut_ratio, "imbalance": imbalance, "over_cap": over_cap,
                "phi": self._phi(self.loads), "violations": self.violations, "return": self.ret}


def assignment_metrics(adj, w, assign, k, eps):
    """Reference (non-incremental) metric computation for a complete assignment (NumPy)."""
    adj = np.asarray(adj)
    assign = np.asarray(assign)
    diff = assign[:, None] != assign[None, :]
    cut = float((adj * diff).sum() / 2)
    WE = max(float(adj.sum() / 2), 1e-6)
    loads = np.bincount(assign, weights=w, minlength=k)
    W = float(w.sum())
    avg = W / k
    cap = max(np.floor((1 + eps) * W / k), np.ceil(W / k))
    phi = float((((loads - avg) / avg) ** 2).mean())
    return {"cut_ratio": cut / WE, "imbalance": float(loads.max() / avg - 1.0), "phi": phi,
            "over_cap": float((loads > cap + 1e-6).any()), "loads": loads, "cap": cap}


if gym is not None:
    class GymPartitionEnv(gym.Env):
        """Gymnasium wrapper around one graph (episode = assign every node once)."""
        metadata = {"render_modes": []}

        def __init__(self, graph_fn, k=4, eps=0.1, lam=20.0, max_nodes=64, seed=0):
            super().__init__()
            self.graph_fn, self.k, self.eps, self.lam, self.max_nodes = graph_fn, k, eps, lam, max_nodes
            self._rng = np.random.default_rng(seed)
            N = max_nodes
            self.action_space = spaces.Discrete(k)
            self.observation_space = spaces.Dict({
                "adj": spaces.Box(0, np.inf, (N, N), np.float32),
                "x": spaces.Box(-np.inf, np.inf, (N, NODE_STATIC + k), np.float32),
                "ctx": spaces.Box(-np.inf, np.inf, (k, CTX_DIM), np.float32),
                "cur": spaces.Discrete(N),
                "action_mask": spaces.MultiBinary(k),
            })

        def _obs(self, o):
            N = self.max_nodes
            n = self.env.N
            adj = np.zeros((N, N), np.float32)
            x = np.zeros((N, NODE_STATIC + self.k), np.float32)
            adj[:n, :n] = self.env.A[0].cpu().numpy()
            x[:n] = o["x"][0].cpu().numpy()
            return {"adj": adj, "x": x, "ctx": o["ctx"][0].cpu().numpy(), "cur": int(o["cur"][0]),
                    "action_mask": o["mask"][0].cpu().numpy().astype(np.int8)}

        def reset(self, *, seed=None, options=None):
            super().reset(seed=seed)
            if seed is not None:
                self._rng = np.random.default_rng(seed)
            g = self.graph_fn(self._rng)
            assert g["n"] <= self.max_nodes
            self.env = BatchedPartitionEnv([g], self.k, self.eps, self.lam)
            return self._obs(self.env.obs()), {}

        def step(self, action):
            o, r, done, info = self.env.step(torch.tensor([int(action)]))
            terminated = bool(self.env.t >= self.env.n[0])
            info = {"infeasible": bool(info["infeasible"][0])}
            if terminated:
                info.update({k_: float(v[0]) for k_, v in self.env.metrics().items()})
            return self._obs(o), float(r[0]), terminated, False, info
