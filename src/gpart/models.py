"""GNN encoder + partition-equivariant actor-critic head (pure PyTorch, dense batched graphs)."""
from __future__ import annotations

import torch
import torch.nn as nn

from .env import CTX_DIM, NODE_STATIC


class SAGELayer(nn.Module):
    """GraphSAGE (mean aggregator, weighted by edge weights) with residual connection + LayerNorm."""

    def __init__(self, dim):
        super().__init__()
        self.self_lin = nn.Linear(dim, dim)
        self.nbr_lin = nn.Linear(dim, dim, bias=False)
        self.norm = nn.LayerNorm(dim)

    def forward(self, h, A_norm):
        out = torch.relu(self.self_lin(h) + self.nbr_lin(torch.bmm(A_norm, h)))
        return self.norm(h + out)


class MLPLayer(nn.Module):
    """Per-node layer with *no* message passing (used for the non-GNN ablation/baseline)."""

    def __init__(self, dim):
        super().__init__()
        self.lin = nn.Linear(dim, dim)
        self.norm = nn.LayerNorm(dim)

    def forward(self, h, A_norm):
        return self.norm(h + torch.relu(self.lin(h)))


class PartitionPolicy(nn.Module):
    """Actor-critic for sequential k-way partitioning.

    encoder : node features (incl. the current partial assignment) -> node embeddings h_u
              (GraphSAGE layers if `use_gnn`, otherwise per-node MLP layers with identical size)
    actor   : for each partition j score  f([h_v, ctx_j, pool_j, h_v * pool_j]) where v is the
              current node, ctx_j are scalar partition features (load, slack, edge weight from v
              into j, ...) and pool_j is the mean embedding of nodes already placed in j.
              The scoring MLP is shared across partitions => equivariant to partition relabelling.
    critic  : MLP over mean node embedding, mean embedding of assigned nodes, progress and
              sorted partition loads.
    """

    def __init__(self, k, hidden=64, layers=3, use_gnn=True, use_pool_ctx=True):
        super().__init__()
        self.k, self.hidden, self.use_gnn, self.use_pool_ctx = k, hidden, use_gnn, use_pool_ctx
        self.inp = nn.Linear(NODE_STATIC + k, hidden)
        layer = SAGELayer if use_gnn else MLPLayer
        self.layers = nn.ModuleList([layer(hidden) for _ in range(layers)])
        head_in = hidden + CTX_DIM + (2 * hidden if use_pool_ctx else 0)
        self.actor = nn.Sequential(nn.Linear(head_in, hidden), nn.ReLU(), nn.Linear(hidden, hidden),
                                   nn.ReLU(), nn.Linear(hidden, 1))
        self.critic = nn.Sequential(nn.Linear(2 * hidden + 1 + k, hidden), nn.ReLU(),
                                    nn.Linear(hidden, 1))

    def encode(self, A_norm, x):
        h = torch.relu(self.inp(x))
        for layer in self.layers:
            h = layer(h, A_norm)
        return h

    def forward(self, A_norm, x, cur, ctx, mask, valid, progress, loads_norm):
        B = x.shape[0]
        ar = torch.arange(B, device=x.device)
        h = self.encode(A_norm, x)
        hv = h[ar, cur]                                                  # [B, H]
        oh = x[:, :, NODE_STATIC:]                                       # [B, N, k] assigned one-hot
        cnt = oh.sum(1)                                                  # [B, k]
        pool = torch.einsum("bnk,bnh->bkh", oh, h) / cnt.clamp(min=1.0)[:, :, None]
        feats = [hv[:, None, :].expand(-1, self.k, -1), ctx]
        if self.use_pool_ctx:
            feats += [pool, hv[:, None, :] * pool]
        logits = self.actor(torch.cat(feats, dim=2)).squeeze(-1)         # [B, k]
        logits = logits.masked_fill(~mask, -1e9)
        vf = valid.float()[:, :, None]
        h_mean = (h * vf).sum(1) / vf.sum(1).clamp(min=1.0)
        asg = x[:, :, 2:3] * vf
        h_asg = (h * asg).sum(1) / asg.sum(1).clamp(min=1.0)
        sorted_loads = torch.sort(loads_norm, dim=1).values
        value = self.critic(torch.cat([h_mean, h_asg, progress[:, None], sorted_loads], dim=1)).squeeze(-1)
        return logits, value


def policy_inputs(obs):
    return (obs["A_norm"], obs["x"], obs["cur"], obs["ctx"], obs["mask"], obs["valid"],
            obs["progress"], obs["loads_norm"])
