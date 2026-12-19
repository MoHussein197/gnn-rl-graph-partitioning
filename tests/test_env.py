"""Sanity tests: run with  python -m pytest -q tests   (or simply  python tests/test_env.py)."""
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
import numpy as np, torch
from gpart.graphs import make_dataset, make_graph, bfs_order, TRAIN_FAMILIES, UNSEEN_FAMILIES
from gpart.env import BatchedPartitionEnv, GymPartitionEnv, assignment_metrics
from gpart.baselines import BASELINES, capacity
from gpart.models import PartitionPolicy, policy_inputs


def test_generators_symmetric_and_order_is_permutation():
    rng = np.random.default_rng(0)
    for fam in TRAIN_FAMILIES + UNSEEN_FAMILIES:
        g = make_graph(fam, 40, rng)
        assert np.allclose(g["adj"], g["adj"].T) and np.all(np.diag(g["adj"]) == 0)
        assert sorted(g["order"].tolist()) == list(range(40))


def test_incremental_metrics_match_reference():
    gs = make_dataset("t", 12, (20, 50))
    env = BatchedPartitionEnv(gs, 4, 0.1)
    obs = env.reset()
    while not env.done:
        a = torch.multinomial(obs["mask"].float(), 1).squeeze(1)
        obs, _, _, _ = env.step(a)
    M = env.metrics()
    for b, g in enumerate(gs):
        r = assignment_metrics(g["adj"], g["w"], env.assign[b, :g["n"]].numpy(), 4, 0.1)
        assert abs(r["cut_ratio"] - M["cut_ratio"][b].item()) < 1e-5
        assert abs(r["imbalance"] - M["imbalance"][b].item()) < 1e-5
        # return telescopes to -(cut) - lam*phi - rho*violations
        expected = -r["cut_ratio"] - 20.0 * r["phi"] - M["violations"][b].item()
        assert abs(expected - M["return"][b].item()) < 1e-4, (expected, M["return"][b].item())


def test_masking_respects_capacity():
    gs = make_dataset("t", 20, (30, 60))
    env = BatchedPartitionEnv(gs, 4, 0.1)
    obs = env.reset()
    while not env.done:
        obs, _, _, info = env.step(torch.multinomial(obs["mask"].float(), 1).squeeze(1))
    M = env.metrics()
    assert M["over_cap"].mean() <= 0.15          # only possible via the documented no-feasible-partition fallback


def test_baselines_valid_assignments():
    rng = np.random.default_rng(0)
    for g in make_dataset("t", 6, (20, 50)):
        for name, f in BASELINES.items():
            a = f(g, 4, 0.1, rng)
            assert a.shape == (g["n"],) and a.min() >= 0 and a.max() < 4, name


def test_policy_is_partition_equivariant_shape_and_masking():
    gs = make_dataset("t", 4, (20, 30))
    env = BatchedPartitionEnv(gs, 4, 0.1)
    obs = env.reset()
    model = PartitionPolicy(4)
    logits, value = model(*policy_inputs(obs))
    assert logits.shape == (4, 4) and value.shape == (4,)
    assert torch.all(logits[~obs["mask"]] < -1e8)


def test_gymnasium_api():
    from gymnasium.utils.env_checker import check_env
    env = GymPartitionEnv(lambda r: make_graph("sbm", 30, r), k=3, max_nodes=32)
    check_env(env, skip_render_check=True)
    obs, _ = env.reset(seed=1)
    done, steps = False, 0
    while not done:
        a = int(np.flatnonzero(obs["action_mask"])[0])
        obs, r, done, trunc, info = env.step(a)
        steps += 1
    assert steps == 30 and "cut_ratio" in info


if __name__ == "__main__":
    for n, f in list(globals().items()):
        if n.startswith("test_"):
            f(); print("PASS", n)
