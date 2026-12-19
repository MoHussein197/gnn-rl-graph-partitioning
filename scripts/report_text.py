"""Static (result-independent) text of the report. Result-dependent text lives in build_report.py."""

TITLE = "Multi-Objective Graph Partitioning Using GNN + Reinforcement Learning"
SUBTITLE = "Project 3 — Graph Neural Networks + Reinforcement Learning (Undergraduate Project Assignment)"

INTRO = [
    "Graph partitioning splits the nodes of a (weighted) graph into k groups of bounded total weight so that the weight of "
    "edges crossing between groups (the edge cut) is as small as possible. It underlies parallel and distributed computing "
    "(placing tasks on processors while limiting communication), sparse linear algebra, circuit layout and graph databases. "
    "The problem is NP-hard, and the strongest practical solvers (METIS, KaHIP) are carefully engineered multilevel "
    "heuristics rather than learned models.",
    "This project studies whether a policy that combines a Graph Neural Network (GNN) encoder with reinforcement learning "
    "(RL) can learn a good constructive partitioning heuristic: nodes are streamed one at a time and the policy assigns each "
    "to a partition. The setting is deliberately small (graphs of 24–64 nodes at training time, k = 4 or 2) so that every "
    "component can be compared fairly against baselines with multiple random seeds.",
]
RQS = [
    "RQ1. Does a GNN + PPO partitioner outperform simple non-learned constructive heuristics (random, LDG streaming greedy) under the same capacity constraint?",
    "RQ2. Does message passing help? (GNN-encoded PPO vs. the same PPO with a per-node MLP encoder, and vs. a non-RL GNN trained with a relaxed cut loss.)",
    "RQ3. How well does the learned policy generalise to larger graphs, unseen graph families, perturbed topologies and real-world graphs?",
    "RQ4. How does the reward weight of the balance term affect the cut/balance trade-off?",
]
SCOPE = ("Scope. Only k-way partitioning of undirected weighted graphs with node loads is studied; the policy is trained "
         "separately for each k. No claim is made that the method beats METIS/KaHIP: the strongest baseline here is a "
         "spectral + Fiduccia–Mattheyses (FM) heuristic implemented by us.")

RELATED = [
    ("Graph partitioning heuristics.",
     "Multilevel schemes such as METIS (Karypis & Kumar, 1998) and KaHIP (Sanders & Schulz, 2013) dominate practice. "
     "Classical building blocks used as baselines here are spectral bisection with the Fiedler vector (Fiedler, 1973; Pothen, Simon & Liou, 1990), "
     "Kernighan–Lin (1970) / Fiduccia–Mattheyses (1982) local refinement, and one-pass streaming heuristics such as Linear Deterministic Greedy (LDG; Stanton & Kliot, 2012)."),
    ("Graph neural networks.",
     "GNNs build node embeddings by repeated neighbourhood aggregation. We use GraphSAGE with mean aggregation (Hamilton, Ying & Leskovec, 2017); "
     "GCN (Kipf & Welling, 2017) and GAT (Veličković et al., 2018) are common alternatives."),
    ("Reinforcement learning for combinatorial optimisation.",
     "Khalil et al. (2017) combine graph embeddings with Q-learning to construct solutions for graph problems; Kool, van Hoof & Welling (2019) train attention-based "
     "policies for routing. Bengio, Lodi & Prouvost (2021) survey the field. Mirhoseini et al. (2021) apply RL to chip floor-planning, a placement problem closely related to partitioning."),
    ("Learning-based graph partitioning.",
     "GAP (Nazi et al., 2019) trains a GNN with a differentiable relaxation of the normalised cut and balance, without RL; we re-implement this idea as a non-RL GNN baseline. "
     "Gatti et al. (2022) combine GNNs with an advantage actor-critic agent for bisection and nested dissection and report quality comparable to METIS, SCOTCH and spectral partitioning on their graph classes."),
    ("Policy optimisation and constraints.",
     "We use PPO (Schulman et al., 2017) with generalised advantage estimation (Schulman et al., 2016). Hard feasibility constraints are enforced with invalid-action masking, "
     "which yields valid policy gradients and scales better than negative-reward penalties (Huang & Ontañón, 2022); this is tested as an ablation."),
]

DATASET = [
    "No external dataset is required: instances are generated on the fly by seeded generators (src/gpart/graphs.py) and are therefore fully reproducible and licence-free. "
    "Graphs are undirected, weighted on nodes (task load ∈ {1,2,3}, probabilities 0.5/0.3/0.2) and on edges (communication ∈ {1,2,3}, probabilities 0.6/0.3/0.1).",
    "Training families (seen): stochastic block model (SBM; 2–6 blocks; Holland et al., 1983), random geometric graph (RGG; Penrose, 2003) and Barabási–Albert preferential attachment (BA; Barabási & Albert, 1999), with n ∈ [24, 64] nodes. "
    "Unseen families (generalisation only): Watts–Strogatz small-world (WS; Watts & Strogatz, 1998), Erdős–Rényi (ER; Erdős & Rényi, 1959) and noisy 2-D grids.",
    "Real-world topologies bundled with NetworkX (no download): Zachary's karate club (34 nodes; Zachary, 1977), Les Misérables co-appearance network (77 nodes; Knuth, 1993) and the Davis Southern Women network (32 nodes; Davis, Gardner & Gardner, 1941). "
    "Only the topology is real: node loads are synthetic, drawn with 20 independent seeds per graph. These three graphs are tiny, so conclusions on them are anecdotal.",
    "Splits and leakage control. Training batches are generated from seed namespace 10,000,000 + seed·100,003 + iteration; validation graphs (64, used only for checkpoint selection) from namespace 1,000,000; "
    "test graphs from 2,000,000. The namespaces never overlap, so no graph is shared between splits. The test sets are: in-distribution (200 graphs, n ∈ [24, 64]); size generalisation (100 graphs with n = 100, 40 graphs with n = 200); "
    "unseen families (60 graphs each); topology noise (10 % and 20 % of edges deleted and the same number of random edges inserted, on 100 test graphs); heavy-tailed node loads ∈ {1..8} (100 graphs); and the real graphs.",
    "Limitations. Synthetic graphs capture community structure, degree heterogeneity and locality but not the full variety of real workloads; the streaming order (BFS from the heaviest node) is fixed and shared by all constructive methods; sizes up to 200 are small compared with industrial instances.",
]

METHOD = [
    ("Problem and graph representation.",
     "A graph instance G = (V, E, w, c) has nodes (tasks) with load w_v, edges with communication weight c_uv, and a streaming order π. "
     "The graph is static, undirected, weighted and homogeneous; the graph state changes only through the growing partial assignment. "
     "Capacity constraint: every partition j must satisfy L_j ≤ cap = max(⌊(1+ε)W/k⌋, ⌈W/k⌉) with W = Σ w_v (ε = 0.1 for the main experiments)."),
    ("MDP.",
     "State s_t: graph, partial assignment, current node v_t = π(t), partition loads. Action a_t ∈ {0..k−1}: partition for v_t. "
     "Transition: deterministic, v_t is assigned and t advances. Episode: terminates after |V| steps. Discount γ = 1 (finite horizon). "
     "Reward: r_t = −Δcut_t / W_E − λ (Φ_{t+1} − Φ_t) − ρ·[infeasible], where Δcut_t is the weight of newly cut edges, W_E the total edge weight and Φ_t = (1/k) Σ_j ((L_j − S_t/k)/(W/k))² the variance of normalised loads. "
     "The return telescopes to −(final cut ratio) − λ·(final load variance), so the two objectives are reported separately and λ (default 20) controls their trade-off. "
     "Feasibility: infeasible partitions (L_j + w_v > cap) are masked out of the policy; if none is feasible (possible with weighted nodes) the least-loaded partition is allowed and counted as a violation."),
    ("Node features.",
     "Per node: normalised load, normalised weighted degree, assigned flag, current-node flag and (k) one-hot of the assigned partition. Per (current node, partition): load fraction, remaining slack, edge weight from v_t into the partition (relative to its degree), share of nodes, feasibility flag."),
    ("GNN encoder.",
     "Linear input layer, then 3 GraphSAGE layers h' = LayerNorm(h + ReLU(W_s h + W_n · D⁻¹A h)) with hidden size 64 and weighted mean aggregation, recomputed at every step because the assignment features change."),
    ("Policy and value heads.",
     "For every partition j the actor scores f([h_v, ctx_j, pool_j, h_v ⊙ pool_j]) where pool_j is the mean embedding of nodes already placed in j; f is a shared 3-layer MLP, so the policy is equivariant to partition relabelling. "
     "The critic maps [mean embedding, mean embedding of assigned nodes, progress, sorted normalised loads] to a value."),
    ("Training algorithm.",
     "Masked PPO with GAE (λ_GAE = 0.95), clip 0.2, 4 epochs, minibatch 256, Adam (lr 10⁻³), entropy coefficient 0.003, reward scale 10, critic-target normalisation with EMA statistics, "
     "32 new training graphs per iteration (all of equal size, n drawn uniformly from [24, 64]) and 500 iterations (16,000 training graphs). "
     "The checkpoint with the best validation return (every 25 iterations) is used for testing."),
    ("Implementation note.",
     "PyTorch Geometric and Stable-Baselines3 are not used. The graphs are small, so a dense batched GraphSAGE is simple and fast; and an own PPO makes the action-masking, "
     "per-step recomputation of embeddings and batched padded environments transparent. The environment follows the Gymnasium API (GymPartitionEnv) and a batched variant is used for training; "
     "tests/test_env.py checks that incremental rewards telescope to the reference metrics and that the Gymnasium API passes gymnasium's env checker."),
]

PSEUDO = [
    "for iteration = 1..500:",
    "    sample 32 graphs (same n) from the training generator; reset the batched environment",
    "    for t = 1..n:  # stream nodes in order π",
    "        h ← GraphSAGE(graph, current assignment);  logits_j ← actor(h_v, ctx_j, pool_j)  (infeasible j masked)",
    "        sample a_t ~ softmax(logits);  r_t ← −Δcut/W_E − λ ΔΦ;  store (s_t, a_t, log π, V, r_t)",
    "    compute GAE advantages; for 4 epochs and minibatches of 256 transitions: PPO clipped loss + value loss − entropy bonus",
    "    every 25 iterations: greedy rollout on 64 validation graphs; keep the best checkpoint",
]

SETUP = [
    ("Compared methods.",
     "(1) Random feasible assignment; (2) LDG streaming greedy; (3) recursive spectral bisection; (4) spectral + FM refinement (strongest classical baseline); (5) LDG + FM; "
     "(6) GAP-style GNN, non-RL (3 GraphSAGE layers, Laplacian-eigenvector positional features, relaxed cut + balance loss, argmax decoding + capacity repair); "
     "(7) PPO with a per-node MLP encoder (no message passing; RL baseline without GNN); (8) GNN + PPO (proposed). "
     "Ablations of (8): no partition-pool context in the actor (ppo_noctx) and no action masking with a −1 penalty per infeasible action (ppo_nomask). "
     "Post-hoc variants (7)/(8) + FM refinement are reported separately to show complementarity; they are not part of the learned policy."),
    ("Fair budget.",
     "All learned methods are trained with the same budget: 500 iterations × 32 graphs, same graph stream, hidden size 64, 3 layers, same optimiser settings, one fixed hyper-parameter set that was chosen a priori "
     "and adjusted only in a small pilot on a few validation graphs using one MLP/GNN-PPO seed (learning rate, minibatch size, entropy coefficient, value normalisation); the same setting is used for all RL variants. "
     "GAP uses the same budget with its own learning rate (10⁻³). No per-method tuning beyond this was done, which may disadvantage methods whose optimum differs."),
    ("Seeds and statistics.",
     "Learned methods: 5 independent training seeds for the main k = 4 experiment (3 for k = 2 and for the λ sweep). We report mean ± standard deviation over seeds of the per-seed test mean. "
     "Deterministic baselines have no seed variance: we report the mean over test graphs with a 95 % bootstrap confidence half-width (marked *), which is not directly comparable to a between-seed std."),
    ("Metrics.",
     "Cut ratio = cut weight / total edge weight; imbalance = max_j L_j/(W/k) − 1; over-cap rate = fraction of graphs where some partition exceeds the cap; cost J = cut ratio + λ·Φ (the quantity RL optimises); "
     "runtime (ms per graph, one CPU thread, batch of one) and training time."),
    ("Hardware / software.",
     "CPU only (20-core laptop-class machine, 15 training runs executed in parallel with one thread each); Python 3.14, PyTorch 2.15, NumPy 2.5, NetworkX 3.7, Gymnasium 1.4. Runtimes under parallel load are inflated relative to an idle machine; the single-graph inference timings were taken after training had finished."),
]

REFERENCES = [
    "Barabási, A.-L. & Albert, R. (1999). Emergence of scaling in random networks. Science, 286(5439), 509–512.",
    "Bengio, Y., Lodi, A. & Prouvost, A. (2021). Machine learning for combinatorial optimization: a methodological tour d'horizon. European Journal of Operational Research, 290(2), 405–421.",
    "Davis, A., Gardner, B. B. & Gardner, M. R. (1941). Deep South. University of Chicago Press.",
    "Erdős, P. & Rényi, A. (1959). On random graphs I. Publicationes Mathematicae, 6, 290–297.",
    "Fiduccia, C. M. & Mattheyses, R. M. (1982). A linear-time heuristic for improving network partitions. Proc. 19th Design Automation Conference, 175–181.",
    "Fiedler, M. (1973). Algebraic connectivity of graphs. Czechoslovak Mathematical Journal, 23(2), 298–305.",
    "Gatti, A., Hu, Z., Smidt, T., Ng, E. G. & Ghysels, P. (2022). Graph partitioning and sparse matrix ordering using reinforcement learning and graph neural networks. Journal of Machine Learning Research, 23(303), 1–28.",
    "Hamilton, W. L., Ying, R. & Leskovec, J. (2017). Inductive representation learning on large graphs. NeurIPS 30.",
    "Holland, P. W., Laskey, K. B. & Leinhardt, S. (1983). Stochastic blockmodels: first steps. Social Networks, 5(2), 109–137.",
    "Huang, S. & Ontañón, S. (2022). A closer look at invalid action masking in policy gradient algorithms. The International FLAIRS Conference Proceedings, 35. doi:10.32473/flairs.v35i.130584.",
    "Karypis, G. & Kumar, V. (1998). A fast and high quality multilevel scheme for partitioning irregular graphs. SIAM Journal on Scientific Computing, 20(1), 359–392.",
    "Kernighan, B. W. & Lin, S. (1970). An efficient heuristic procedure for partitioning graphs. Bell System Technical Journal, 49(2), 291–307.",
    "Khalil, E., Dai, H., Zhang, Y., Dilkina, B. & Song, L. (2017). Learning combinatorial optimization algorithms over graphs. NeurIPS 30.",
    "Kipf, T. N. & Welling, M. (2017). Semi-supervised classification with graph convolutional networks. ICLR.",
    "Knuth, D. E. (1993). The Stanford GraphBase: A Platform for Combinatorial Computing. Addison-Wesley.",
    "Kool, W., van Hoof, H. & Welling, M. (2019). Attention, learn to solve routing problems! ICLR.",
    "Mirhoseini, A. et al. (2021). A graph placement methodology for fast chip design. Nature, 594, 207–212.",
    "Nazi, A., Hang, W., Goldie, A., Ravi, S. & Mirhoseini, A. (2019). GAP: Generalizable approximate graph partitioning framework. arXiv:1903.00614.",
    "Penrose, M. (2003). Random Geometric Graphs. Oxford University Press.",
    "Pothen, A., Simon, H. D. & Liou, K.-P. (1990). Partitioning sparse matrices with eigenvectors of graphs. SIAM Journal on Matrix Analysis and Applications, 11(3), 430–452.",
    "Sanders, P. & Schulz, C. (2013). Think locally, act globally: highly balanced graph partitioning. Proc. SEA 2013, LNCS 7933, 164–175.",
    "Schulman, J., Moritz, P., Levine, S., Jordan, M. & Abbeel, P. (2016). High-dimensional continuous control using generalized advantage estimation. ICLR.",
    "Schulman, J., Wolski, F., Dhariwal, P., Radford, A. & Klimov, O. (2017). Proximal policy optimization algorithms. arXiv:1707.06347.",
    "Stanton, I. & Kliot, G. (2012). Streaming graph partitioning for large distributed graphs. Proc. KDD 2012, 1222–1230.",
    "Towers, M. et al. (2024). Gymnasium: a standard interface for reinforcement learning environments. arXiv:2407.17032.",
    "Veličković, P. et al. (2018). Graph attention networks. ICLR.",
    "Watts, D. J. & Strogatz, S. H. (1998). Collective dynamics of 'small-world' networks. Nature, 393, 440–442.",
    "Zachary, W. W. (1977). An information flow model for conflict and fission in small groups. Journal of Anthropological Research, 33(4), 452–473.",
]
REF_NOTE = ("Bibliographic check: Gatti et al. (2022), Nazi et al. (2019) and Huang & Ontañón (2022) were checked against their publisher/arXiv pages during this project; "
            "the remaining entries are standard references given from memory and should be re-verified against the originals before formal submission.")
