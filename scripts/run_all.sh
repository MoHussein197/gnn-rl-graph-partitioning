#!/usr/bin/env bash
# Train every run of every experiment (parallel, 1 CPU thread each), then evaluate and plot.
#   bash scripts/run_all.sh [N_PARALLEL]
set -euo pipefail
cd "$(dirname "$0")/.."
PY=${PY:-.venv/bin/python}
P=${1:-14}
mkdir -p logs
# heavy (GNN-based PPO) jobs first so that the cheap ones fill the gaps at the end
python3 - <<'PYEOF' > logs/joblist.txt
import json
C = json.load(open("configs/experiments.json"))
jobs = []
for exp, e in C["experiments"].items():
    for m in e["methods"]:
        for s in e["seeds"]:
            heavy = 0 if (m.startswith("ppo") and m != "ppo_mlp") else 1
            jobs.append((heavy, exp, m, s))
for _, exp, m, s in sorted(jobs):
    print(exp, m, s)
PYEOF
cat logs/joblist.txt | xargs -P "$P" -L 1 bash -c '[ -f checkpoints/$0/$1/seed$2/model.pt ] || '"$PY"' -u scripts/train.py --exp $0 --method $1 --seed $2 > logs/$0_$1_seed$2.log 2>&1'
for exp in main_k4 main_k2 lam_0 lam_2 lam_10 lam_50 lam_250; do $PY scripts/evaluate.py --exp $exp; done
$PY scripts/make_plots.py
