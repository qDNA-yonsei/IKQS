# IKQS

Single-seed experiments for Krylov subspace based combinatorial optimization.
Each notebook builds one instance with `SEED = 0`, runs one method, and reports its objective and normalized score.

| Problem | Qubits | Methods |
| --- | --- | --- |
| [MaxCut](experiments/maxcut) | 16, 32, 64, 154 | Random, GW, SA, QAOA, IKQS |
| [Weighted MIS](experiments/mis) | 16, 32, 64, 154 | Random, SA, QAOA, IKQS |
| [Weighted Max2SAT](experiments/max2sat) | 118 | Random, SA, IQP, IKQS |

## Run

Use Python 3.11 in a fresh environment. From the repository root, run

```bash
python -m pip install -r requirements.txt
python -m jupyter lab
```

Start with [16-qubit MaxCut SA](experiments/maxcut/16qubits/sa.ipynb).
Run cells in order. Large random baselines draw up to 8,388,608 samples and may require several GB of memory.

QAOA, IQP and IKQS submit IBM Quantum jobs. Check backend access, session support and shot budgets first. Enter `API_KEY` locally and set `INSTANCE` if needed. Clear credentials and outputs before committing. Hardware samples vary across runs.

## Sampling configuration

The [paper](https://arxiv.org/abs/2612.28270) lists the IKQS settings in Extended Data Table 1 (Table 1 in the preprint). Each notebook runs one instance with seed 0.

| Problem | Qubits | Shots per circuit | Krylov dimension | Iterations | Total shots |
| --- | ---: | ---: | ---: | ---: | ---: |
| MaxCut | 16 | 64 | 4 | 8 | 2,048 |
| MaxCut | 32 | 32,768 | 4 | 8 | 1,048,576 |
| MaxCut | 64 | 65,536 | 4 | 16 | 4,194,304 |
| MaxCut | 154 | 65,536 | 8 | 16 | 8,388,608 |
| MIS | 16 | 16 | 4 | 8 | 512 |
| MIS | 32 | 4,096 | 4 | 8 | 131,072 |
| MIS | 64 | 32,768 | 4 | 16 | 2,097,152 |
| MIS | 154 | 65,536 | 8 | 16 | 8,388,608 |
| Max2SAT | 118 | 65,536 | 8 | 16 | 8,388,608 |

Random, final QAOA sampling and direct IQP sampling use the total shown above. QAOA training uses 1,024 shots per expectation estimate separately. QAOA hardware runs above 16 qubits are additional experiments.

## Experiments

- The 16–64 qubit graphs are 3-regular. The 154-qubit instances use the Kingston topology with qubits 16 and 146 removed. MaxCut uses uniform edge weights and MIS uses uniform vertex weights in [0, 1].
- Max2SAT uses 213 weighted clauses on 118 Yonsei qubits. Two implication paths force at least one unsatisfied clause.
- Scores are divided by the exact optimum at 16 qubits. Larger instances use total edge weight for MaxCut, the LP upper bound for MIS, and total clause weight minus the lightest forced-clause weight for Max2SAT.
- IKQS retains the best candidate for the next iteration. Set `INITIAL_REFERENCE` to `"Uniform"` or `"IQP"` and use `POSTPROCESS` for greedy local search on MaxCut and Max2SAT.

### Simulated annealing

SA proposes exactly `NUM_QUBITS` moves at each temperature. Temperature counts follow [Supplementary Tables S1-S3](https://arxiv.org/html/2612.28270v1).

| Problem | 16 | 32 | 64 | 118 | 154 |
| --- | ---: | ---: | ---: | ---: | ---: |
| MaxCut | 128 | 1,024 | 1,024 | - | 2,048 |
| MIS | 64 | 1,024 | 1,024 | - | 4,096 |
| Max2SAT | - | - | - | 16 | - |

### MIS feasibility recovery

Without recovery, discard conflicting samples and include the empty set as a fallback. With recovery, remove a randomly chosen endpoint of each conflict until feasible, then rank by weight. No greedy additions are made.

- Random and QAOA report both scores from the same samples.
- IKQS uses `RECOVER = False` by default. Run again with `True` for the recovery condition. Each run uses the full budget because recovery can change the next reference state.
- SA stays feasible throughout and reports a single score.

Core routines live in [functions](functions). Shared experiment code lives in [experiments/common](experiments/common), including the bundled [IQPopt source and license](experiments/common/vendor/iqpopt).
