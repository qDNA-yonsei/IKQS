# IKQS

Iterative Krylov-based Quantum Sampling (IKQS) searches for high-quality solutions to combinatorial optimization problems without tuning circuit parameters on quantum hardware. It combines the cost Hamiltonian with a transverse field to generate Krylov states, samples candidate solutions, and uses the best solution found so far as the next reference state.

On IBM quantum processors with up to 154 qubits, initializing IKQS with a classically trained IQP circuit improved solution quality under a fixed sampling budget.

[**Krylov-based Quantum Sampling for Combinatorial Optimization**](https://arxiv.org/abs/2612.28270) by Changjae Im and Daniel K. Park

## Experiments

Each notebook runs one weighted instance with `SEED = 0`. The paper reports averages across multiple instances.

| Problem | Qubits | Methods |
| --- | --- | --- |
| [MaxCut](experiments/maxcut) | 16, 32, 64, 154 | Random, GW, SA, QAOA, IKQS |
| [Maximum independent set](experiments/mis) | 16, 32, 64, 154 | Random, SA, QAOA, IKQS |
| [Max-2-SAT](experiments/max2sat) | 118 | Random, SA, IQP, IKQS |

QAOA hardware notebooks above 16 qubits are additional experiments.

## Quick start

From the repository root, use a Python 3.11 environment and run

```bash
python -m pip install -r requirements.txt
python -m jupyter lab
```

Try [16-qubit MaxCut with simulated annealing](experiments/maxcut/16qubits/sa.ipynb) locally.

For IKQS, IQP and QAOA, set `API_KEY` locally and specify `INSTANCE` if needed. Check the backend and shot budget before submitting IBM Quantum jobs. Clear credentials and outputs before committing.
