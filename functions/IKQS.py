"""Prepare Krylov circuits and analyze sampled subspaces."""

from collections import Counter
from typing import Any

import numpy as np
import rustworkx as rx
from qiskit.circuit import QuantumCircuit, QuantumRegister
from qiskit.circuit.library import PauliEvolutionGate
from qiskit.primitives import BaseSamplerV2
from qiskit.providers import BackendV2
from qiskit.quantum_info import SparsePauliOp
from qiskit.synthesis import LieTrotter
from qiskit.transpiler import Layout
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
from qiskit_addon_sqd.counts import counts_to_arrays
from qiskit_addon_sqd.qubit import (
    project_operator_to_subspace,
    solve_qubit,
    sort_and_remove_duplicates,
)
from scipy.linalg import eigh
from scipy.sparse import issparse

from functions import Graph, utils


def generate_uniform_superposition(num_qubits: int) -> QuantumCircuit:
    """Prepare a uniform superposition over all computational basis states."""
    qc = QuantumCircuit(num_qubits)
    for q in range(num_qubits):
        qc.h(q)

    return qc


def reference_bitstrings(
    graph: rx.PyGraph,
    num_refs: int = 1,
    local_search_steps: int | None = None,
    seed: int | None = None,
) -> list[str]:
    """Generate distinct MaxCut references with optional local search."""
    num_nodes = graph.num_nodes()
    rng = np.random.default_rng(seed)

    refs = set()
    while len(refs) < num_refs:
        bitstring = "0" + "".join(rng.integers(0, 2, size=num_nodes - 1).astype(str))
        if local_search_steps is not None and local_search_steps != 0:
            bitstring, _, _ = utils.best_local_search(
                [bitstring], graph, local_search_steps
            )
        refs.add(bitstring)

    return list(refs)


def generate_bitstring_state(
    bitstring: str, use_complement_superposition: bool = False
) -> QuantumCircuit:
    """Prepare a basis state or an equal superposition with its complement."""
    num_qubits = len(bitstring)
    qc = QuantumCircuit(num_qubits)

    if use_complement_superposition:
        qc.h(num_qubits - 1)
        for i in range(num_qubits - 1):
            qc.cx(num_qubits - 1, i)

    for i, b in enumerate(bitstring):
        if b == "1":
            qc.x(i)

    return qc


def generate_krylov_circuits(
    Hamiltonian: SparsePauliOp,
    initial_state: QuantumCircuit,
    krylov_dim: int = 1,
    num_trotter_steps: int = 1,
    measure_all: bool = True,
    add_barrier: bool = False,
) -> list[QuantumCircuit]:
    """Build Krylov circuits for evolution powers from zero to krylov_dim minus one."""
    num_qubits = Hamiltonian.num_qubits
    if initial_state.num_qubits != num_qubits:
        raise ValueError(
            f"Qubit count mismatch: initial state={initial_state.num_qubits}, Hamiltonian={num_qubits}"
        )

    norm_H_bound = np.sum(np.abs(Hamiltonian.coeffs))
    dt = np.pi / norm_H_bound

    evol_gate = PauliEvolutionGate(
        Hamiltonian,
        time=(dt / num_trotter_steps),
        synthesis=LieTrotter(reps=num_trotter_steps),
    )
    qr = QuantumRegister(num_qubits)
    qc_evol = QuantumCircuit(qr)
    qc_evol.append(evol_gate, qargs=qr)

    krylov_circuits = []
    for rep in range(krylov_dim):
        krylov_circ = initial_state.copy()
        if add_barrier:
            krylov_circ.barrier()
        for _ in range(rep):
            krylov_circ.compose(other=qc_evol, inplace=True)
            if add_barrier:
                krylov_circ.barrier()
        if measure_all:
            krylov_circ.measure_all()
        krylov_circuits.append(krylov_circ)

    return krylov_circuits


def sample_cumulative_counts(
    circuits: list[QuantumCircuit],
    shots_per_circuit: int,
    sampler: BaseSamplerV2 | None = None,
    backend: BackendV2 | None = None,
    initial_layout: Layout | list[int] | dict[int, int] | None = None,
    folded: bool = False,
) -> list[dict[str, int]]:
    """Accumulate shot counts in circuit order, optionally merging complements."""

    def fold_counts(counts: dict[str, int]) -> dict[str, int]:
        folded_counts = {}
        for bitstring, count in counts.items():
            if bitstring[0] == "1":
                bitstring = "".join("1" if bit == "0" else "0" for bit in bitstring)
            folded_counts[bitstring] = folded_counts.get(bitstring, 0) + count
        return folded_counts

    num_circuits = len(circuits)

    pm = generate_preset_pass_manager(
        backend=backend, optimization_level=1, initial_layout=initial_layout
    )
    isa_circuits = pm.run(circuits=circuits)
    job = sampler.run(isa_circuits, shots=shots_per_circuit)

    result = job.result()
    counts_all = [result[k].data.meas.get_counts() for k in range(num_circuits)]
    counts_cumulative = []
    for i in range(num_circuits):
        counter = Counter()
        for d in counts_all[: i + 1]:
            counter.update(d)
        counts = dict(counter)
        if folded:
            counts = fold_counts(counts)
        counts_cumulative.append(counts)

    return counts_cumulative


def eigen_solve(
    counts: dict[str, int], H_target: SparsePauliOp, scipy_kwargs: dict[str, Any]
) -> tuple[float, np.ndarray, np.ndarray]:
    """Return the lowest sampled eigenvalue, its eigenvector and the basis matrix."""
    bs_mat, probs = counts_to_arrays(counts=counts)
    bs_mat = sort_and_remove_duplicates(bs_mat)
    k = scipy_kwargs.get("k", 1)
    N = len(bs_mat)

    if len(bs_mat) == 1:  # Trivial case
        H_proj = project_operator_to_subspace(bs_mat, H_target)
        eigenval = float(np.real(H_proj[0, 0]))
        eigenstate = np.array([1.0], dtype=complex)
    elif k >= N - 1:
        H_proj = project_operator_to_subspace(bs_mat, H_target)
        H_dense = H_proj.toarray() if issparse(H_proj) else H_proj
        vals, vecs = eigh(H_dense)
        eigenval = float(np.real(vals[0]))
        eigenstate = vecs[:, 0]
    else:
        eigenval, eigenstate = solve_qubit(bs_mat, H_target, **scipy_kwargs)
        eigenval = eigenval[0]
        eigenstate = eigenstate[:, 0]

    return eigenval, eigenstate, bs_mat


def get_topk_bitstrings(
    bitstring_matrix: np.ndarray,
    eigenstate: np.ndarray,
    graph: rx.PyGraph,
    gamma: float = 0.5,
    k: int | None = 1,
    eta: float | None = 0.95,
) -> list[str]:
    """Rank bitstrings by a weighted combination of probability and cut value."""
    if not (0.0 <= gamma <= 1.0):
        raise ValueError(f"gamma must be in [0, 1], but got {gamma}")
    if not (eta is None or 0.0 < eta <= 1.0):
        raise ValueError(f"eta must be in (0, 1] or None, but got {eta}")
    if eta is None and k is None:
        raise ValueError(
            f"At least one of eta and k should have a value, but both are None"
        )

    probs = (np.abs(eigenstate) ** 2).reshape(-1)
    norm_probs = probs / probs.max() if probs.max() > 0 else np.zeros_like(probs)

    cutvals = np.array(
        [Graph.maxcut_value(graph, bitstring) for bitstring in bitstring_matrix],
        dtype=float,
    )

    cut_min = cutvals.min()
    cut_max = cutvals.max()
    if cut_max > cut_min:
        norm_cutvals = (cutvals - cut_min) / (cut_max - cut_min)
    else:
        norm_cutvals = np.zeros_like(cutvals)

    scores = gamma * norm_probs + (1.0 - gamma) * norm_cutvals
    sorted_idx = np.argsort(scores)[::-1]

    if eta is not None:
        sorted_probs = probs[sorted_idx]
        cum_probs = np.cumsum(sorted_probs)
        eta_k = int(np.argmax(cum_probs >= eta)) + 1
        if k is not None:
            k = min(eta_k, k)
        else:
            k = eta_k
    elif eta is None or eta == 1.0:
        eta_k = len(sorted_idx)
        if k is not None:
            k = min(eta_k, k)
        else:
            k = eta_k

    topk_idx = sorted_idx[:k]
    topk_bitstrings = [
        "".join(map(str, bs.astype(int))) for bs in bitstring_matrix[topk_idx]
    ]

    return topk_bitstrings
