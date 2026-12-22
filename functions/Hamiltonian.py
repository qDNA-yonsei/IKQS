"""Construct cost, mixer and target Hamiltonians for MaxCut and MIS."""

from collections.abc import Sequence

import numpy as np
import rustworkx as rx
import scipy as sp
from qiskit.quantum_info import SparsePauliOp
from scipy.sparse.linalg import eigsh


def nodes_degree(graph: rx.PyGraph) -> np.ndarray:
    """Sum absolute incident edge weights for each vertex."""
    num_nodes = graph.num_nodes()
    degree = np.zeros(num_nodes, dtype=float)
    for u, v, w in graph.weighted_edge_list():
        degree[u] += abs(w)
        degree[v] += abs(w)

    return degree


def true_energy(H: SparsePauliOp, k: int = 1) -> np.ndarray:
    """Compute the k smallest algebraic eigenvalues."""
    H_mat = H.to_matrix(sparse=True)
    eigvals, eigvecs = sp.sparse.linalg.eigsh(H_mat, which="SA", k=k)
    eigvals = eigvals.real

    return eigvals


# MaxCut
def build_maxcut_cost_Hamiltonian(
    graph: rx.PyGraph, normalize: bool = False
) -> SparsePauliOp:
    """Build the weighted ZZ cost operator for MaxCut."""
    num_nodes = graph.num_nodes()
    pauli_list = []
    scale = 0.0

    for u, v, w in graph.weighted_edge_list():
        pauli_list.append(("ZZ", [u, v], float(w)))
        scale += abs(float(w))

    H_cost = SparsePauliOp.from_sparse_list(pauli_list, num_qubits=num_nodes)
    H_cost = H_cost.simplify()

    if normalize:
        H_cost = H_cost / scale

    return H_cost


def build_maxcut_mixer_Hamiltonian(
    num_qubits: int,
    lambdas: Sequence[float] | np.ndarray,
    normalize: bool = False,
    gamma: float = 0.5,
) -> SparsePauliOp:
    """Build the MaxCut X mixer with a field strength for each vertex."""
    if len(lambdas) != num_qubits:
        raise ValueError(f"len(lambdas)={len(lambdas)} must match num_qubits={num_qubits}")

    pauli_list = []

    # X mixer
    x_scale = sum(abs(float(lamb)) for lamb in lambdas)

    for i, lamb in enumerate(lambdas):
        coeff = float(lamb)
        if normalize:
            coeff /= x_scale
        coeff *= gamma

        if abs(coeff) > 1e-12:
            pauli_list.append(("X", [i], coeff))

    H_mixer = SparsePauliOp.from_sparse_list(pauli_list, num_qubits=num_qubits)
    H_mixer = H_mixer.simplify()

    return H_mixer


def build_maxcut_target_Hamiltonian(
    graph: rx.PyGraph, normalize: bool = False, gamma: float = 0.5
) -> SparsePauliOp:
    """Subtract the weighted-degree mixer from the MaxCut cost operator."""
    num_nodes = graph.num_nodes()
    lambdas = nodes_degree(graph=graph)
    H_cost = build_maxcut_cost_Hamiltonian(graph=graph, normalize=normalize)
    H_mixer = build_maxcut_mixer_Hamiltonian(
        num_qubits=num_nodes,
        lambdas=lambdas,
        normalize=normalize,
        gamma=gamma,
    )
    H_target = H_cost - H_mixer

    return H_target


# Maximum Independent Set
def _get_node_weights(graph: rx.PyGraph) -> list[float]:
    """Read vertex weights in graph index order."""
    return [float(graph[i]) for i in range(graph.num_nodes())]


def _resolve_mis_penalty(graph: rx.PyGraph, penalty: float | None) -> float:
    """Validate the penalty or default to 1.1 times the largest positive weight."""
    weights = _get_node_weights(graph)

    if penalty is not None:
        if penalty <= 0:
            raise ValueError("penalty must be positive.")
        return float(penalty)

    max_weight = max(weights, default=0.0)

    if max_weight > 0:
        return 1.1 * max_weight

    return 1.0


def build_mis_cost_Hamiltonian(
    graph: rx.PyGraph, penalty: float | None = None, normalize: bool = False
) -> SparsePauliOp:
    """Build the weighted MIS cost operator with a penalty for adjacent selections."""
    num_nodes = graph.num_nodes()

    weights = _get_node_weights(graph)
    penalty = _resolve_mis_penalty(graph, penalty)

    pauli_list = []
    scale = 0.0

    degrees = [0] * num_nodes

    # Expand x_i = (1 - Z_i) / 2 and omit the constant energy shift.
    # ZZ penalty terms
    for u, v, _ in graph.weighted_edge_list():
        coeff = penalty / 4.0
        pauli_list.append(("ZZ", [u, v], coeff))
        scale += abs(coeff)

        degrees[u] += 1
        degrees[v] += 1

    # Local Z terms
    for i in range(num_nodes):
        coeff = weights[i] / 2.0 - penalty * degrees[i] / 4.0

        if abs(coeff) > 1e-12:
            pauli_list.append(("Z", [i], coeff))
            scale += abs(coeff)

    H_cost = SparsePauliOp.from_sparse_list(pauli_list, num_qubits=num_nodes).simplify()

    if normalize:
        if scale <= 1e-12:
            raise ValueError("Cannot normalize a zero Hamiltonian.")

        H_cost = H_cost / scale

    return H_cost


def build_mis_mixer_Hamiltonian(
    num_qubits: int,
    lambdas: Sequence[float] | np.ndarray,
    normalize: bool = False,
    gamma: float = 0.5,
) -> SparsePauliOp:
    """Build the MIS X mixer with a field strength for each vertex."""
    if len(lambdas) != num_qubits:
        raise ValueError(f"len(lambdas)={len(lambdas)} must match num_qubits={num_qubits}")

    pauli_list = []

    # X mixer
    x_scale = sum(abs(float(lamb)) for lamb in lambdas)

    for i, lamb in enumerate(lambdas):
        coeff = float(lamb)
        if normalize:
            coeff /= x_scale
        coeff *= gamma

        if abs(coeff) > 1e-12:
            pauli_list.append(("X", [i], coeff))

    H_mixer = SparsePauliOp.from_sparse_list(pauli_list, num_qubits=num_qubits)
    H_mixer = H_mixer.simplify()

    return H_mixer


def build_mis_target_Hamiltonian(
    graph: rx.PyGraph, normalize: bool = False, gamma: float = 0.5
) -> SparsePauliOp:
    """Subtract the vertex-weighted mixer from the MIS cost operator."""
    num_nodes = graph.num_nodes()
    lambdas = _get_node_weights(graph)
    H_cost = build_mis_cost_Hamiltonian(graph=graph, normalize=normalize)
    H_mixer = build_mis_mixer_Hamiltonian(
        num_qubits=num_nodes,
        lambdas=lambdas,
        normalize=normalize,
        gamma=gamma,
    )
    H_target = H_cost - H_mixer

    return H_target


def ground_state_overlap(H: SparsePauliOp, bitstring: str) -> float:
    """Return the squared overlap of a bitstring with a ground state."""
    H_matrix = H.to_matrix(sparse=True)

    eigenvalues, eigenvectors = eigsh(H_matrix, k=1, which="SA")

    ground_state = eigenvectors[:, 0]

    bitstring = bitstring[::-1]
    idx = int(bitstring, 2)
    overlap = np.abs(ground_state[idx]) ** 2

    return overlap
