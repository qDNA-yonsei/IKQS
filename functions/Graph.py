"""Generate weighted graphs and evaluate MaxCut and MIS solutions."""

import random
from collections.abc import Iterable, Mapping
from typing import Any

import networkx as nx
import numpy as np
import rustworkx as rx

from functions import utils


def generate_graph(
    num_nodes: int,
    graph_config: Mapping[str, Any],
    node_weight_config: Mapping[str, Any] | None = None,
    edge_weight_config: Mapping[str, Any] | None = None,
    seed: int | None = None,
) -> rx.PyGraph:
    """Generate a complete or regular graph with optional vertex and edge weights."""
    rng = random.Random(seed)

    def sample_weight(weight_config: Mapping[str, Any] | None) -> float:
        if weight_config is None:
            return 1.0

        dist = weight_config.get("distribution")

        if dist == "uniform":
            low = weight_config.get("low", 0.0)
            high = weight_config.get("high", 1.0)

            if low > high:
                raise ValueError("For uniform distribution, low <= high.")

            w = rng.uniform(low, high)

        elif dist == "normal":
            mean = weight_config.get("mean", 0.0)
            std = weight_config.get("std", 1.0)
            positive_only = weight_config.get("positive_only", False)

            if std < 0:
                raise ValueError("For normal distribution, std must be non-negative.")

            w = rng.gauss(mean, std)

            if positive_only:
                w = abs(w)

        else:
            raise ValueError(f"Unsupported weight distribution: {dist}")

        return float(w)

    # Graph
    G = rx.PyGraph()

    # Node weights
    node_weights = [sample_weight(node_weight_config) for _ in range(num_nodes)]

    G.add_nodes_from(node_weights)

    # Generate topology
    edge_list = []

    graph_type = graph_config.get(
        "graph_type",
        "complete",
    )

    degree = graph_config.get(
        "degree",
        None,
    )

    if graph_type == "complete":
        for u in range(num_nodes):
            for v in range(u + 1, num_nodes):
                edge_weight = sample_weight(edge_weight_config)

                edge_list.append((u, v, edge_weight))

    elif graph_type == "regular":
        if degree is None:
            raise ValueError("Degree must be provided " "when graph_type='regular'.")

        if degree < 0 or degree >= num_nodes:
            raise ValueError("Degree must satisfy " "0 <= degree < num_nodes.")

        if (num_nodes * degree) % 2 != 0:
            raise ValueError(
                "A k-regular graph exists only if " "num_nodes * degree is even."
            )

        nx_graph = nx.random_regular_graph(
            d=degree,
            n=num_nodes,
            seed=seed,
        )

        for u, v in nx_graph.edges():
            edge_weight = sample_weight(edge_weight_config)

            edge_list.append((u, v, edge_weight))

    else:
        raise ValueError(f"Unsupported graph_type: {graph_type}")

    G.add_edges_from(edge_list)

    return G


# MaxCut
def maxcut_value(graph: rx.PyGraph, cut: Iterable[str | int] | np.ndarray) -> float:
    """Sum the weights of edges crossing the cut."""
    cut = list(cut)
    cut = "".join(str(b) for b in cut)
    cut_value = 0.0
    for u, v, w in graph.weighted_edge_list():
        if cut[u] != cut[v]:
            cut_value += w
    return cut_value


def get_best_cuts(
    graph: rx.PyGraph, cuts: list[str], k: int | None = None
) -> dict[str, float]:
    """Return the top k cuts or all tied maxima when k is omitted."""
    if len(cuts) == 0 or k == 0:
        return {}

    cut_dict = {cut: maxcut_value(graph, cut) for cut in cuts}

    if k is None:
        best_cut_val = max(cut_dict.values())
        return {cut: value for cut, value in cut_dict.items() if value == best_cut_val}
    k = min(k, len(cut_dict))

    return dict(
        sorted(
            cut_dict.items(),
            key=lambda item: item[1],
            reverse=True,
        )[:k]
    )


def evaluate_obj(graph: rx.PyGraph) -> np.ndarray:
    """Evaluate every binary assignment using MaxCut complement symmetry."""
    num_nodes = graph.num_nodes()
    obj = np.zeros((2**num_nodes))
    for z_int in range(2 ** (num_nodes - 1)):
        z_bitstr = utils.integer_to_binary(z_int, num_nodes)
        z_bitstr = ["0" if b == 0 else "1" for b in z_bitstr]
        z_complement_bitstr = utils.complement_bitstring(z_bitstr)
        z_complement_int = utils.binary_to_integer(z_complement_bitstr)
        obj[z_int] = maxcut_value(graph, z_bitstr)
        obj[z_complement_int] = obj[z_int]

    return obj


def maxcut_brute_force(
    graph: rx.PyGraph, obj: np.ndarray | None = None, folded: bool = False
) -> dict[str, float | list[str]]:
    """Return exact MaxCut bounds and the optimal cuts."""
    num_nodes = graph.num_nodes()
    if obj is None:
        obj = evaluate_obj(graph)

    exact_optimal_val = float(np.max(obj))
    exact_worst_val = float(np.min(obj))
    exact_optimal_cuts_int = np.where(obj == exact_optimal_val)[0]

    exact_optimal_cuts = []
    for z_int in exact_optimal_cuts_int:
        exact_optimal_cut = utils.integer_to_binary(z_int, num_nodes)
        exact_optimal_cut = "".join(str(b) for b in exact_optimal_cut)
        if not folded:
            exact_optimal_cuts.append(exact_optimal_cut)
        else:
            if exact_optimal_cut[0] == "0":
                exact_optimal_cuts.append(exact_optimal_cut)

    brute_force_result = {
        "optimal_cuts": exact_optimal_cuts,
        "optimal_value": exact_optimal_val,
        "worst_value": exact_worst_val,
    }

    return brute_force_result


# Maximum Independent Set
def mis_value(bitstring: str, graph: rx.PyGraph) -> float:
    """Sum the selected vertex weights without testing independence."""
    num_nodes = graph.num_nodes()

    if len(bitstring) != num_nodes:
        raise ValueError(
            f"bitstring length ({len(bitstring)}) must equal "
            f"number of nodes ({num_nodes})."
        )

    if any(bit not in "01" for bit in bitstring):
        raise ValueError("bitstring must contain only '0' and '1'.")

    return float(sum(float(graph[i]) for i, bit in enumerate(bitstring) if bit == "1"))


def get_best_mis_bitstrings(
    bitstrings: list[str] | set[str],
    graph: rx.PyGraph,
    recover: bool = True,
    k: int = 1,
    seed: int | None = None,
) -> dict[str, float] | None:
    """Rank feasible sets after optional recovery, returning None if none remain."""
    if not bitstrings:
        raise ValueError("bitstrings must not be empty.")

    if k <= 0:
        raise ValueError("k must be positive.")

    if recover:
        candidates = {utils.recover_mis(bitstring, graph, seed) for bitstring in bitstrings}

    else:
        candidates = {
            bitstring
            for bitstring in bitstrings
            if utils.is_independent_set(bitstring, graph)
        }

    if not candidates:
        return None

    mis_dict = {bitstring: mis_value(bitstring, graph) for bitstring in candidates}

    return dict(
        sorted(
            mis_dict.items(),
            key=lambda item: item[1],
            reverse=True,
        )[:k]
    )


def mis_brute_force(
    graph: rx.PyGraph, obj: np.ndarray | None = None
) -> dict[str, float | int | list[str]]:
    """Return exact MIS bounds, optimal sets and the number of feasible sets."""
    num_nodes = graph.num_nodes()
    num_states = 2**num_nodes

    if obj is not None:
        if len(obj) != num_states:
            raise ValueError(f"len(obj)={len(obj)} must equal 2^num_nodes={num_states}")
        obj = np.asarray(obj, dtype=float)

    feasible_mask = np.zeros(num_states, dtype=bool)
    feasible_values = np.full(num_states, -np.inf, dtype=float)

    # Enumerate all bitstrings
    for z_int in range(num_states):
        bits = utils.integer_to_binary(z_int, num_nodes)
        bitstring = "".join(str(b) for b in bits)

        # Skip infeasible configurations
        if not utils.is_independent_set(bitstring, graph):
            continue

        feasible_mask[z_int] = True

        if obj is None:
            value = mis_value(bitstring, graph)
        else:
            value = float(obj[z_int])

        feasible_values[z_int] = value

    # Exact optimum
    feasible_indices = np.where(feasible_mask)[0]
    if len(feasible_indices) == 0:
        raise RuntimeError("No feasible independent set found.")

    values = feasible_values[feasible_indices]
    exact_optimal_val = float(np.max(values))
    exact_worst_val = float(np.min(values))

    # Use isclose because node weights may be floating-point
    optimal_mask = feasible_mask & np.isclose(
        feasible_values,
        exact_optimal_val,
    )

    optimal_indices = np.where(optimal_mask)[0]

    # Convert to bitstrings
    exact_optimal_sets = []

    for z_int in optimal_indices:
        bits = utils.integer_to_binary(z_int, num_nodes)
        bitstring = "".join(str(b) for b in bits)
        exact_optimal_sets.append(bitstring)

    return {
        "optimal_independent_sets": exact_optimal_sets,
        "optimal_value": exact_optimal_val,
        "worst_value": exact_worst_val,
        "num_feasible": len(feasible_indices),
    }
