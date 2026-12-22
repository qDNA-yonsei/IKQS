"""Problem instances, scoring and postprocessing."""

import random
import rustworkx as rx
from functions import Graph, utils
from . import max2sat


def generate_kingston_graph(
    seed: int = 0,
) -> tuple[rx.PyGraph, list[int], rx.PyGraph]:

    hardware_edges = []

    for row in range(8):
        base = 20 * row

        for col in range(15):
            hardware_edges.append((base + col, base + col + 1))

    for row in range(7):

        cols = [3, 7, 11, 15] if row % 2 == 0 else [1, 5, 9, 13]

        for j, col in enumerate(cols):
            upper = 20 * row + col
            middle = 20 * row + 16 + j
            lower = 20 * (row + 1) + col

            hardware_edges.extend(
                [
                    (upper, middle),
                    (middle, lower),
                ]
            )

    hardware_edges = sorted({tuple(sorted((u, v))) for u, v in hardware_edges})

    assert len(hardware_edges) == 176

    excluded_qubits = {16, 146}

    selected = [q for q in range(156) if q not in excluded_qubits]

    initial_layout = selected.copy()

    physical_to_logical = {physical: logical for logical, physical in enumerate(selected)}

    selected_set = set(selected)

    selected_physical_edges = sorted(
        {(u, v) for u, v in hardware_edges if u in selected_set and v in selected_set}
    )

    selected_subgraph = rx.PyGraph(multigraph=False)
    selected_subgraph.add_nodes_from(selected)

    selected_subgraph.add_edges_from_no_data(
        [
            (
                physical_to_logical[u],
                physical_to_logical[v],
            )
            for u, v in selected_physical_edges
        ]
    )

    rng = random.Random(seed)

    problem_graph = rx.PyGraph(multigraph=False)
    problem_graph.add_nodes_from(selected)

    weighted_edges = [
        (
            physical_to_logical[u],
            physical_to_logical[v],
            rng.uniform(0.0, 1.0),
        )
        for u, v in selected_physical_edges
    ]

    problem_graph.add_edges_from(weighted_edges)

    assert problem_graph.num_nodes() == 154
    assert problem_graph.num_edges() == 172
    assert rx.is_connected(problem_graph)

    return problem_graph, initial_layout, selected_subgraph


def instance(problem, n, seed):
    if problem == "max2sat":
        graph, layout, _ = max2sat.generate_yonsei_graph(seed)
        return graph, layout
    if n == 154:
        graph, layout, topology = generate_kingston_graph(seed)
        if problem == "mis":
            # Keep physical indices in the layout, not in the vertex weights.
            rng = random.Random(seed)
            graph = topology
            for i in graph.node_indices():
                graph[i] = rng.uniform(0, 1)
            for u, v in graph.edge_list():
                graph.update_edge(u, v, 1.0)
        return graph, layout
    weights = {"distribution": "uniform", "low": 0.0, "high": 1.0}
    graph = Graph.generate_graph(
        n,
        {"graph_type": "regular", "degree": 3},
        node_weight_config=weights if problem == "mis" else None,
        edge_weight_config=weights if problem == "maxcut" else None,
        seed=seed,
    )
    return graph, None


def bound(problem, graph):
    if problem == "max2sat":
        return max2sat.score_upper_bound(graph)
    if graph.num_nodes() == 16:
        exact = (
            Graph.maxcut_brute_force(graph, folded=True)
            if problem == "maxcut"
            else Graph.mis_brute_force(graph)
        )
        return exact["optimal_value"]
    if problem == "mis":
        return utils.mis_lp_upper_bound(graph)
    return sum(w for _, _, w in graph.weighted_edge_list())


def best_sample(problem, graph, samples, seed, recover=False):
    """Rank logical bitstrings in batches to limit temporary storage."""
    # The empty independent set remains feasible even if every sample conflicts.
    best = ("0" * graph.num_nodes(), 0.0)
    for start in range(0, len(samples), 4096):
        batch = samples[start : start + 4096]
        if problem == "maxcut":
            ranked = Graph.get_best_cuts(graph, batch, k=1)
        elif problem == "mis":
            ranked = Graph.get_best_mis_bitstrings(
                batch, graph, recover=recover, k=1, seed=seed
            )
        else:
            ranked = dict(max2sat.rank_assignments(graph, batch, progress=False))
        if ranked:
            bits, value = next(iter(ranked.items()))
            if value > best[1]:
                best = bits, value
    return best


def improve(problem, graph, bits):
    if problem == "maxcut":
        cut, value, _ = utils.best_local_search([bits], graph, strategy="best")
        return cut, value
    if problem == "mis":
        raise ValueError("Use best_sample with recover=True for MIS.")
    bits = max2sat.local_search(bits, max2sat.incident_clauses(graph))
    return bits, max2sat.max2sat_score(graph, bits)
