"""Weighted Max2SAT on the 118-qubit Yonsei subgraph."""

import math
import random
from heapq import nsmallest
import numpy as np
import rustworkx as rx
from qiskit.quantum_info import SparsePauliOp
from tqdm import tqdm
from functions import utils

EXCLUDED_QUBITS = {9, 19}
EXCLUDED_COUPLER = (11, 21)

# A path encodes successive implications, including the literal of the
# repeated endpoint. True denotes a positive literal.
IMPLICATION_PATHS = (
    ((33, True), (32, True), (22, True), (23, True), (33, False)),
    ((33, False), (34, True), (44, True), (43, True), (33, True)),
)


def forced_clause_signs():
    signs = {}
    for path in IMPLICATION_PATHS:
        for (u, positive_u), (v, positive_v) in zip(path, path[1:]):
            if u < v:
                signs[u, v] = (not positive_u, positive_v)
            else:
                signs[v, u] = (positive_v, not positive_u)
    return signs


FORCED_SIGNS = forced_clause_signs()


def generate_yonsei_graph(seed=0):
    rows, cols = 12, 10
    physical_edges = {(q, q + 1) for q in range(rows * cols) if q % cols < cols - 1} | {
        (q, q + cols) for q in range((rows - 1) * cols)
    }
    physical_edges = sorted(
        (u, v)
        for u, v in physical_edges
        if u not in EXCLUDED_QUBITS
        and v not in EXCLUDED_QUBITS
        and (u, v) != EXCLUDED_COUPLER
    )
    initial_layout = [q for q in range(rows * cols) if q not in EXCLUDED_QUBITS]
    logical = {physical: i for i, physical in enumerate(initial_layout)}
    problem_graph = rx.PyGraph(multigraph=False)
    selected_subgraph = rx.PyGraph(multigraph=False)
    problem_graph.add_nodes_from(initial_layout)
    selected_subgraph.add_nodes_from(initial_layout)

    rng = random.Random(seed)
    for u, v in physical_edges:
        signs = (bool(rng.getrandbits(1)), bool(rng.getrandbits(1)))
        positive_u, positive_v = FORCED_SIGNS.get((u, v), signs)
        weight = rng.randint(1, 10)
        problem_graph.add_edge(logical[u], logical[v], (weight, positive_u, positive_v))
        selected_subgraph.add_edge(logical[u], logical[v], None)

    assert problem_graph.num_nodes() == 118
    assert problem_graph.num_edges() == 213
    assert rx.is_connected(problem_graph)
    assert set(FORCED_SIGNS).issubset(physical_edges)
    return problem_graph, initial_layout, selected_subgraph


def clause_weight(graph):
    return sum(data[0] for _, _, data in graph.weighted_edge_list())


def score_upper_bound(graph):
    forced_weights = [
        weight
        for u, v, (weight, _, _) in graph.weighted_edge_list()
        if (graph[u], graph[v]) in FORCED_SIGNS
    ]
    return clause_weight(graph) - min(forced_weights)


def max2sat_score(graph, assignment):
    bits = [int(bit) for bit in assignment]
    return sum(
        weight
        for u, v, (weight, positive_u, positive_v) in graph.weighted_edge_list()
        if bits[u] == positive_u or bits[v] == positive_v
    )


def ising_coefficients(graph):
    z = np.zeros(graph.num_nodes())
    zz = []
    for u, v, (weight, positive_u, positive_v) in graph.weighted_edge_list():
        a, b = 2 * int(positive_u) - 1, 2 * int(positive_v) - 1
        z[u] += weight * a / 4
        z[v] += weight * b / 4
        zz.append(weight * a * b / 4)
    return z, np.asarray(zz)


def build_max2sat_target_hamiltonian(graph, gamma=0.5, normalize=True):
    n = graph.num_nodes()
    z, zz = ising_coefficients(graph)
    scale = np.abs(z).sum() + np.abs(zz).sum() if normalize else 1.0
    terms = [("Z", [u], c / scale) for u, c in enumerate(z) if c]
    terms.extend(("ZZ", [u, v], c / scale) for (u, v), c in zip(graph.edge_list(), zz))
    if gamma:
        terms.extend(("X", [u], -gamma / n) for u in range(n))
    return SparsePauliOp.from_sparse_list(terms, num_qubits=n)


def incident_clauses(graph):
    incident = [[] for _ in range(graph.num_nodes())]
    for u, v, (weight, positive_u, positive_v) in graph.weighted_edge_list():
        incident[u].append((v, weight, positive_u, positive_v))
        incident[v].append((u, weight, positive_v, positive_u))
    return incident


def flip_delta(bits, i, incident):
    return sum(
        -weight if bits[i] == positive_i else weight
        for j, weight, positive_i, positive_j in incident[i]
        if bits[j] != positive_j
    )


def local_search(assignment, incident):
    bits = [int(bit) for bit in assignment]
    while True:
        delta, i = max((flip_delta(bits, i, incident), i) for i in range(len(bits)))
        if delta <= 0:
            return "".join(map(str, bits))
        bits[i] ^= 1


def rank_assignments(
    graph,
    assignments,
    k=1,
    improve=False,
    *,
    progress=True,
):
    assignments = set(assignments)

    ranked = nsmallest(
        k,
        (
            (assignment, max2sat_score(graph, assignment))
            for assignment in tqdm(
                assignments,
                desc="Ranking assignments",
                unit="sample",
                disable=not progress,
            )
        ),
        key=lambda item: (-item[1], item[0]),
    )

    if improve:
        incident = incident_clauses(graph)

        improved = {local_search(assignment, incident) for assignment, _ in ranked}

        return rank_assignments(
            graph,
            improved | {assignment for assignment, _ in ranked},
            k=k,
            improve=False,
            progress=False,
        )

    return ranked


def random_sampling(graph, num_samples, seed, batch_size=4096):
    if num_samples < 1 or batch_size < 1:
        raise ValueError("num_samples and batch_size must be positive.")
    samples = utils.generate_random_bitstrings(
        num_nodes=graph.num_nodes(),
        num_samples=num_samples,
        replace=False,
        folded=False,
        random_seed=seed,
    )
    edges = graph.weighted_edge_list()
    u, v = np.asarray([(u, v) for u, v, _ in edges]).T
    weight, a, b = np.asarray([data for _, _, data in edges]).T
    best_score = -1
    for start in range(0, num_samples, batch_size):
        batch = samples[start : start + batch_size]
        bits = np.frombuffer("".join(batch).encode("ascii"), dtype=np.uint8)
        bits = bits.reshape(len(batch), graph.num_nodes()) - ord("0")
        scores = ((bits[:, u] == a) | (bits[:, v] == b)) @ weight
        index = int(np.argmax(scores))
        if scores[index] > best_score:
            best_score = int(scores[index])
            best_assignment = batch[index]
    return best_assignment, best_score


def simulated_annealing_max2sat(
    graph,
    num_updates=8,
    proposals_per_update=256,
    seed=None,
    initial_accept_prob=0.9,
    final_accept_prob=0.01,
):
    rng = random.Random(seed)
    n = graph.num_nodes()
    incident = incident_clauses(graph)
    bits = [rng.randrange(2) for _ in range(n)]
    score = max2sat_score(graph, bits)
    best_bits, best_score = bits.copy(), score
    scale = clause_weight(graph) / graph.num_edges()
    temperatures = np.geomspace(
        -scale / math.log(initial_accept_prob),
        -scale / math.log(final_accept_prob),
        num_updates,
    )
    history = []
    for update, temperature in enumerate(temperatures):
        accepted = 0
        for _ in range(proposals_per_update):
            i = rng.randrange(n)
            delta = flip_delta(bits, i, incident)
            if delta >= 0 or rng.random() < math.exp(delta / temperature):
                bits[i] ^= 1
                score += delta
                accepted += 1
                if score > best_score:
                    best_bits, best_score = bits.copy(), score
        history.append(
            {
                "update": update,
                "temperature": float(temperature),
                "current_score": score,
                "best_score": best_score,
                "acceptance_rate": accepted / proposals_per_update,
                "total_proposals": (update + 1) * proposals_per_update,
            }
        )
    return "".join(map(str, best_bits)), best_score, history
