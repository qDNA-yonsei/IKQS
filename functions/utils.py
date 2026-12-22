"""Convert bitstrings, search for better cuts and recover feasible independent sets."""

import random
from collections.abc import Callable, Iterable, Mapping
from functools import lru_cache
from typing import Any, Literal

import numpy as np
import rustworkx as rx
from scipy.optimize import linprog

from functions import Graph, Hamiltonian as Ham


def integer_to_binary(integer: int, num_bits: int, reversed: bool = False) -> list[int]:
    """Convert an integer to a list of bits with the requested width and order."""
    digits = np.binary_repr(integer, width=num_bits)
    if reversed:
        return [int(bit) for bit in digits[::-1]]
    return [int(bit) for bit in digits]


def binary_to_integer(
    bitstring: str | list[int] | list[str], reversed: bool = False
) -> int:
    """Decode a binary sequence, optionally reversing its bit order first."""
    if reversed:
        bitstring = "".join(str(bit) for bit in bitstring[::-1])
    else:
        bitstring = "".join(str(bit) for bit in bitstring)
    return int(bitstring, 2)


def bool_to_bitstring(bool_list: Iterable[bool | int]) -> str:
    """Join Boolean or binary values into a bitstring."""
    return "".join("1" if b else "0" for b in bool_list)


def integer_to_bitstring(integer: int, num_bits: int) -> str:
    """Encode an integer as a fixed-width bitstring."""
    return bool_to_bitstring(integer_to_binary(integer, num_bits))


def complement_bitstring(bitstring: str | list[str]) -> str:
    """Flip every bit in a binary sequence."""
    return "".join("1" if b == "0" else "0" for b in bitstring)


def approx_ratio(value: float, exact_result: Mapping[str, Any]) -> float:
    """Scale the objective relative to its exact minimum and maximum."""
    exact_worst_value = exact_result["worst_value"]
    exact_optim_value = exact_result["optimal_value"]
    return (value - exact_worst_value) / (exact_optim_value - exact_worst_value)


# MaxCut
def neighbor_expansion(
    bitstring: str, graph: rx.PyGraph, depth: int
) -> dict[str, set[str] | list[list[str]]]:
    """Collect improving one-bit paths and their endpoints up to the depth limit."""
    num_nodes = graph.num_nodes()

    def bitflip(bitstring: str, flip: int) -> str:
        return (
            bitstring[:flip] + str((int(bitstring[flip]) + 1) % 2) + bitstring[flip + 1 :]
        )

    @lru_cache(maxsize=None)
    def dfs(s: str, depth: int) -> tuple[frozenset[str], list[list[str]]]:
        current_val = Graph.maxcut_value(graph, s)

        if depth == 0:
            return frozenset([s]), [[s]]

        improving_neighbors = []
        for b in range(0, num_nodes):
            neighbor = bitflip(s, b)
            neighbor_val = Graph.maxcut_value(graph, neighbor)
            if neighbor_val > current_val:
                improving_neighbors.append(neighbor)

        if not improving_neighbors:
            return frozenset([s]), [[s]]

        all_optima = set()
        all_paths = []
        for neighbor in improving_neighbors:
            optima, paths = dfs(neighbor, depth - 1)
            all_optima.update(optima)
            for path in paths:
                all_paths.append([s] + path)
        return frozenset(all_optima), all_paths

    optima, paths = dfs(bitstring, depth)
    return {"local_optima": set(optima), "paths": paths}


def local_search(
    initial_bitstring: str,
    cut_val_func: Callable[[str], float],
    steps: int | None = None,
    strategy: Literal["best", "first", "random"] = "best",
) -> tuple[str, int]:
    """Return the cut and step count after improving single-bit flips."""
    if strategy not in {"best", "first", "random"}:
        raise ValueError("strategy must be one of: 'best', 'first', 'randomized'")

    def flip(bitstring: str, i: int) -> str:
        return bitstring[:i] + ("1" if bitstring[i] == "0" else "0") + bitstring[i + 1 :]

    current = initial_bitstring
    t = 0
    while steps is None or t < steps:
        current_val = cut_val_func(current)
        moves = []

        for i in range(len(current)):
            cand = flip(current, i)
            cand_val = cut_val_func(cand)
            improvement = cand_val - current_val

            if improvement > 0:
                moves.append((cand, improvement))

        if not moves:
            break

        if strategy == "best":
            max_improvement = max(moves, key=lambda x: x[1])[1]
            best_moves = [move for move in moves if move[1] == max_improvement]
            current, _ = random.choice(best_moves)
        elif strategy == "first":
            current, _ = moves[0]
        elif strategy == "random":
            current, _ = random.choice(moves)

        t += 1

    return current, t


def best_local_search(
    initial_bitstrings: list[str],
    graph: rx.PyGraph,
    steps: int | None = None,
    strategy: Literal["best", "first", "random"] = "best",
) -> tuple[str, float, int]:
    """Return the best cut, its value and the number of search steps."""

    @lru_cache(maxsize=None)
    def cached_cut(cut: str) -> float:
        return Graph.maxcut_value(graph, cut)

    if not initial_bitstrings:
        raise ValueError("initial_bitstrings must not be empty.")

    total_opt = {}

    for bitstring in initial_bitstrings:
        opt, n_steps = local_search(bitstring, cached_cut, steps, strategy)

        if opt not in total_opt.keys():
            total_opt[opt] = []
        total_opt[opt].append(n_steps)

    best_val = -np.inf
    best_cut = ""
    best_steps = 0

    for cand in total_opt:
        cand_val = cached_cut(cand)
        cand_steps = min(total_opt[cand])

        if cand_val > best_val:
            best_val = cand_val
            best_cut = cand
            best_steps = cand_steps

        elif cand_val == best_val and cand_steps < best_steps:
            best_cut = cand
            best_steps = cand_steps

    return best_cut, best_val, best_steps


def generate_random_bitstrings(
    num_nodes: int = 1,
    num_samples: int = 0,
    excluded: list[str] | set[str] | None = None,
    replace: bool = False,
    folded: bool = False,
    random_seed: int = 42,
) -> list[str]:
    """Sample bitstrings with optional exclusions and complement symmetry."""
    if num_nodes <= 0:
        raise ValueError("num_nodes must be positive")

    if num_samples < 0:
        raise ValueError("num_samples must be non-negative")

    free_bits = num_nodes - 1 if folded else num_nodes
    prefix = "0" if folded else ""

    excluded = set(excluded or [])

    # Convert excluded bitstrings into integers.
    excluded_ints = set()

    for bitstring in excluded:
        if len(bitstring) != num_nodes:
            continue

        if folded:
            # Only strings beginning with 0 belong to the folded space.
            if bitstring[0] != "0":
                continue
            value = int(bitstring[1:] or "0", 2)
        else:
            value = int(bitstring, 2)

        excluded_ints.add(value)

    space_size = 1 << free_bits
    available = space_size - len(excluded_ints)

    if not replace and num_samples > available:
        raise ValueError(
            f"Cannot sample {num_samples} unique bitstrings "
            f"from only {available} available bitstrings."
        )

    rng = random.Random(random_seed)

    if replace:
        samples = []

        while len(samples) < num_samples:
            value = rng.getrandbits(free_bits)

            if value in excluded_ints:
                continue

            samples.append(value)

    else:
        samples = set()

        while len(samples) < num_samples:
            value = rng.getrandbits(free_bits)

            if value in excluded_ints:
                continue

            samples.add(value)

        samples = list(samples)

    return [prefix + format(value, f"0{free_bits}b") for value in samples]


# Maximum Independent Set
def is_independent_set(bitstring: str, graph: rx.PyGraph) -> bool:
    """Return True if no edge joins two selected vertices."""
    num_nodes = graph.num_nodes()

    if len(bitstring) != num_nodes:
        raise ValueError(
            f"bitstring length ({len(bitstring)}) must equal "
            f"number of nodes ({num_nodes})."
        )

    x = [int(b) for b in bitstring]

    for u, v, _ in graph.weighted_edge_list():
        if x[u] == 1 and x[v] == 1:
            return False

    return True


def mis_feasibility_ratio(counts: dict[str, int], graph: rx.PyGraph) -> float:
    """Return the fraction of Qiskit shots that represent independent sets."""
    total_shots = sum(counts.values())

    if total_shots == 0:
        raise ValueError("counts must contain at least one shot.")

    feasible_shots = 0

    for bitstring, count in counts.items():
        # Qiskit ordering -> graph/node ordering
        bitstring = bitstring[::-1]

        if is_independent_set(
            bitstring,
            graph,
        ):
            feasible_shots += count

    return feasible_shots / total_shots


def recover_mis(bitstring: str, graph: rx.PyGraph, seed: int | None = None) -> str:
    """Remove a random endpoint of each conflict until the set is independent."""
    rng = random.Random(seed)

    n = graph.num_nodes()

    if len(bitstring) != n:
        raise ValueError(
            f"bitstring length ({len(bitstring)}) must equal " f"number of nodes ({n})."
        )

    x = [int(b) for b in bitstring]
    while True:
        conflict = None

        for u, v, _ in graph.weighted_edge_list():
            if x[u] == 1 and x[v] == 1:
                conflict = (u, v)
                break

        if conflict is None:
            break

        u, v = conflict

        x[rng.choice((u, v))] = 0

    recovered = "".join(map(str, x))

    if not is_independent_set(recovered, graph):
        raise RuntimeError("MIS recover produced an infeasible solution.")

    return recovered


def improve_mis(bitstring: str, graph: rx.PyGraph) -> str:
    """Greedily extend a feasible independent set in descending weight order."""
    if not is_independent_set(bitstring, graph):
        raise ValueError("bitstring must already be a feasible independent set.")

    x = [int(b) for b in bitstring]

    n = graph.num_nodes()
    weights = Ham._get_node_weights(graph)

    candidates = sorted(
        range(n),
        key=lambda i: weights[i],
        reverse=True,
    )

    for i in candidates:
        if x[i] == 1:
            continue

        if all(x[j] == 0 for j in graph.neighbors(i)):
            x[i] = 1

    return "".join(map(str, x))


def mis_lp_upper_bound(graph: rx.PyGraph) -> float:
    """Bound the maximum independent set weight by linear programming."""
    n = graph.num_nodes()

    weights = np.array(
        Ham._get_node_weights(graph),
        dtype=float,
    )

    edges = graph.weighted_edge_list()

    # scipy.linprog performs minimization,
    # so maximize w^T x -> minimize -w^T x
    c = -weights

    A_ub = np.zeros(
        (len(edges), n),
        dtype=float,
    )

    b_ub = np.ones(
        len(edges),
        dtype=float,
    )

    for row, (u, v, _) in enumerate(edges):
        A_ub[row, u] = 1.0
        A_ub[row, v] = 1.0

    bounds = [(0.0, 1.0) for _ in range(n)]

    result = linprog(
        c=c,
        A_ub=A_ub,
        b_ub=b_ub,
        bounds=bounds,
        method="highs",
    )

    if not result.success:
        raise RuntimeError(f"MWIS LP relaxation failed: {result.message}")

    return float(-result.fun)
