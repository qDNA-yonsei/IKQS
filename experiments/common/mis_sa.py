"""Simulated annealing for mis."""

import math
import random
import numpy as np


def get_adjacency(G):
    """
    rx.PyGraph -> adjacency list
    adj[i] = [j, ...]
    """
    n = G.num_nodes()
    adj = [[] for _ in range(n)]

    for u, v, _ in G.weighted_edge_list():
        adj[u].append(v)
        adj[v].append(u)

    return adj


def get_node_weights(G):
    """
    Get node weights.

    Graph.generate_graph(..., node_weight_config=...)에서
    node weight가 각 node의 data로 저장되어 있다고 가정.
    """
    weights = []

    for i in range(G.num_nodes()):
        node_data = G[i]

        if isinstance(node_data, (int, float, np.number)):
            weights.append(float(node_data))

        elif isinstance(node_data, dict):
            weights.append(float(node_data["weight"]))

        else:
            weights.append(float(node_data))

    return weights


def mis_value(node_weights, x):
    """
    x[i] in {0, 1}

    x[i] == 1 means node i is included in the independent set.
    """
    value = 0.0

    for i, bit in enumerate(x):
        if bit == 1:
            value += node_weights[i]

    return value


def flip_delta(adj, node_weights, x, i):
    """
    Change in MIS objective if bit i is flipped.

    1 -> 0:
        Always feasible.
        Objective change = -weight[i]

    0 -> 1:
        Allowed only if none of its neighbors are selected.
        Objective change = +weight[i]

    If the flip would violate independence, return None.
    """

    if x[i] == 1:
        return -node_weights[i]

    for j in adj[i]:
        if x[j] == 1:
            return None

    return node_weights[i]


def simulated_annealing_mis(
    G,
    num_updates=8,
    proposals_per_update=256,
    seed=None,
    T0=None,
    Tf=None,
    initial_accept_prob=0.9,
    final_accept_prob=0.01,
):

    rng = random.Random(seed)

    n = G.num_nodes()
    adj = get_adjacency(G)
    node_weights = get_node_weights(G)

    x = [0 for _ in range(n)]

    order = list(range(n))
    rng.shuffle(order)

    for i in order:
        if rng.random() < 0.5:
            if all(x[j] == 0 for j in adj[i]):
                x[i] = 1

    current_value = mis_value(node_weights, x)

    best_x = x.copy()
    best_value = current_value

    scale = np.mean(np.abs(node_weights))

    if scale <= 0:
        scale = 1.0

    if T0 is None:
        T0 = -scale / math.log(initial_accept_prob)

    if Tf is None:
        Tf = -scale / math.log(final_accept_prob)

    if num_updates == 1:
        temperatures = np.array([T0])
    else:
        temperatures = np.geomspace(T0, Tf, num_updates)

    history = []

    total_proposals = 0
    total_accepted = 0

    for update, T in enumerate(temperatures):

        accepted_this_update = 0

        for _ in range(proposals_per_update):

            i = rng.randrange(n)

            delta = flip_delta(
                adj,
                node_weights,
                x,
                i,
            )

            if delta is None:
                total_proposals += 1
                continue

            if delta >= 0:
                accept = True
            else:
                accept_prob = math.exp(delta / T)
                accept = rng.random() < accept_prob

            if accept:
                x[i] ^= 1
                current_value += delta

                accepted_this_update += 1
                total_accepted += 1

                if current_value > best_value:
                    best_value = current_value
                    best_x = x.copy()

            total_proposals += 1

        history.append(
            {
                "update": update,
                "temperature": T,
                "current_value": current_value,
                "best_value": best_value,
                "acceptance_rate": accepted_this_update / proposals_per_update,
                "total_proposals": total_proposals,
            }
        )

    return best_x, best_value, history
