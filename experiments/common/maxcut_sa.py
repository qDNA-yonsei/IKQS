"""Simulated annealing for maxcut."""

import math
import random
import numpy as np


def get_adjacency(G):
    """
    rx.PyGraph -> adjacency list
    adj[i] = [(j, w), ...]
    """
    n = G.num_nodes()
    adj = [[] for _ in range(n)]

    for u, v, w in G.weighted_edge_list():
        w = float(w)
        adj[u].append((v, w))
        adj[v].append((u, w))

    return adj


def maxcut_value(G, x):
    """
    x[i] in {0, 1}
    """
    value = 0.0

    for u, v, w in G.weighted_edge_list():
        if x[u] != x[v]:
            value += float(w)

    return value


def flip_delta(adj, x, i):
    """
    Change in MaxCut objective if bit i is flipped.

    If an edge is currently uncut -> flipping i makes it cut: +w
    If currently cut -> flipping i removes it: -w
    """
    delta = 0.0

    for j, w in adj[i]:
        if x[i] == x[j]:
            delta += w
        else:
            delta -= w

    return delta


def simulated_annealing_maxcut(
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

    x = [rng.randint(0, 1) for _ in range(n)]

    current_value = maxcut_value(G, x)

    best_x = x.copy()
    best_value = current_value

    weighted_degrees = [sum(abs(w) for _, w in adj[i]) for i in range(n)]

    scale = np.mean(weighted_degrees)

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

            delta = flip_delta(adj, x, i)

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
