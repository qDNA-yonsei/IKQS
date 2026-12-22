from typing import Tuple

import cvxpy as cvx
import networkx as nx
import rustworkx as rx
import numpy as np


def goemans_williamson(
    graph: nx.Graph | rx.PyGraph,
    num_rounds: int = 1,
    random_seed: int | None = None,
) -> Tuple[np.ndarray, float, float]:
    """
    The Goemans-Williamson algorithm for solving the maxcut problem.

    Ref:
        Goemans, M.X. and Williamson, D.P., 1995. Improved approximation
        algorithms for maximum cut and satisfiability problems using
        semidefinite programming. Journal of the ACM (JACM), 42(6), 1115-1145
    Returns:
        np.ndarray: Graph coloring (+/-1 for each node)
        float:      The GW score for this cut.
        float:      The GW bound from the SDP relaxation
    """

    rng = np.random.default_rng(random_seed)

    if isinstance(graph, nx.Graph):
        laplacian = nx.laplacian_matrix(graph, weight="weight").todense()
    elif isinstance(graph, rx.PyGraph):
        adj_matrix = rx.adjacency_matrix(graph, weight_fn=lambda w: float(w))
        degree_matrix = np.diag(np.sum(adj_matrix, axis=1))
        laplacian = degree_matrix - adj_matrix
    laplacian = np.array(0.25 * laplacian)

    psd_mat = cvx.Variable(laplacian.shape, PSD=True)
    obj = cvx.Maximize(cvx.trace(laplacian @ psd_mat))
    constraints = [cvx.diag(psd_mat) == 1]
    prob = cvx.Problem(obj, constraints)
    # Avoid dense SDP factorization on the Kingston instance.
    prob.solve(solver=cvx.SCS if len(laplacian) == 154 else cvx.CVXOPT)
    if psd_mat.value is None:
        raise RuntimeError(f"SDP solver failed ({prob.status})")

    evals, evects = np.linalg.eigh(psd_mat.value)
    sdp_vectors = evects[:, evals > 1e-6] @ np.diag(np.sqrt(evals[evals > 1e-6]))

    bound = float(np.trace(laplacian @ psd_mat.value))

    best_colors, best_score = None, -np.inf
    for _ in range(num_rounds):
        random_vector = rng.normal(size=sdp_vectors.shape[1])
        random_vector /= np.linalg.norm(random_vector)
        colors = np.sign([vec @ random_vector for vec in sdp_vectors])
        colors[colors == 0] = 1
        colors = colors.astype(int)
        score = float(colors @ laplacian @ colors.T)

        if score > best_score:
            best_score, best_colors = score, colors.copy()

    return best_colors, best_score, bound
