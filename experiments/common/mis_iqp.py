import numpy as np
import rustworkx as rx
import jax
import jax.numpy as jnp
from pennylane.qnn import iqp_expval as op_expval
import iqpopt as iqp

from qiskit import QuantumCircuit
from qiskit.circuit.library import RXXGate

jax.config.update("jax_enable_x64", True)


def mis_iqp_ops(graph: rx.PyGraph):
    """
    Observable ordering:

    ops[0:n]     = Z_i
    ops[n:n+|E|] = Z_u Z_v
    """
    num_nodes = graph.num_nodes()
    edges = graph.weighted_edge_list()

    ops = np.zeros((num_nodes + len(edges), num_nodes), dtype=np.int32)

    # single-body observables: Z_i
    for i in range(num_nodes):
        ops[i, i] = 1

    # two-body observables: Z_u Z_v
    for k, (u, v, _) in enumerate(edges):
        ops[num_nodes + k, u] = 1
        ops[num_nodes + k, v] = 1

    return ops


def iqp_gates(graph: rx.PyGraph, include_single_body: bool = True):
    num_nodes = graph.num_nodes()
    edges = graph.weighted_edge_list()

    gates = []
    if include_single_body:
        for i in range(num_nodes):
            gates.append([[i]])

    for u, v, w in edges:
        gates.append([[u, v]])
    return gates


def mis_loss_fn(graph, node_weights, penalty):
    """
    Minimize

        L = -sum_i w_i E[x_i]
            + penalty * sum_(u,v) E[x_u x_v]

    where

        x_i = (1 - Z_i) / 2.

    Parameters
    ----------
    graph:
        rustworkx PyGraph.

    node_weights:
        shape (num_nodes,).
        Weight/profit of selecting each vertex.

    penalty:
        Positive scalar controlling infeasibility penalty.
    """
    num_nodes = graph.num_nodes()
    edges = graph.weighted_edge_list()

    node_weights = jnp.asarray(node_weights, dtype=jnp.float64)
    penalty = jnp.asarray(penalty, dtype=jnp.float64)

    u_idx = jnp.asarray(
        [u for u, v, w in edges],
        dtype=jnp.int32,
    )
    v_idx = jnp.asarray(
        [v for u, v, w in edges],
        dtype=jnp.int32,
    )

    def loss_fn(params, circuit, ops, num_samples, key):
        expvals, stds = op_expval(
            ops,
            params,
            circuit.gates,
            circuit.n_qubits,
            num_samples,
            key,
        )

        # <Z_i>
        z = expvals[:num_nodes]

        # <Z_u Z_v>
        zz = expvals[num_nodes:]

        # E[x_i] = (1 - <Z_i>) / 2
        x_mean = 0.5 * (1.0 - z)

        # Expected weighted objective
        reward = jnp.sum(node_weights * x_mean)

        # E[x_u x_v]
        conflict_prob = 0.25 * (1.0 - z[u_idx] - z[v_idx] + zz)

        infeasibility = jnp.sum(conflict_prob)

        # minimize
        return -reward + penalty * infeasibility

    return loss_fn


def iqp_circuit(gates, params, num_qubits, measure=False):
    params = np.asarray(params, dtype=float)
    qc = QuantumCircuit(num_qubits)

    if len(gates) != len(params):
        raise ValueError(f"len(gates)={len(gates)} but len(params)={len(params)}")

    for gate, theta in zip(gates, params):
        qubits = list(gate[0])

        if len(qubits) == 1:
            qc.rx(-2.0 * theta, qubits[0])
        elif len(qubits) == 2:
            qc.append(RXXGate(-2.0 * theta), qubits)

    if measure:
        qc.measure_all()

    return qc


def optimize_iqp_mis(
    graph,
    iqp_config,
    random_seed,
):
    num_nodes = graph.num_nodes()

    num_iters = iqp_config.get("num_iters", 1000)
    num_samples = iqp_config.get("num_samples", 100)
    optimizer = iqp_config.get("optimizer", "Adam")
    stepsize = iqp_config.get("stepsize", 0.001)

    node_weights = np.array(
        [float(graph[i]) for i in range(num_nodes)],
        dtype=float,
    )
    penalty = iqp_config.get(
        "penalty",
        1.1 * np.max(node_weights),
    )

    np.random.seed(random_seed)
    key = jax.random.PRNGKey(random_seed)

    ops = mis_iqp_ops(graph)
    gates = iqp_gates(
        graph,
        include_single_body=True,
    )

    simulator = iqp.IqpSimulator(
        num_nodes,
        gates,
    )
    initial_params = np.random.normal(0, 1, len(gates))

    loss_kwargs = {
        "params": initial_params,
        "circuit": simulator,
        "ops": ops,
        "num_samples": num_samples,
        "key": key,
    }

    loss_fn = mis_loss_fn(
        graph,
        node_weights=node_weights,
        penalty=penalty,
    )

    trainer = iqp.Trainer(
        optimizer,
        loss_fn,
        stepsize,
    )

    trainer.train(
        num_iters,
        loss_kwargs,
        random_state=random_seed,
        turbo=100,
    )

    return trainer.final_params
