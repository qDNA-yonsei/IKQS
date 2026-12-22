import numpy as np
import rustworkx as rx
import jax
import jax.numpy as jnp
from pennylane.qnn import iqp_expval as op_expval
import iqpopt as iqp

from qiskit import QuantumCircuit
from qiskit.circuit.library import RXXGate

jax.config.update("jax_enable_x64", True)


def iqp_ops(graph: rx.PyGraph):
    num_nodes = graph.num_nodes()
    edges = graph.weighted_edge_list()

    ops = np.zeros((len(edges), num_nodes), dtype=np.int32)
    for k, (u, v, w) in enumerate(edges):
        ops[k, u] = 1
        ops[k, v] = 1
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


def maxcut_loss_fn(graph, circuit, ops, num_samples):
    edges = graph.weighted_edge_list()
    weights = jnp.array([float(w) for _, _, w in edges], dtype=jnp.float64)
    ops = jnp.array(ops, dtype=jnp.int32)

    def loss_fn(params, circuit, ops, num_samples, key):
        expvals, stds = op_expval(
            ops, params, circuit.gates, circuit.n_qubits, num_samples, key
        )
        return -0.5 * jnp.sum(weights * (1.0 - expvals))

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


def optimize_iqp(graph, iqp_config, random_seed):
    num_nodes = graph.num_nodes()
    num_iters = iqp_config.get("num_iters", 1000)
    num_samples = iqp_config.get("num_samples", 100)
    optimizer = iqp_config.get("optimizer", "Adam")
    stepsize = iqp_config.get("stepsize", 0.001)

    np.random.seed(random_seed)
    key = jax.random.PRNGKey(random_seed)

    ops = iqp_ops(graph)
    gates = iqp_gates(graph, include_single_body=True)
    simulator = iqp.IqpSimulator(num_nodes, gates)

    loss_kwargs = {
        "params": np.random.normal(0, 1, len(gates)),
        "circuit": simulator,
        "ops": ops,
        "num_samples": num_samples,
        "key": key,
    }

    loss_fn = maxcut_loss_fn(graph, simulator, ops, num_samples)
    trainer = iqp.Trainer(optimizer, loss_fn, stepsize)
    trainer.train(num_iters, loss_kwargs, random_state=random_seed, turbo=100)
    return trainer.final_params
