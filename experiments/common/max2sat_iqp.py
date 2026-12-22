import numpy as np
import rustworkx as rx
from qiskit import QuantumCircuit
from qiskit.circuit.library import RXXGate
from .max2sat import ising_coefficients, clause_weight


def max2sat_iqp_ops(graph: rx.PyGraph):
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


def optimize_iqp_max2sat(graph, iqp_config, random_seed):
    import jax
    import jax.numpy as jnp
    from pennylane.qnn import iqp_expval
    import iqpopt as iqp

    jax.config.update("jax_enable_x64", True)
    z, zz = ising_coefficients(graph)
    coefficients = jnp.asarray(np.concatenate((z, zz)) / clause_weight(graph))

    def loss_fn(params, circuit, ops, num_samples, key):
        expvals, _ = iqp_expval(
            ops,
            params,
            circuit.gates,
            circuit.n_qubits,
            num_samples,
            key,
        )
        return jnp.dot(coefficients, expvals)

    gates = iqp_gates(graph)
    simulator = iqp.IqpSimulator(graph.num_nodes(), gates)
    loss_kwargs = {
        "params": np.random.default_rng(random_seed).normal(size=len(gates)),
        "circuit": simulator,
        "ops": max2sat_iqp_ops(graph),
        "num_samples": iqp_config.get("num_samples", 100),
        "key": jax.random.PRNGKey(random_seed),
    }
    trainer = iqp.Trainer(
        iqp_config.get("optimizer", "Adam"),
        loss_fn,
        iqp_config.get("stepsize", 0.001),
    )
    trainer.train(
        iqp_config.get("num_iters", 1000),
        loss_kwargs,
        random_state=random_seed,
        turbo=iqp_config.get("turbo", 100),
    )
    return trainer.final_params
