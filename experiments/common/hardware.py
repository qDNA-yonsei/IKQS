"""IBM Runtime sampling and single-reference IKQS."""

from collections import Counter

from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
from qiskit_ibm_runtime import QiskitRuntimeService, SamplerV2, Session

from functions import IKQS
from .problems import best_sample, improve


def connect(api_key, backend_name, instance=None):
    if not api_key.strip():
        raise ValueError(
            "Set API_KEY in the configuration cell before running on IBM Quantum."
        )
    service = QiskitRuntimeService(
        channel="ibm_quantum_platform", token=api_key, instance=instance or None
    )
    return service.backend(backend_name)


def iqp_reference(problem, graph, seed, num_iters=1000, num_samples=100):
    if problem == "maxcut":
        from .maxcut_iqp import iqp_circuit, iqp_gates, optimize_iqp
    elif problem == "mis":
        from .mis_iqp import iqp_circuit, iqp_gates, optimize_iqp_mis as optimize_iqp
    else:
        from .max2sat_iqp import (
            iqp_circuit,
            iqp_gates,
            optimize_iqp_max2sat as optimize_iqp,
        )

    config = dict(
        num_iters=num_iters, num_samples=num_samples, optimizer="Adam", stepsize=0.001
    )
    params = optimize_iqp(graph, config, seed)
    return iqp_circuit(iqp_gates(graph), params, graph.num_nodes())


def sample(sampler, backend, circuits, layout, seed, shots):
    pm = generate_preset_pass_manager(
        backend=backend,
        optimization_level=1,
        initial_layout=layout,
        seed_transpiler=seed,
        routing_method="none" if layout else None,
    )
    counts = Counter()
    result = sampler.run(pm.run(circuits), shots=shots).result()
    for pub in result:
        counts.update(pub.data.meas.get_counts())
    return counts


def run_ikqs(
    problem,
    graph,
    layout,
    target,
    backend,
    seed,
    iterations,
    dim,
    shots,
    initial_reference="Uniform",
    postprocess=False,
    recover=False,
):
    """Keep the highest-scoring bitstring as the next reference."""
    if problem == "mis" and postprocess:
        raise ValueError("For MIS, use recover=True instead of local search.")
    if initial_reference not in ("Uniform", "IQP"):
        raise ValueError("Choose Uniform or IQP.")
    reference = iqp_reference(problem, graph, seed) if initial_reference == "IQP" else None
    best_bits, best_value = None, -1.0
    history = []
    with Session(backend=backend) as session:
        sampler = SamplerV2(mode=session)
        for step in range(iterations):
            if best_bits is not None:
                state = IKQS.generate_bitstring_state(best_bits)
            elif reference is None:
                state = IKQS.generate_uniform_superposition(graph.num_nodes())
            else:
                state = reference
            # Include the unmodified IQP state only on the first iteration.
            skip = int(step > 0 or reference is None)
            circuits = IKQS.generate_krylov_circuits(target, state, dim + skip)[skip:]
            counts = sample(sampler, backend, circuits, layout, seed, shots)
            bits, value = best_sample(
                problem, graph, [s[::-1] for s in counts], seed, recover
            )
            if postprocess:
                bits, value = improve(problem, graph, bits)
            if value > best_value:
                best_bits, best_value = bits, value
            history.append(best_value)
            print(f"Iteration {step + 1:02d} | best = {best_value:.6f}")
    return best_bits, best_value, history
