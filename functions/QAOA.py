"""Build, optimize and sample QAOA circuits."""

from collections.abc import Mapping
from typing import Any

import numpy as np
import rustworkx as rx
from qiskit.circuit import QuantumCircuit
from qiskit.circuit.library import QAOAAnsatz
from qiskit.primitives import BaseEstimatorV2, StatevectorEstimator
from qiskit.quantum_info import SparsePauliOp
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
from qiskit_ibm_runtime import EstimatorV2, SamplerV2
from qiskit_ibm_runtime.fake_provider import FakeSherbrooke
from scipy.optimize import OptimizeResult, minimize

from functions import Graph, utils


def generate_qaoa_ansatz(
    cost_hamiltonian: SparsePauliOp,
    reps: int = 1,
    params: list[float] | np.ndarray | None = None,
    measure_all: bool = False,
) -> QuantumCircuit:
    """Build a QAOA circuit with optional parameter binding and measurement."""
    qaoa_ansatz = QAOAAnsatz(cost_operator=cost_hamiltonian, reps=reps)

    if params is not None:
        params = np.asarray(params, dtype=float)
        param_list = list(qaoa_ansatz.parameters)

        if len(params) != len(param_list):
            raise ValueError(
                f"Number of params must be {len(param_list)}, but got {len(params)}."
            )

        param_dict = {p: v for p, v in zip(param_list, params)}
        qaoa_ansatz = qaoa_ansatz.assign_parameters(param_dict)

    if measure_all:
        qaoa_ansatz.measure_all()

    return qaoa_ansatz


def optimize_qaoa_exact(
    cost_Hamiltonian: SparsePauliOp,
    qaoa_ansatz: QuantumCircuit,
    initial_params: np.ndarray,
    options: dict[str, Any],
    track: bool = False,
) -> tuple[OptimizeResult, list[float]]:
    """Minimize the statevector expectation and return the result and loss history."""
    method = options.get("method", "COBYLA")
    tol = options.get("tol", 1e-3)
    maxiter = options.get("maxiter", 100)
    estimator = StatevectorEstimator()

    fun_history = []

    def fun(params: np.ndarray) -> float:
        pub = (qaoa_ansatz, cost_Hamiltonian, params)
        job = estimator.run([pub])
        obj = float(job.result()[0].data.evs.item())
        return obj

    if method == "COBYLA":

        def fun_cobyla(params: np.ndarray) -> float:
            loss = fun(params)
            fun_history.append(loss)

            if track:
                print(f"step {len(fun_history):4d} | loss {loss: .8f}")

            return loss

        result = minimize(
            fun=fun_cobyla,
            x0=np.asarray(initial_params, dtype=float),
            method="COBYLA",
            tol=tol,
            options={"maxiter": maxiter},
        )

    else:
        raise ValueError("Currently method should be 'COBYLA'.")

    if track:
        print(result)

    return result, fun_history


def optimize_qaoa_shot(
    cost_Hamiltonian: SparsePauliOp,
    qaoa_ansatz: QuantumCircuit,
    initial_params: np.ndarray,
    options: dict[str, Any],
    track: bool = False,
) -> tuple[OptimizeResult, list[float]]:
    """Minimize the sampled expectation and return the result and loss history."""
    backend = options.get("backend", FakeSherbrooke())
    estimator = options.get("estimator", EstimatorV2)
    shots = options.get("shots", 1024)
    method = options.get("method", "COBYLA")
    tol = options.get("tol", 1e-3)
    maxiter = options.get("maxiter", 100)

    pm = generate_preset_pass_manager(optimization_level=3, backend=backend)
    candidate_ansatz = pm.run(qaoa_ansatz)
    isa_Hamiltonian = cost_Hamiltonian.apply_layout(candidate_ansatz.layout)

    fun_history = []

    def fun(
        params: np.ndarray,
        ansatz: QuantumCircuit,
        hamiltonian: SparsePauliOp,
        estimator: BaseEstimatorV2,
    ) -> float:
        pub = (ansatz, hamiltonian, params)
        job = estimator.run([pub])
        obj = float(job.result()[0].data.evs.item())
        return obj

    estimator = estimator(mode=backend, options={"default_shots": shots})

    if method == "COBYLA":

        def fun_cobyla(
            params: np.ndarray,
            ansatz: QuantumCircuit,
            hamiltonian: SparsePauliOp,
            estimator: BaseEstimatorV2,
        ) -> float:
            loss = fun(params, ansatz, hamiltonian, estimator)
            fun_history.append(loss)

            if track:
                print(f"step {len(fun_history):4d} | loss {loss: .8f}")

            return loss

        result = minimize(
            fun=fun_cobyla,
            x0=initial_params,
            args=(candidate_ansatz, isa_Hamiltonian, estimator),
            method=method,
            tol=tol,
            options={"maxiter": maxiter},
        )

    else:
        raise ValueError("Currently method should be 'COBYLA'.")

    if track:
        print(result)

    return result, fun_history


def sample_qaoa(
    qaoa_ansatz: QuantumCircuit,
    params: np.ndarray,
    options: dict[str, Any],
    folded: bool = False,
) -> dict[str, int]:
    """Return QAOA measurement counts, optionally merging complementary outcomes."""
    backend = options.get("backend", FakeSherbrooke())
    sampler = options.get("sampler", SamplerV2)
    shots = options.get("shots", 1024)

    pm = generate_preset_pass_manager(optimization_level=3, backend=backend)
    candidate_ansatz = pm.run(qaoa_ansatz)
    optimized_ansatz = candidate_ansatz.assign_parameters(params)

    sampler = sampler(mode=backend)
    sampler.options.default_shots = shots

    pub = (optimized_ansatz,)
    job = sampler.run([pub], shots=shots)
    counts_bin = job.result()[0].data.meas.get_counts()

    if folded:
        counts_bin_folded = {}
        for bitstring, count in counts_bin.items():
            if bitstring[0] == "1":
                flipped = "".join("1" if b == "0" else "0" for b in bitstring)
                counts_bin_folded[flipped] = counts_bin_folded.get(flipped, 0) + count
            else:
                counts_bin_folded[bitstring] = counts_bin_folded.get(bitstring, 0) + count
        counts_bin = counts_bin_folded

    return counts_bin


def most_likely(dist_int: Mapping[int, float], graph: rx.PyGraph) -> tuple[str, float]:
    """Return the most likely bitstring and its cut value."""
    keys = list(dist_int.keys())
    values = list(dist_int.values())
    most_likely_int = keys[np.argmax(np.abs(values))]
    most_likely_bitstring = utils.integer_to_bitstring(most_likely_int, len(graph))
    most_likely_cut_val = Graph.maxcut_value(graph, most_likely_bitstring)
    return most_likely_bitstring, most_likely_cut_val
