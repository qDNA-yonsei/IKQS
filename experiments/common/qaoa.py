"""Hardware QAOA with parameter-shift gradients and Adam."""

import numpy as np


from qiskit import QuantumCircuit
from qiskit.quantum_info import SparsePauliOp
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager

from qiskit_ibm_runtime import Session, EstimatorV2, SamplerV2
from qiskit_machine_learning.gradients import ParamShiftEstimatorGradient
from qiskit_machine_learning.optimizers import ADAM


def optimize_qaoa_realdevice(
    cost_Hamiltonian: SparsePauliOp,
    qaoa_ansatz: QuantumCircuit,
    initial_params: np.ndarray,
    options: dict,
    track: bool = False,
):
    backend = options["backend"]
    Estimator = options.get("estimator", EstimatorV2)

    shots = options.get("shots", 1024)
    maxiter = options.get("maxiter", 20)

    lr = options.get("lr", 1e-2)
    tol = options.get("tol", 1e-3)

    session_max_time = options.get("session_max_time", "8h")

    grad_chunk_size = options.get("grad_chunk_size", 2)

    objective_pm = generate_preset_pass_manager(
        optimization_level=3,
        backend=backend,
        seed_transpiler=options["seed"],
        initial_layout=options.get("layout"),
    )

    gradient_pm = generate_preset_pass_manager(
        optimization_level=0,
        backend=backend,
        seed_transpiler=options["seed"],
        initial_layout=options.get("layout"),
    )

    isa_ansatz = objective_pm.run(qaoa_ansatz)

    isa_hamiltonian = cost_Hamiltonian.apply_layout(isa_ansatz.layout)

    parameter_order = list(qaoa_ansatz.parameters)

    fun_history = []
    grad_history = []

    with Session(backend=backend, max_time=session_max_time) as session:

        estimator = Estimator(mode=session, options={"default_shots": shots})

        gradient = ParamShiftEstimatorGradient(
            estimator=estimator,
            pass_manager=gradient_pm,
        )

        def fun(params):

            params = np.asarray(params, dtype=float)

            pub = (isa_ansatz, isa_hamiltonian, params)

            job = estimator.run([pub])

            loss = float(job.result()[0].data.evs.item())

            return loss

        def jac(params):

            params = np.asarray(params, dtype=float)

            grad_parts = []

            for start in range(0, len(parameter_order), grad_chunk_size):

                param_chunk = parameter_order[start : start + grad_chunk_size]

                if track:
                    print(
                        f"gradient params "
                        f"{start + 1}-"
                        f"{min(start + grad_chunk_size, len(parameter_order))}"
                        f"/{len(parameter_order)}"
                    )

                grad_job = gradient.run(
                    circuits=[qaoa_ansatz],
                    observables=[cost_Hamiltonian],
                    parameter_values=[params],
                    parameters=[param_chunk],
                )

                grad_chunk = np.asarray(
                    grad_job.result().gradients[0],
                    dtype=float,
                ).reshape(-1)

                grad_parts.append(grad_chunk)

            grad = np.concatenate(grad_parts)

            grad_history.append(grad.copy())

            if track:
                print(f"gradient norm = " f"{np.linalg.norm(grad):.8f}")

            return grad

        def callback(step, params, value):

            fun_history.append(float(value))

            if track:
                print(f"step {step:4d} | " f"loss {float(value): .8f}")

        optimizer = ADAM(
            maxiter=maxiter,
            lr=lr,
            tol=tol,
            amsgrad=True,
            callback=callback,
        )

        result = optimizer.minimize(
            fun=fun,
            x0=np.asarray(initial_params, dtype=float),
            jac=jac,
        )

        if track:
            print("\nOptimization result")
            print(result)

    return result, fun_history, grad_history


def sample_qaoa_realdevice(
    qaoa_ansatz: QuantumCircuit,
    optimized_params: np.ndarray,
    options: dict,
):
    backend = options["backend"]
    Sampler = options.get("sampler", SamplerV2)
    shots = options.get("shots", 2048)

    param_order = list(qaoa_ansatz.parameters)
    param_map = {param: value for param, value in zip(param_order, optimized_params)}
    optimized_circuit = qaoa_ansatz.assign_parameters(param_map, inplace=False)
    if optimized_circuit.count_ops().get("measure", 0) == 0:
        optimized_circuit.measure_all()

    pm = generate_preset_pass_manager(
        optimization_level=3,
        backend=backend,
        seed_transpiler=options["seed"],
        initial_layout=options.get("layout"),
    )
    isa_circuit = pm.run(optimized_circuit)

    sampler = Sampler(mode=backend)
    job = sampler.run([isa_circuit], shots=shots)
    pub_result = job.result()[0]
    counts = pub_result.data.meas.get_counts()

    return counts
