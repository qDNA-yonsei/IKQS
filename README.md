# IKQS

**Krylov-based Quantum Sampling for Combinatorial Optimization**

Changjae Im and Daniel K. Park

Combinatorial optimization underpins a wide range of scientific and industrial applications, yet finding high-quality solutions remains computationally challenging. Quantum computing has been explored to address these problems, but variational approaches such as the quantum approximate optimization algorithm (QAOA) face costly parameter optimization and trainability challenges. Quantum Krylov subspace methods offer a non-variational approach with rigorous convergence bounds under suitable conditions, but their direct use for combinatorial optimization is ineffective, as evolution under a diagonal cost Hamiltonian leaves computational-basis measurement probabilities unchanged. Here, we introduce Iterative Krylov-based Quantum Sampling (IKQS). By generating Krylov states with a problem-informed non-diagonal Hamiltonian and iteratively updating the reference state, IKQS biases sampling toward high-quality solutions without iterative variational parameter optimization. We derive a conditional theoretical guarantee on the probability of sampling near-optimal solutions. We further combine classically optimized instantaneous quantum polynomial-time circuits with Krylov dynamics, improving solution quality under fixed sampling budgets. Experiments on weighted MaxCut, MIS, and Max-$2$-SAT problems using IBM quantum processors with up to 154 qubits demonstrate competitive optimization performance, with IKQS outperforming the evaluated QAOA baselines in most tested settings.

[Paper](https://arxiv.org/abs/2612.28270)
