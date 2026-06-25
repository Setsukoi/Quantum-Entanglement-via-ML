# Quantum Entanglement Classifier via Machine Learning

A minimal Python project that trains a neural network to classify whether a two-qubit quantum state is **entangled** or **separable** using the concurrence.

## How it works

1. **State generation** — randomly sample product states and arbitrary two-qubit states
2. **Feature extraction** — concatenate real parts, imaginary parts, and measurement probabilities of the state vector.
3. **Concurrence** — $C = 2|ad - bc|$; a state is entangled when $C > 0$
4. **Classifier** — a 3-layer MLP (`128 → 64 → 32`) with early stopping.
