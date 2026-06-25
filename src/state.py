import numpy as np

# Qubit Basis State
zero = np.array([1, 0], dtype=complex)
one = np.array([0, 1], dtype=complex)

def kron(state1, state2):
    """Tensor product of two states."""
    return np.kron(state1, state2)

def probabilities(state):
    """Probability of each measurement outcome."""
    return np.abs(state) ** 2