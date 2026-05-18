import numpy as np


def normalize(state):
    """Return a normalized copy of a quantum state vector."""
    state = np.asarray(state, dtype=complex)
    norm = np.linalg.norm(state)
    if norm == 0:
        raise ValueError("Cannot normalize the zero vector.")
    return state / norm


def concurrence(state):
    """Measure entanglement for a pure two-qubit state.

    For |psi> = a|00> + b|01> + c|10> + d|11>, concurrence is
    2 * |ad - bc|. Product states have concurrence 0; maximally entangled
    Bell states have concurrence 1.
    """
    state = normalize(state)
    if state.shape != (4,):
        raise ValueError("Concurrence expects a two-qubit state with 4 amplitudes.")

    a, b, c, d = state
    return float(2 * np.abs(a * d - b * c))


def is_entangled(state, threshold=1e-8):
    """Classify a pure two-qubit state using concurrence."""
    return concurrence(state) > threshold


def state_features(state):
    """Convert a two-qubit state into real-valued ML features."""
    state = normalize(state)
    probabilities = np.abs(state) ** 2
    return np.concatenate([state.real, state.imag, probabilities])
