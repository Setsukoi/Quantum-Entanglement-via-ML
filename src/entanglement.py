import numpy as np

def concurrence(state):
    """Determine the entanglement score."""
    state = np.asarray(state, dtype=complex)

    # Normalization
    state = state / np.linalg.norm(state)

    # Calculate the concurrence
    a, b, c, d = state
    return 2 * abs(a*d - b*c)

def is_entangled(state):
    return concurrence(state) > 1e-8