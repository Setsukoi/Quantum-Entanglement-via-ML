import numpy as np
from src.entanglement import concurrence, is_entangled
from src.state import probabilities

def random_single_qubit_state():
    state = np.random.randn(2) + 1j*np.random.randn(2)
    state = state / np.linalg.norm(state)
    return state

def random_product_state():
    q1 = random_single_qubit_state()
    q2 = random_single_qubit_state()
    return np.kron(q1, q2)

def random_two_qubit_state():
    state = np.random.randn(4) + 1j*np.random.randn(4)
    state = state / np.linalg.norm(state)
    return state

def generate_dataset(a, b):
    X = []
    y = []

    for _ in range(a):
        psi = random_product_state()
        X.append(np.concatenate([psi.real, psi.imag, probabilities(psi)]))
        y.append(int(is_entangled(psi)))

    for _ in range(b):
        psi = random_two_qubit_state()
        X.append(np.concatenate([psi.real, psi.imag, probabilities(psi)]))
        y.append(int(is_entangled(psi)))

    X = np.array(X)
    y = np.array(y)

    return X, y
