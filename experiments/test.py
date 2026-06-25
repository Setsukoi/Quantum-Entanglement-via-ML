import numpy as np
from src.state import zero, one, kron, probabilities
from experiments.bell_state import psi
from src.entanglement import concurrence, is_entangled

product = kron(zero, zero)
print(concurrence(product))
print(is_entangled(product))

print(concurrence(psi))
print(is_entangled(psi))