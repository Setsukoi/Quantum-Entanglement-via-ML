import numpy as np
from src.state import zero, one, kron, probabilities

print(kron(zero, zero))
print(kron(zero, one))
print(kron(one, zero))
print(kron(one, one))

bell = [1/np.sqrt(2), 0, 0, 1/np.sqrt(2)]
print(probabilities(bell))