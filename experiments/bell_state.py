import numpy as np
from src.gates import I, H, CNOT
from src.state import zero, kron, probabilities

# Create a Bell state
psi = CNOT @ kron(H @ zero, zero)

# Calculate the probabilty of each measurement outcome
probs = probabilities(psi)