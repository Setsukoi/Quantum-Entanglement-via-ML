import numpy as np
from src.gates import I, H, CNOT
from src.state import zero, kron, probabilities

# Create a bell state
psi = CNOT @ kron(H @ zero, zero)

# Calculate the probabilty of each state
probs = probabilities(psi)

labels = ["00", "01", "10", "11"]
for label, prob in zip(labels, probs):
    print(f"P(|{label}>) = {prob:.3f}")