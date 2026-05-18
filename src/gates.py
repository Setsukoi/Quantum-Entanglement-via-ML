import numpy as np

# Identify Gate
I = np.array([[1, 0],
              [0, 1]], dtype=complex)

# Bit-Flip Gate
X = np.array([[0, 1],
              [1, 0]], dtype=complex)

# Hadamard Gate
H = (1/np.sqrt(2)) * np.array([[1, 1],
                               [1, -1]], dtype=complex)

# Controlled NOT Gate
CNOT = np.array([[1, 0, 0, 0],
                 [0, 1, 0, 0],
                 [0, 0, 0, 1],
                 [0, 0, 1, 0]], dtype=complex)