import numpy as np
import math 
# Consider this as the user input amplitudes for n-qubits
# for this case let's take 8 qubits
amp = np.array([1/math.sqrt(7), 1/math.sqrt(8), 1/math.sqrt(8), 1/math.sqrt(8), 1/math.sqrt(8), 1/math.sqrt(8), 1/math.sqrt(8), 1/math.sqrt(8)], dtype=complex)

# check number of amplitudes and qubits
N = amp.size
if N == 0:
    raise ValueError("Amplitude array is empty.")
# check N is a power of two and get n_qubits
n_qubits = int(np.log2(N))
if 2**n_qubits != N:
    raise ValueError(f"Number of amplitudes ({N}) is not a power of two. Provide 2^n amplitudes.")

# normalization
total_prob = np.sum(np.abs(amp)**2)
if total_prob == 1:
    print("The amplitudes are normalized.")
else:
    den = np.sqrt(total_prob)
    amp = amp / den
    print("Amplitudes were normalized;\n new amp:\n", amp)

# build computational basis kets dynamically as column vectors (N x 1)
kets = {}
for i in range(N):
    label = format(i, f'0{n_qubits}b')   # binary label with leading zeros, e.g. '000', '001', ...
    col = np.zeros((N, 1), dtype=complex)
    col[i, 0] = 1.0
    kets[label] = col

# flat (shape (N,)) versions for dot products / overlaps
kets_flat = {label: vec.ravel() for label, vec in kets.items()}

# constructing the state vector |psi> as an (N,1) column vector
psi = sum(amp[i] * kets[label] for i, label in enumerate(sorted(kets.keys())))
print(f"n_qubits = {n_qubits}, N = {N}")
print("State vector |psi> (column):\n", psi)

# Unit testing / helpers
def isNormalized(amplitudes):
    a = np.asarray(amplitudes)
    return np.isclose(np.sum(np.abs(a)**2), 1.0)

def DimCheck(amplitudes):
    a = np.asarray(amplitudes)
    # accept any array-like with exactly N elements (1-D or column vector)
    return a.size == N

print("Normalization is enforced? :", isNormalized(amp))
print("Output Vector has correct dimensions? :", DimCheck(amp))


#Used to debug
"""# Example: probability of measuring label '111' if present
example_label = format(7, f'0{n_qubits}b') if 7 < N else list(kets.keys())[0]
overlap = np.vdot(kets_flat[example_label], amp)   # <label|psi>
prob = round(np.abs(overlap)**2,4)
print(f"Overlap <{example_label}|psi> = {overlap}")
print(f"Probability of '{example_label}' = {prob}")"""
