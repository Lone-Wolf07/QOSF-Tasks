import numpy as np

#defining the values of a1, a2 a3, a4 respectively 
amp = np.array([2 + 0j,3 - 1.5j,0 - 4j,1 + 2j], dtype=complex)

#using abs just to be sure that we are squaring the magnitude of the complex amplitude
check = np.sum(np.abs(amp)**2)

if check == 1:
    print("The amplitudes are normalized.")
else:

    den = np.sqrt(check)
    amp = amp/den
    print(amp)
    print("The amplitudes have been normalized.")

# dictionary of 2-qubit computational-basis kets as 4x1 column vectors
kets = {
    '00': np.array([[1], [0], [0], [0]], dtype=complex),
    '01': np.array([[0], [1], [0], [0]], dtype=complex),
    '10': np.array([[0], [0], [1], [0]], dtype=complex),
    '11': np.array([[0], [0], [0], [1]], dtype=complex),
}

# constructing the state vector |psi>
psi = amp[0]*kets['00'] + amp[1]*kets['01'] + amp[2]*kets['10'] + amp[3]*kets['11']
print("State vector |psi>:\n", psi)

#Unit testing functions 
def isNormalized(amplitudes):
    check = np.sum(np.abs(amplitudes)**2)
    return np.isclose(check, 1.0)

def DimCheck(amplitudes):
    return amplitudes.shape == (4,)

print("Normalization is enforced? : ", isNormalized(amp))
print("Output Vector has coorect dimensions? : ", DimCheck(amp))

