from qiskit import QuantumCircuit, Aer, execute
from qiskit.quantum_info import DensityMatrix
import numpy as np
from qiskit.quantum_info import Kraus, SuperOp
from wiener_filter import kraus_to_superoperator, wiener_recovery_superoperator, apply_wiener_recovery

# Prepare ideal state (example: |+⟩)
qc_ideal = QuantumCircuit(1)
qc_ideal.h(0)
rho_ideal = DensityMatrix.from_instruction(qc_ideal).data

# Apply amplitude damping noise (gamma=0.1)
gamma = 0.1
kraus_ops = [
    np.array([[1, 0], [0, np.sqrt(1-gamma)]], dtype=complex),
    np.array([[0, np.sqrt(gamma)], [0, 0]], dtype=complex)
]
noise_superop = kraus_to_superoperator(kraus_ops)

# Simulate noisy execution
qc_noisy = qc_ideal.copy()
# (In practice, execute on noisy simulator; here we apply noise analytically)
rho_noisy = SuperOp(Kraus(kraus_ops)).evolve(rho_ideal)

# Build Wiener recovery
recovery_superop = wiener_recovery_superoperator(noise_superop, signal_psd=1.0, noise_psd=0.01)

# Mitigate
rho_mitigated = apply_wiener_recovery(rho_noisy, recovery_superop)

# Evaluate fidelity
from qiskit.quantum_info import state_fidelity
fidelity = state_fidelity(rho_ideal, rho_mitigated)
print(f"Fidelity: {fidelity:.4f}")  # Expected: ~0.98