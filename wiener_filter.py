import numpy as np
from qiskit.quantum_info import Kraus, SuperOp

def kraus_to_superoperator(kraus_ops):
    """Convert Kraus operators to superoperator matrix (Liouville representation)."""
    return np.array(SuperOp(Kraus(list(kraus_ops))).data, dtype=complex)

def wiener_recovery_superoperator(noise_superop, signal_psd=1.0, noise_psd=1e-2, epsilon=1e-10):
    """
    Construct Wiener filter recovery matrix.
    
    Args:
        noise_superop: Superoperator matrix H (d² × d²)
        signal_psd: Signal power spectral density (S_xx)
        noise_psd: Noise power spectral density (S_nn)
        epsilon: Regularization floor for numerical stability
    
    Returns:
        W: Recovery superoperator (d² × d²)
    """
    h = np.array(noise_superop, dtype=complex)
    lam = float(noise_psd / max(signal_psd, epsilon))
    left = h @ h.conj().T + lam * np.eye(h.shape[0], dtype=complex)
    return h.conj().T @ np.linalg.pinv(left, rcond=epsilon)

def apply_wiener_recovery(rho_noisy, recovery_superop):
    """Apply Wiener recovery and project to valid density operator."""
    d = rho_noisy.shape[0]
    y = rho_noisy.flatten(order='F')  # Column-major vectorization
    x_hat = recovery_superop @ y
    rho_raw = x_hat.reshape((d, d), order='F')
    
    # Physical projection
    rho = (rho_raw + rho_raw.conj().T) / 2  # Hermitize
    eigvals, eigvecs = np.linalg.eigh(rho)
    eigvals = np.maximum(eigvals, 0)  # Clip negatives
    eigvals /= eigvals.sum()  # Renormalize
    rho_mitigated = eigvecs @ np.diag(eigvals) @ eigvecs.conj().T
    
    return rho_mitigated