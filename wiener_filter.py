"""Wiener filtering adaptado para mitigação de erro quântico em canais de Kraus.

Este módulo implementa a adaptação matricial da teoria de Wiener para
superoperadores quânticos (representação Liouville), permitindo recuperar
aproximações do estado pré-ruído em cenários NISQ.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List

import numpy as np
from qiskit.quantum_info import Kraus, SuperOp


@dataclass
class WienerRecoveryResult:
    """Resultado da construção do filtro de Wiener quântico."""

    noise_superop: np.ndarray
    recovery_superop: np.ndarray
    assumed_signal_psd: float
    assumed_noise_psd: float


def amplitude_damping_kraus(gamma: float) -> List[np.ndarray]:
    """Retorna operadores de Kraus do canal de amplitude damping (1 qubit).

    Args:
        gamma: Probabilidade de relaxação |1> -> |0>, em [0, 1].
    """
    gamma = float(np.clip(gamma, 0.0, 1.0))
    k0 = np.array([[1.0, 0.0], [0.0, np.sqrt(1.0 - gamma)]], dtype=complex)
    k1 = np.array([[0.0, np.sqrt(gamma)], [0.0, 0.0]], dtype=complex)
    return [k0, k1]


def characterize_amplitude_damping(rho_in: np.ndarray, rho_out: np.ndarray) -> float:
    """Estima gamma do amplitude damping via população excitada.

    Usa p1_out ≈ (1-gamma) p1_in. Se p1_in ~ 0, retorna 0.
    """
    p1_in = float(np.real_if_close(rho_in[1, 1]))
    p1_out = float(np.real_if_close(rho_out[1, 1]))
    if p1_in <= 1e-12:
        return 0.0
    gamma_hat = 1.0 - (p1_out / p1_in)
    return float(np.clip(gamma_hat, 0.0, 1.0))


def kraus_to_superoperator(kraus_ops: Iterable[np.ndarray]) -> np.ndarray:
    """Converte uma lista de operadores de Kraus em superoperador Liouville."""
    return np.array(SuperOp(Kraus(list(kraus_ops))).data, dtype=complex)


def wiener_recovery_superoperator(
    noise_superop: np.ndarray,
    signal_psd: float = 1.0,
    noise_psd: float = 1e-2,
    epsilon: float = 1e-10,
) -> np.ndarray:
    """Constrói filtro de Wiener matricial para superoperadores.

    Fórmula matricial (analogia LMMSE):
        W = H^† (H H^† + (S_nn / S_xx) I)^(-1)

    onde H é o superoperador do ruído. Para S_nn -> 0, recupera pseudo-inversa
    regularizada de H.
    """
    h = np.array(noise_superop, dtype=complex)
    lam = float(noise_psd / max(signal_psd, epsilon))
    left = h @ h.conj().T + lam * np.eye(h.shape[0], dtype=complex)
    return h.conj().T @ np.linalg.pinv(left, rcond=epsilon)


def build_wiener_recovery_from_kraus(
    kraus_ops: Iterable[np.ndarray],
    signal_psd: float = 1.0,
    noise_psd: float = 1e-2,
) -> WienerRecoveryResult:
    """Deriva o mapa de recuperação a partir de uma descrição de Kraus."""
    h = kraus_to_superoperator(kraus_ops)
    w = wiener_recovery_superoperator(h, signal_psd=signal_psd, noise_psd=noise_psd)
    return WienerRecoveryResult(
        noise_superop=h,
        recovery_superop=w,
        assumed_signal_psd=signal_psd,
        assumed_noise_psd=noise_psd,
    )


def apply_recovery_map(rho_noisy: np.ndarray, recovery_superop: np.ndarray) -> np.ndarray:
    """Aplica mapa de recuperação (Liouville) ao estado ruidoso."""
    d = rho_noisy.shape[0]
    vec_noisy = rho_noisy.reshape(d * d, order="F")
    vec_rec = recovery_superop @ vec_noisy
    rho_rec = vec_rec.reshape((d, d), order="F")
    return project_density_matrix(rho_rec)


def project_density_matrix(rho: np.ndarray) -> np.ndarray:
    """Projeta matriz arbitrária no conjunto de estados densidade físicos."""
    herm = 0.5 * (rho + rho.conj().T)
    vals, vecs = np.linalg.eigh(herm)
    vals = np.clip(np.real(vals), 0.0, None)
    trace = vals.sum()
    if trace <= 1e-14:
        d = rho.shape[0]
        return np.eye(d, dtype=complex) / d
    vals /= trace
    proj = (vecs * vals) @ vecs.conj().T
    return proj


def matrix_wiener_filter_for_amplitude_damping(
    gamma: float,
    signal_psd: float = 1.0,
    noise_psd: float = 1e-2,
) -> WienerRecoveryResult:
    """Atalho: deriva filtro de Wiener para canal de amplitude damping."""
    kraus_ops = amplitude_damping_kraus(gamma)
    return build_wiener_recovery_from_kraus(
        kraus_ops=kraus_ops,
        signal_psd=signal_psd,
        noise_psd=noise_psd,
    )
