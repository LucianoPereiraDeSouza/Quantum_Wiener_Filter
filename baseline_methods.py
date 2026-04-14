"""Métodos baseline de mitigação de erro quântico.

Inclui implementações simuladas e reprodutíveis de:
- ZNE (Zero-Noise Extrapolation)
- PEC (Probabilistic Error Cancellation)
- CDR (Clifford Data Regression)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Sequence

import numpy as np

from wiener_filter import project_density_matrix


@dataclass
class MitigationOutput:
    """Saída padronizada dos métodos de mitigação."""

    rho_mitigated: np.ndarray
    observable: float
    shot_overhead: float


def expectation_value(rho: np.ndarray, observable: np.ndarray) -> float:
    """Calcula <O> = Tr(rho O)."""
    return float(np.real(np.trace(rho @ observable)))


def _polyfit_extrapolation(x: Sequence[float], y: np.ndarray, degree: int) -> np.ndarray:
    """Extrapola y(x) para x=0 por ajuste polinomial (vetorial)."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=complex)
    cols = y.reshape((len(x), -1))
    degree = min(degree, len(x) - 1)
    est0 = np.zeros(cols.shape[1], dtype=complex)

    for j in range(cols.shape[1]):
        coeff = np.polyfit(x, cols[:, j], deg=degree)
        est0[j] = np.polyval(coeff, 0.0)

    return est0.reshape(y.shape[1:])


def zne_mitigate(
    scaled_rhos: Iterable[np.ndarray],
    scale_factors: Sequence[float],
    observable: np.ndarray,
    degree: int = 2,
) -> MitigationOutput:
    """Mitigação por ZNE com extrapolação para ruído zero.

    Args:
        scaled_rhos: estados simulados sob diferentes escalas de ruído.
        scale_factors: fatores de escala correspondentes (ex.: [1, 2, 3]).
        observable: operador de interesse.
    """
    rhos = [np.asarray(r, dtype=complex) for r in scaled_rhos]
    arr = np.stack(rhos, axis=0)
    rho0 = _polyfit_extrapolation(scale_factors, arr, degree=degree)
    rho0 = project_density_matrix(rho0)
    obs = expectation_value(rho0, observable)
    overhead = float(np.sum(scale_factors))
    return MitigationOutput(rho_mitigated=rho0, observable=obs, shot_overhead=overhead)


def pec_mitigate(
    rho_noisy: np.ndarray,
    observable: np.ndarray,
    noise_superop: np.ndarray,
    regularization: float = 1e-6,
) -> MitigationOutput:
    """Mitigação PEC aproximada via quase-probabilidades da inversa do canal.

    Implementação matricial:
        vec(rho_hat) = H^{-1} vec(rho_noisy)

    O overhead é aproximado pela norma-1 do operador inverso, proxy da variância
    associada à decomposição em quase-probabilidades.
    """
    h = np.asarray(noise_superop, dtype=complex)
    dim2 = h.shape[0]
    inv = np.linalg.pinv(h + regularization * np.eye(dim2, dtype=complex))

    d = rho_noisy.shape[0]
    vec = rho_noisy.reshape(d * d, order="F")
    rec_vec = inv @ vec
    rho_hat = rec_vec.reshape((d, d), order="F")
    rho_hat = project_density_matrix(rho_hat)

    obs = expectation_value(rho_hat, observable)
    overhead = float(np.linalg.norm(inv, ord=1))
    return MitigationOutput(rho_mitigated=rho_hat, observable=obs, shot_overhead=overhead)


def cdr_mitigate(
    target_rho_noisy: np.ndarray,
    target_observable_noisy: float,
    observable: np.ndarray,
    train_noisy_observables: Sequence[float],
    train_ideal_observables: Sequence[float],
    reference_clifford_noisy_rho: np.ndarray,
    reference_clifford_ideal_rho: np.ndarray,
) -> MitigationOutput:
    """CDR com regressão linear + correção de estado por circuito de referência.

    - Regressão escalar para observável: O_ideal ≈ a O_noisy + b
    - Correção de estado: rho_hat = rho_target_noisy + (rho_ref_ideal - rho_ref_noisy)
    """
    x = np.asarray(train_noisy_observables, dtype=float)
    y = np.asarray(train_ideal_observables, dtype=float)

    if len(x) < 2 or np.allclose(np.std(x), 0.0):
        a, b = 1.0, float(np.mean(y - x)) if len(x) else 0.0
    else:
        a, b = np.polyfit(x, y, deg=1)

    obs_hat = float(a * target_observable_noisy + b)

    delta = reference_clifford_ideal_rho - reference_clifford_noisy_rho
    rho_hat = target_rho_noisy + delta
    rho_hat = project_density_matrix(rho_hat)

    obs_from_rho = expectation_value(rho_hat, observable)
    obs_blend = 0.5 * obs_hat + 0.5 * obs_from_rho

    # Overhead = circuito alvo + conjunto de treino
    overhead = float(1 + len(train_noisy_observables))
    return MitigationOutput(rho_mitigated=rho_hat, observable=float(obs_blend), shot_overhead=overhead)
