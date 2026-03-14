"""
ARX Model Identification
========================
Fits ARX (AutoRegressive with eXogenous input) models of the form:

    A(q) y(t) = B(q) u(t) + e(t)

to input-output data using least-squares estimation.
Supports model order selection via AIC, FPE, and residual analysis.
"""

import numpy as np
from scipy import signal
from dataclasses import dataclass
from typing import Tuple, Optional


@dataclass
class ARXResult:
    na: int                    # output AR order
    nb: int                    # input order
    nk: int                    # input delay
    theta: np.ndarray          # [a1..ana, b1..bnb] parameter vector
    fit_percent: float         # NRMSE fit (%), higher = better
    aic: float
    fpe: float
    residuals: np.ndarray
    y_hat: np.ndarray


def build_regression_matrix(y: np.ndarray, u: np.ndarray,
                             na: int, nb: int, nk: int) -> Tuple[np.ndarray, np.ndarray]:
    """
    Construct the regression matrix Phi and target vector Y for least-squares.

    Each row of Phi: [-y(t-1) ... -y(t-na) | u(t-nk) ... u(t-nk-nb+1)]
    """
    N = len(y)
    max_lag = max(na, nb + nk - 1)
    n_valid = N - max_lag

    Phi = np.zeros((n_valid, na + nb))
    Y = y[max_lag:]

    for i in range(n_valid):
        t = i + max_lag
        for j in range(na):
            Phi[i, j] = -y[t - j - 1]
        for j in range(nb):
            Phi[i, na + j] = u[t - nk - j]

    return Phi, Y


def fit_arx(y: np.ndarray, u: np.ndarray,
            na: int, nb: int, nk: int = 1) -> ARXResult:
    """
    Estimate ARX model parameters via ordinary least squares.

    Parameters
    ----------
    y   : output signal (N,)
    u   : input signal (N,)
    na  : number of past output terms
    nb  : number of past input terms
    nk  : input delay (dead-time), default 1

    Returns
    -------
    ARXResult with estimated parameters and validation metrics
    """
    Phi, Y = build_regression_matrix(y, u, na, nb, nk)
    theta, _, _, _ = np.linalg.lstsq(Phi, Y, rcond=None)

    # One-step-ahead prediction
    y_hat_partial = Phi @ theta
    max_lag = max(na, nb + nk - 1)
    y_hat = np.concatenate([y[:max_lag], y_hat_partial])

    residuals = y - y_hat
    N = len(Y)
    n_params = na + nb

    # NRMSE fit percentage
    fit = max(0.0, (1 - np.sqrt(np.mean(residuals[max_lag:]**2)) /
                    np.std(y[max_lag:])) * 100)

    # Information criteria
    sigma2 = np.mean(residuals[max_lag:]**2)
    aic = N * np.log(sigma2) + 2 * n_params
    fpe = sigma2 * (N + n_params) / (N - n_params)

    return ARXResult(
        na=na, nb=nb, nk=nk,
        theta=theta,
        fit_percent=fit,
        aic=aic,
        fpe=fpe,
        residuals=residuals,
        y_hat=y_hat
    )


def select_best_arx(y: np.ndarray, u: np.ndarray,
                    na_range: range, nb_range: range,
                    nk: int = 1,
                    criterion: str = 'aic') -> ARXResult:
    """
    Grid search over (na, nb) orders and return the model with lowest AIC or FPE.

    Parameters
    ----------
    criterion : 'aic' | 'fpe' | 'fit'
    """
    best: Optional[ARXResult] = None
    best_score = np.inf if criterion != 'fit' else -np.inf

    for na in na_range:
        for nb in nb_range:
            try:
                result = fit_arx(y, u, na, nb, nk)
                score = (result.aic if criterion == 'aic' else
                         result.fpe if criterion == 'fpe' else
                         -result.fit_percent)
                if score < best_score:
                    best_score = score
                    best = result
            except Exception:
                continue

    if best is None:
        raise ValueError("No valid ARX model found in given order ranges.")
    return best


def simulate_arx(theta: np.ndarray, u: np.ndarray,
                 na: int, nb: int, nk: int,
                 y0: Optional[np.ndarray] = None) -> np.ndarray:
    """
    Free-run simulation of ARX model (not one-step-ahead).
    Uses model output recursively — tests generalisation beyond training data.
    """
    N = len(u)
    y_sim = np.zeros(N)
    if y0 is not None:
        y_sim[:len(y0)] = y0

    max_lag = max(na, nb + nk - 1)

    for t in range(max_lag, N):
        y_val = 0.0
        for j in range(na):
            y_val -= theta[j] * y_sim[t - j - 1]
        for j in range(nb):
            idx = t - nk - j
            if 0 <= idx < N:
                y_val += theta[na + j] * u[idx]
        y_sim[t] = y_val

    return y_sim
