"""
Transfer Function Estimation from ARX Parameters
=================================================
Converts discrete-time ARX polynomial coefficients to a continuous-time
first-order transfer function G(s) = K / (τs + 1), and provides
cross-validation utilities.
"""

import numpy as np
from scipy import signal
from typing import Tuple
from .arx_model import ARXResult


def arx_to_discrete_tf(result: ARXResult, dt: float) -> signal.TransferFunction:
    """
    Convert ARX theta vector to a scipy discrete TransferFunction.

    ARX: A(q)y = B(q)u
    A polynomial: 1 + a1*q^-1 + ... + ana*q^-na
    B polynomial: b1*q^-nk + ... + bnb*q^-(nk+nb-1)
    """
    na, nb, nk = result.na, result.nb, result.nk
    theta = result.theta

    a_poly = np.concatenate([[1.0], theta[:na]])           # denominator
    b_poly = np.zeros(na + 1)
    for j in range(nb):
        idx = nk + j
        if idx < len(b_poly):
            b_poly[idx] = theta[na + j]

    return signal.dlti(b_poly, a_poly, dt=dt)


def fit_first_order_continuous(result: ARXResult, dt: float
                                ) -> Tuple[float, float, float]:
    """
    Fit G(s) = K / (τs + 1) to the discrete ARX model via step response matching.

    Returns
    -------
    K   : DC gain
    tau : time constant (s)
    td  : estimated dead-time (s) = nk * dt
    """
    # Step response of the discrete ARX model
    sys_d = arx_to_discrete_tf(result, dt)
    t_sim = np.arange(0, 5.0, dt)
    u_step = np.ones(len(t_sim))

    _, y_step = signal.dlsim(sys_d, u_step, t=t_sim)
    y_step = y_step.flatten()

    # DC gain = steady-state value
    K = float(y_step[-1]) if abs(y_step[-1]) > 1e-6 else 1.0

    # Time constant: time to reach 63.2% of steady state
    target = 0.632 * K
    idx = np.argmax(y_step >= target)
    tau = float(t_sim[idx]) if idx > 0 else dt

    td = result.nk * dt

    return K, tau, td


def nrmse(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """Normalised Root Mean Square Error fit percentage."""
    err = y_true - y_pred
    return float(max(0.0, (1 - np.sqrt(np.mean(err**2)) / np.std(y_true)) * 100))


def cross_validate(result: ARXResult, y_val: np.ndarray,
                   u_val: np.ndarray) -> dict:
    """
    Evaluate model on held-out validation set.
    Returns fit%, RMSE, and residual autocorrelation test result.
    """
    from .arx_model import simulate_arx
    y_sim = simulate_arx(result.theta, u_val, result.na, result.nb, result.nk)
    max_lag = max(result.na, result.nb + result.nk - 1)

    y_v = y_val[max_lag:]
    y_s = y_sim[max_lag:]

    fit = nrmse(y_v, y_s)
    rmse = float(np.sqrt(np.mean((y_v - y_s) ** 2)))

    # Residual whiteness test: autocorrelation at lag 1
    resid = y_v - y_s
    resid -= resid.mean()
    acf1 = float(np.corrcoef(resid[:-1], resid[1:])[0, 1])
    white = abs(acf1) < 1.96 / np.sqrt(len(resid))   # 95% confidence band

    return {
        'fit_percent': fit,
        'rmse': rmse,
        'residual_acf1': acf1,
        'whiteness_passed': white
    }
