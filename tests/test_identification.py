"""Unit tests for ARX identification and transfer function estimation."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
import pytest
from src.identification.arx_model import fit_arx, simulate_arx, build_regression_matrix
from src.identification.transfer_function import fit_first_order_continuous, cross_validate


def make_first_order_data(K=1.0, tau=0.5, nk=1, dt=0.02, N=500, noise=0.02):
    """Generate synthetic first-order step-response data."""
    np.random.seed(0)
    u = np.zeros(N)
    for i in range(0, N, 30):
        u[i:i+30] = np.random.choice([-1.0, 1.0])
    y = np.zeros(N)
    alpha = np.exp(-dt / tau)
    for k in range(nk, N):
        y[k] = alpha * y[k-1] + K * (1 - alpha) * u[k - nk]
    y += np.random.normal(0, noise, N)
    return y, u


class TestARXModel:
    def test_fit_returns_correct_param_count(self):
        y, u = make_first_order_data()
        r = fit_arx(y, u, na=3, nb=3, nk=1)
        assert len(r.theta) == 6

    def test_fit_achieves_reasonable_accuracy(self):
        y, u = make_first_order_data(noise=0.005)
        r = fit_arx(y, u, na=2, nb=2, nk=1)
        assert r.fit_percent > 70.0, f"Expected fit > 70%, got {r.fit_percent:.1f}%"

    def test_aic_fpe_are_finite(self):
        y, u = make_first_order_data()
        r = fit_arx(y, u, na=2, nb=2, nk=1)
        assert np.isfinite(r.aic)
        assert np.isfinite(r.fpe)
        assert r.fpe > 0

    def test_regression_matrix_shape(self):
        y, u = make_first_order_data(N=100)
        na, nb, nk = 3, 2, 1
        Phi, Y = build_regression_matrix(y, u, na, nb, nk)
        assert Phi.shape[1] == na + nb
        assert Phi.shape[0] == Y.shape[0]

    def test_simulate_arx_same_length(self):
        y, u = make_first_order_data()
        r = fit_arx(y, u, na=2, nb=2, nk=1)
        y_sim = simulate_arx(r.theta, u, r.na, r.nb, r.nk)
        assert len(y_sim) == len(y)


class TestTransferFunction:
    def test_dc_gain_estimate(self):
        y, u = make_first_order_data(K=2.0, tau=0.3, noise=0.005)
        r = fit_arx(y, u, na=2, nb=2, nk=1)
        K_est, tau_est, _ = fit_first_order_continuous(r, dt=0.02)
        assert abs(K_est - 2.0) < 0.5, f"K estimate {K_est:.3f} too far from 2.0"

    def test_cross_validate_returns_keys(self):
        y, u = make_first_order_data(N=500)
        r = fit_arx(y[:300], u[:300], na=2, nb=2, nk=1)
        metrics = cross_validate(r, y[300:], u[300:])
        for key in ('fit_percent', 'rmse', 'residual_acf1', 'whiteness_passed'):
            assert key in metrics


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
