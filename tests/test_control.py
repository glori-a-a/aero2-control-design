"""Unit tests for PID controller and closed-loop simulation."""
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
import pytest
from src.control.pid_controller import PIDGains, PIDController, CascadeController, tune_from_model
from src.simulation.plant_model import PlantConfig, FirstOrderPlant, run_closed_loop, compute_performance_metrics


class TestPIDController:
    def _make_pid(self):
        g = PIDGains(kp=2.0, ki=0.5, kd=0.1, output_min=-10.0, output_max=10.0)
        return PIDController(g, dt=0.02)

    def test_zero_error_gives_zero_output(self):
        pid = self._make_pid()
        out = pid.step(0.0, 0.0)
        assert abs(out) < 1e-9

    def test_output_is_clamped(self):
        pid = self._make_pid()
        out = pid.step(1000.0, 0.0)   # huge setpoint
        assert out <= 10.0

    def test_antiwindup_prevents_saturation_drift(self):
        pid = self._make_pid()
        for _ in range(500):
            pid.step(100.0, 0.0)
        out = pid.step(0.0, 0.0)
        assert abs(out) < 15.0   # should recover quickly

    def test_reset_clears_state(self):
        pid = self._make_pid()
        for _ in range(50):
            pid.step(1.0, 0.0)
        pid.reset()
        out = pid.step(1.0, 1.0)
        assert abs(out) < 1.0


class TestCascadeController:
    def test_tune_from_model_returns_cascade(self):
        ctrl = tune_from_model(K=1.0, tau=0.5, dt=0.02)
        assert isinstance(ctrl, CascadeController)

    def test_cascade_step_runs(self):
        ctrl = tune_from_model(K=1.0, tau=0.5, dt=0.02)
        out = ctrl.step(10.0, 5.0, 2.0)
        assert np.isfinite(out)


class TestClosedLoop:
    def test_steady_state_tracking(self):
        cfg = PlantConfig(K=1.0, tau=0.5, dt=0.02, noise_std=0.0, delay_steps=0)
        plant = FirstOrderPlant(cfg)
        ctrl  = tune_from_model(1.0, 0.5, 0.02, desired_bandwidth_hz=2.0)

        N = 300
        r = np.full(N, 10.0)
        result = run_closed_loop(plant, ctrl, r, dt=0.02, add_noise=False)

        ss_error = abs(result['y'][-1] - 10.0)
        assert ss_error < 1.0, f"Steady-state error too large: {ss_error:.3f}°"

    def test_metrics_keys_present(self):
        cfg = PlantConfig(K=1.0, tau=0.5, dt=0.02, noise_std=0.0)
        plant = FirstOrderPlant(cfg)
        ctrl  = tune_from_model(1.0, 0.5, 0.02)
        r = np.concatenate([np.zeros(50), np.full(250, 15.0)])
        result = run_closed_loop(plant, ctrl, r, dt=0.02, add_noise=False)
        m = compute_performance_metrics(result)
        for k in ('settling_time_s', 'rise_time_s', 'overshoot_percent',
                  'steady_state_error', 'rmse'):
            assert k in m


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
