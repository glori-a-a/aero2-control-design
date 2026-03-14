"""
Dual-Rotor Plant Simulation
============================
Simulates a first-order electromechanical rotor system:
    G(s) = K / (τs + 1)

with optional nonlinearities:
  - Dead-zone (motor dead-band)
  - Saturation
  - Gaussian sensor noise
  - Time delay (zero-order hold)

Used to validate controller designs before hardware deployment.
"""

import numpy as np
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class PlantConfig:
    K: float = 1.0            # DC gain
    tau: float = 0.5          # time constant (s)
    dt: float = 0.01          # sample time (s)
    deadzone: float = 0.0     # input dead-zone (V)
    noise_std: float = 0.01   # output sensor noise std dev
    delay_steps: int = 0      # transport delay (samples)
    u_min: float = -5.0
    u_max: float = 5.0


class FirstOrderPlant:
    """
    Discrete-time simulation of G(s) = K/(τs+1) via Euler integration.

    Models the rotor dynamics identified from the Quanser Aero2 step-response
    experiments, re-implemented in Python for software-in-the-loop testing.
    """

    def __init__(self, config: PlantConfig):
        self.cfg = config
        self.reset()

    def reset(self):
        self._y = 0.0                                         # plant state (output)
        self._u_buffer = [0.0] * max(1, self.cfg.delay_steps + 1)

    def step(self, u_cmd: float, add_noise: bool = True) -> tuple:
        """
        Advance plant by one time step.

        Parameters
        ----------
        u_cmd     : raw control command (volts)
        add_noise : whether to add sensor noise to output

        Returns
        -------
        (y_clean, y_noisy) : tuple of clean and measured outputs
        """
        cfg = self.cfg

        # Saturation
        u = float(np.clip(u_cmd, cfg.u_min, cfg.u_max))

        # Dead-zone nonlinearity
        if abs(u) < cfg.deadzone:
            u = 0.0
        elif u > 0:
            u -= cfg.deadzone
        else:
            u += cfg.deadzone

        # Transport delay buffer
        self._u_buffer.append(u)
        u_delayed = self._u_buffer.pop(0)

        # Euler integration: dy/dt = (K*u - y) / τ
        dy = (cfg.K * u_delayed - self._y) / cfg.tau
        self._y += dy * cfg.dt

        y_clean = self._y
        y_noisy = y_clean + np.random.normal(0, cfg.noise_std) if add_noise else y_clean

        return y_clean, y_noisy


def run_closed_loop(plant: FirstOrderPlant,
                    controller,
                    setpoints: np.ndarray,
                    dt: float,
                    add_noise: bool = True) -> dict:
    """
    Run a full closed-loop simulation over a sequence of setpoints.

    Parameters
    ----------
    plant      : FirstOrderPlant instance
    controller : CascadeController or any object with .step() and .reset()
    setpoints  : array of reference pitch angles (degrees)
    dt         : sample time (s)
    add_noise  : whether to inject sensor noise

    Returns
    -------
    dict with arrays: t, r, y, u, error
    """
    N = len(setpoints)
    t = np.arange(N) * dt
    r = setpoints
    y = np.zeros(N)
    u = np.zeros(N)

    plant.reset()
    controller.reset()

    velocity = 0.0    # approximated as finite difference of output

    for k in range(N):
        y_clean, y_meas = plant.step(u[k - 1] if k > 0 else 0.0, add_noise)
        y[k] = y_meas

        # Approximate velocity from finite difference
        if k > 0:
            velocity = (y[k] - y[k - 1]) / dt

        # Cascade controller step
        if hasattr(controller, 'outer'):
            u[k] = controller.step(r[k], y[k], velocity)
        else:
            u[k] = controller.step(r[k], y[k])

    error = r - y
    return {'t': t, 'r': r, 'y': y, 'u': u, 'error': error}


def compute_performance_metrics(result: dict) -> dict:
    """
    Compute standard step-response performance metrics.
    """
    r_final = result['r'][-1]
    y = result['y']
    t = result['t']
    e = result['error']

    # Settling time (2% band)
    band = 0.02 * abs(r_final)
    settled_idx = np.where(np.abs(e) <= band)[0]
    settling_time = float(t[settled_idx[0]]) if len(settled_idx) > 0 else float(t[-1])

    # Rise time (10% → 90%)
    y_10 = 0.1 * r_final
    y_90 = 0.9 * r_final
    idx_10 = np.argmax(y >= y_10)
    idx_90 = np.argmax(y >= y_90)
    rise_time = float(t[idx_90] - t[idx_10]) if idx_90 > idx_10 else float('nan')

    # Overshoot
    overshoot = float(max(0.0, (np.max(y) - r_final) / abs(r_final) * 100)) if r_final != 0 else 0.0

    # Steady-state error
    ss_error = float(np.mean(np.abs(e[-50:])))

    return {
        'settling_time_s': settling_time,
        'rise_time_s': rise_time,
        'overshoot_percent': overshoot,
        'steady_state_error': ss_error,
        'rmse': float(np.sqrt(np.mean(e**2)))
    }
