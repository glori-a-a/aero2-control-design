"""
Cascaded PID Controller
=======================
Implements a two-loop cascaded PID architecture:
  - Inner loop: motor velocity control (fast, high-bandwidth)
  - Outer loop: rotor pitch-angle control (slow, low-bandwidth)

Both controllers use:
  - Anti-windup (integrator clamping)
  - Derivative filter (low-pass on D-term to suppress noise)
  - Configurable sample time
"""

import numpy as np
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class PIDGains:
    kp: float
    ki: float
    kd: float
    output_min: float = -1.0
    output_max: float = 1.0
    derivative_filter_N: float = 20.0   # filter coefficient (higher = less filtering)


class PIDController:
    """
    Discrete-time PID with anti-windup and derivative filter.

    Discretised via Tustin (bilinear) method.
    """

    def __init__(self, gains: PIDGains, dt: float, name: str = "PID"):
        self.gains = gains
        self.dt = dt
        self.name = name
        self.reset()

    def reset(self):
        self._integral = 0.0
        self._prev_error = 0.0
        self._prev_derivative = 0.0

    def step(self, setpoint: float, measurement: float) -> float:
        """
        Compute PID output for one time step.

        Parameters
        ----------
        setpoint    : desired value
        measurement : current measured value

        Returns
        -------
        control output (clamped to [output_min, output_max])
        """
        g = self.gains
        e = setpoint - measurement

        # Proportional
        P = g.kp * e

        # Integral with anti-windup (back-calculation via clamping)
        self._integral += g.ki * e * self.dt

        # Derivative with low-pass filter
        # D(s) = kd * N*s / (s + N)  →  Tustin discretisation
        N = g.derivative_filter_N
        alpha = N * self.dt / (2 + N * self.dt)
        deriv_raw = (e - self._prev_error) / self.dt
        D = alpha * (deriv_raw + self._prev_derivative)
        self._prev_derivative = deriv_raw

        raw_output = P + self._integral + g.kd * D

        # Clamp output
        output = float(np.clip(raw_output, g.output_min, g.output_max))

        # Anti-windup: freeze integrator if saturated
        if raw_output != output:
            self._integral -= g.ki * e * self.dt

        self._prev_error = e
        return output


@dataclass
class CascadeController:
    """
    Two-loop cascaded PID for dual-rotor pitch control.

    Architecture:
        reference_pitch (°)
            → [Outer PID] → velocity_setpoint (°/s)
                → [Inner PID] → motor_voltage (V)
    """
    outer: PIDController   # pitch angle loop
    inner: PIDController   # motor velocity loop

    def reset(self):
        self.outer.reset()
        self.inner.reset()

    def step(self, pitch_setpoint: float,
             pitch_measured: float,
             velocity_measured: float) -> float:
        """
        Compute motor voltage command.

        Parameters
        ----------
        pitch_setpoint   : desired pitch angle (degrees)
        pitch_measured   : current pitch angle (degrees)
        velocity_measured: current rotor velocity (degrees/s)

        Returns
        -------
        motor_voltage : float, clamped by inner loop limits
        """
        velocity_cmd = self.outer.step(pitch_setpoint, pitch_measured)
        motor_voltage = self.inner.step(velocity_cmd, velocity_measured)
        return motor_voltage


def tune_from_model(K: float, tau: float, dt: float,
                    desired_bandwidth_hz: float = 2.0) -> CascadeController:
    """
    Heuristic loop-shaping tuner for cascade PID based on identified model.

    Given first-order model G(s) = K/(τs+1), design inner and outer PIDs
    targeting the specified closed-loop bandwidth.

    This mirrors the manual tuning procedure used on the Quanser Aero2 platform,
    now automated for reproducibility.
    """
    wc = 2 * np.pi * desired_bandwidth_hz    # desired crossover frequency (rad/s)

    # Inner loop: fast velocity controller
    # Target bandwidth ~5× outer loop
    kp_inner = (5 * wc * tau) / K
    ki_inner = wc / K
    kd_inner = tau / (2 * K)

    inner_gains = PIDGains(
        kp=kp_inner, ki=ki_inner, kd=kd_inner,
        output_min=-5.0, output_max=5.0
    )

    # Outer loop: slower pitch angle controller
    kp_outer = wc * 0.8
    ki_outer = wc * 0.1
    kd_outer = 0.05

    outer_gains = PIDGains(
        kp=kp_outer, ki=ki_outer, kd=kd_outer,
        output_min=-180.0, output_max=180.0   # velocity setpoint (°/s)
    )

    return CascadeController(
        inner=PIDController(inner_gains, dt, name="InnerVelocity"),
        outer=PIDController(outer_gains, dt, name="OuterPitch")
    )
