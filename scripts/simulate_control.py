"""
Closed-Loop Control Simulation
================================
Runs the cascaded PID controller on the identified plant model,
evaluates performance metrics, and generates figures.

Run:
    python scripts/simulate_control.py
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from src.control.pid_controller import tune_from_model, PIDGains, PIDController, CascadeController
from src.simulation.plant_model import PlantConfig, FirstOrderPlant, run_closed_loop, compute_performance_metrics

# ── Plant parameters (from identification) ────────────────────────────────────
K_ID   = 1.0    # identified DC gain
TAU_ID = 0.5    # identified time constant (s)
DT     = 0.02   # 50 Hz

# ── Build plant ───────────────────────────────────────────────────────────────
cfg = PlantConfig(K=K_ID, tau=TAU_ID, dt=DT,
                  deadzone=0.02, noise_std=0.015, delay_steps=2)
plant = FirstOrderPlant(cfg)

# ── Auto-tune cascade PID from model ─────────────────────────────────────────
controller = tune_from_model(K_ID, TAU_ID, DT, desired_bandwidth_hz=1.5)

# ── Reference profile: multi-step sequence ───────────────────────────────────
T_SIM = 20.0
N = int(T_SIM / DT)
r = np.zeros(N)
r[50:200]   = 15.0    # step to +15°
r[200:400]  = -10.0   # step to -10°
r[400:600]  = 20.0    # step to +20°
r[600:800]  = 0.0     # return to 0°
r[800:]     = 10.0    # hold at 10°

# ── Simulation ────────────────────────────────────────────────────────────────
print("=" * 60)
print("  CLOSED-LOOP CONTROL SIMULATION")
print("=" * 60)

result = run_closed_loop(plant, controller, r, DT, add_noise=True)
metrics = compute_performance_metrics(result)

print(f"  Settling time  : {metrics['settling_time_s']:.3f} s")
print(f"  Rise time      : {metrics['rise_time_s']:.3f} s")
print(f"  Overshoot      : {metrics['overshoot_percent']:.1f}%")
print(f"  SS error       : {metrics['steady_state_error']:.4f}°")
print(f"  Tracking RMSE  : {metrics['rmse']:.4f}°")

# ── Robustness sweep: vary K ± 30% ───────────────────────────────────────────
print("\n  Robustness sweep (K ± 30%) ...")
gains_sweep = [0.7, 0.85, 1.0, 1.15, 1.30]
sweep_results = {}
for g_factor in gains_sweep:
    plant_s = FirstOrderPlant(PlantConfig(K=K_ID * g_factor, tau=TAU_ID, dt=DT,
                                          noise_std=0.015, delay_steps=2))
    res_s = run_closed_loop(plant_s, controller, r, DT)
    m_s = compute_performance_metrics(res_s)
    sweep_results[g_factor] = (res_s, m_s)
    print(f"    K×{g_factor:.2f}  → SS error={m_s['steady_state_error']:.4f}°, "
          f"overshoot={m_s['overshoot_percent']:.1f}%")

# ── Figures ───────────────────────────────────────────────────────────────────
os.makedirs('figures', exist_ok=True)
t = result['t']

fig, axes = plt.subplots(3, 1, figsize=(12, 10))
fig.suptitle('Cascaded PID — Closed-Loop Simulation (Aero2 Pitch Control)', fontsize=13, fontweight='bold')

# Plot 1: Tracking performance
ax = axes[0]
ax.plot(t, result['r'], 'k--', linewidth=1.2, label='Reference (°)')
ax.plot(t, result['y'], 'steelblue',  linewidth=1.2, label='Output (noisy)')
ax.fill_between(t, result['r'] - 0.5, result['r'] + 0.5,
                alpha=0.15, color='grey', label='±0.5° band')
ax.set_ylabel('Pitch angle (°)')
ax.set_title(f'Tracking — RMSE={metrics["rmse"]:.3f}°, Overshoot={metrics["overshoot_percent"]:.1f}%')
ax.legend()
ax.grid(True, alpha=0.3)

# Plot 2: Control effort
ax = axes[1]
ax.plot(t, result['u'], 'darkorange', linewidth=0.8, label='Motor voltage (V)')
ax.axhline(cfg.u_max, color='r', linestyle='--', linewidth=0.7, label='Saturation limits')
ax.axhline(cfg.u_min, color='r', linestyle='--', linewidth=0.7)
ax.set_ylabel('Control effort (V)')
ax.set_title('Control Signal')
ax.legend()
ax.grid(True, alpha=0.3)

# Plot 3: Robustness sweep
ax = axes[2]
colors = plt.cm.RdYlGn(np.linspace(0.2, 0.9, len(gains_sweep)))
for (gf, (res_s, _)), col in zip(sweep_results.items(), colors):
    ax.plot(res_s['t'], res_s['y'], color=col, linewidth=0.9,
            label=f'K×{gf:.2f}', alpha=0.85)
ax.plot(t, result['r'], 'k--', linewidth=1.0, label='Reference')
ax.set_xlabel('Time (s)')
ax.set_ylabel('Pitch angle (°)')
ax.set_title('Robustness — Plant DC Gain Variation ±30%')
ax.legend(ncol=3, fontsize=8)
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('figures/control_simulation.png', dpi=150, bbox_inches='tight')
print("\n  Saved: figures/control_simulation.png")
print("=" * 60)
