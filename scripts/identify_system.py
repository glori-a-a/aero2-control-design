"""
System Identification Pipeline
===============================
Generates synthetic step-response data (mimicking Quanser Aero2 experiments),
fits ARX model families, selects the best model by AIC/FPE,
and estimates the equivalent continuous-time transfer function.

Run:
    python scripts/identify_system.py
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from src.identification.arx_model import fit_arx, select_best_arx, simulate_arx
from src.identification.transfer_function import fit_first_order_continuous, cross_validate

# ── Reproducibility ───────────────────────────────────────────────────────────
np.random.seed(42)

# ── Simulation parameters ─────────────────────────────────────────────────────
DT = 0.02          # 50 Hz sampling (matches Aero2 QUARC setup)
T_TOTAL = 10.0
N = int(T_TOTAL / DT)
t = np.arange(N) * DT

# ── Generate synthetic plant data (K=1.0, tau=0.5, dead-time=2 steps) ────────
K_TRUE, TAU_TRUE, NK = 1.0, 0.5, 2

# PRBS-like input for better frequency-domain coverage
u = np.zeros(N)
for i in range(0, N, 20):
    u[i:i + 20] = np.random.choice([-1.0, 1.0])

# True first-order discrete response + noise
y = np.zeros(N)
alpha = np.exp(-DT / TAU_TRUE)
for k in range(NK, N):
    y[k] = alpha * y[k - 1] + K_TRUE * (1 - alpha) * u[k - NK]
y += np.random.normal(0, 0.03, N)   # 3% noise

# ── Train / validation split ──────────────────────────────────────────────────
split = int(0.7 * N)
y_train, u_train = y[:split], u[:split]
y_val,   u_val   = y[split:], u[split:]

print("=" * 60)
print("  SYSTEM IDENTIFICATION — Aero2 Rotor Dynamics")
print("=" * 60)
print(f"  Data length : {N} samples ({T_TOTAL:.1f} s @ {1/DT:.0f} Hz)")
print(f"  Train / Val : {split} / {N - split} samples\n")

# ── Grid search over ARX orders ───────────────────────────────────────────────
print("  Searching ARX order space (na ∈ [1,6], nb ∈ [1,6], nk=2) ...")
best = select_best_arx(y_train, u_train,
                       na_range=range(1, 7),
                       nb_range=range(1, 7),
                       nk=NK, criterion='aic')

print(f"\n  Best model : ARX[{best.na} {best.nb} {best.nk}]")
print(f"  Training fit    : {best.fit_percent:.1f}%")
print(f"  AIC             : {best.aic:.2f}")
print(f"  FPE             : {best.fpe:.6f}")

# ── Cross-validate on held-out data ──────────────────────────────────────────
val_metrics = cross_validate(best, y_val, u_val)
print(f"\n  Validation fit  : {val_metrics['fit_percent']:.1f}%")
print(f"  Validation RMSE : {val_metrics['rmse']:.4f}")
print(f"  Residual ACF(1) : {val_metrics['residual_acf1']:.3f}  "
      f"({'PASS ✓' if val_metrics['whiteness_passed'] else 'FAIL ✗'})")

# ── Continuous-time approximation ─────────────────────────────────────────────
K_est, tau_est, td_est = fit_first_order_continuous(best, DT)
print(f"\n  Estimated G(s) ≈ {K_est:.3f} / ({tau_est:.3f}s + 1)  [dead-time ≈ {td_est:.3f}s]")
print(f"  True     G(s) ≈ {K_TRUE:.3f} / ({TAU_TRUE:.3f}s + 1)  [dead-time ≈ {NK*DT:.3f}s]")

# ── Figures ───────────────────────────────────────────────────────────────────
os.makedirs('figures', exist_ok=True)

fig, axes = plt.subplots(3, 1, figsize=(10, 9))
fig.suptitle('ARX System Identification — Aero2 Rotor Dynamics', fontsize=13, fontweight='bold')

# Plot 1: Measured vs predicted (validation set)
max_lag = max(best.na, best.nb + best.nk - 1)
y_sim_val = simulate_arx(best.theta, u_val, best.na, best.nb, best.nk)
t_val = np.arange(len(y_val)) * DT

ax = axes[0]
ax.plot(t_val, y_val, 'k-', linewidth=1.2, label='Measured')
ax.plot(t_val, y_sim_val, 'r--', linewidth=1.2, label=f'ARX[{best.na} {best.nb} {best.nk}] sim')
ax.set_ylabel('Output (normalised)')
ax.set_title(f'Model vs Measured (validation) — fit = {val_metrics["fit_percent"]:.1f}%')
ax.legend(loc='upper right')
ax.grid(True, alpha=0.3)

# Plot 2: Residuals
resid = y_val[max_lag:] - y_sim_val[max_lag:]
ax = axes[1]
ax.plot(t_val[max_lag:], resid, 'steelblue', linewidth=0.8)
ax.axhline(0, color='k', linewidth=0.5)
ax.fill_between(t_val[max_lag:], -2 * val_metrics['rmse'], 2 * val_metrics['rmse'],
                alpha=0.15, color='steelblue', label='±2σ band')
ax.set_ylabel('Residual')
ax.set_title('Prediction Residuals')
ax.legend()
ax.grid(True, alpha=0.3)

# Plot 3: Residual autocorrelation
max_lags_acf = 30
acf = [np.corrcoef(resid[:-k], resid[k:])[0, 1] if k > 0 else 1.0
       for k in range(max_lags_acf + 1)]
conf = 1.96 / np.sqrt(len(resid))

ax = axes[2]
ax.stem(range(max_lags_acf + 1), acf, linefmt='steelblue-', markerfmt='o',
        basefmt='k-')
ax.axhline(conf,  color='r', linestyle='--', linewidth=0.8, label='95% confidence')
ax.axhline(-conf, color='r', linestyle='--', linewidth=0.8)
ax.set_xlabel('Lag (samples)')
ax.set_ylabel('ACF')
ax.set_title('Residual Autocorrelation (whiteness test)')
ax.legend()
ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('figures/identification_results.png', dpi=150, bbox_inches='tight')
print("\n  Saved: figures/identification_results.png")
print("=" * 60)
