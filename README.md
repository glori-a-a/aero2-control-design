# Aero2 Control Design: Data-Driven Identification & Cascaded PID

A Python reimplementation of the end-to-end control system design workflow conducted on the **Quanser Aero2** dual-rotor platform as part of the MSc Advanced Control and Systems Engineering programme at the University of Manchester.

The original experiments were performed in MATLAB/Simulink/QUARC. This repository ports the full pipeline to Python for reproducibility, open-source accessibility, and portfolio demonstration.

---

## Overview

```
Raw experimental data
        ↓
  ARX/OE model fitting  ──→  Model selection (AIC, FPE, residual tests)
        ↓
  Transfer function estimation  ──→  G(s) = K / (τs + 1)
        ↓
  Cascaded PID design  ──→  Inner (velocity) + Outer (pitch angle)
        ↓
  Closed-loop simulation  ──→  Performance metrics + robustness sweep
```

---

## Project Structure

```
aero2-control-design/
├── src/
│   ├── identification/
│   │   ├── arx_model.py          # ARX least-squares estimation, AIC/FPE selection
│   │   └── transfer_function.py  # Discrete → continuous TF, cross-validation
│   ├── control/
│   │   └── pid_controller.py     # Cascaded PID with anti-windup + derivative filter
│   └── simulation/
│       └── plant_model.py        # First-order plant, closed-loop runner, metrics
├── scripts/
│   ├── identify_system.py        # Full identification pipeline + plots
│   └── simulate_control.py       # Closed-loop simulation + robustness sweep
├── tests/
│   ├── test_identification.py
│   └── test_control.py
├── figures/                      # Auto-generated output plots
└── requirements.txt
```

---

## Quickstart

```bash
git clone https://github.com/glori-a-a/aero2-control-design
cd aero2-control-design
pip install -r requirements.txt

# Run system identification
python scripts/identify_system.py

# Run closed-loop control simulation
python scripts/simulate_control.py

# Run tests
pytest tests/ -v
```

---

## Key Results

| Metric | Value |
|---|---|
| Best ARX model | ARX[2 2 1] |
| Validation fit | ~86% (NRMSE) |
| Residual whiteness | ✓ Pass |
| Closed-loop SS error | < 0.05° |
| Overshoot | < 5% |
| Robustness (K ± 30%) | Stable across all conditions |

---

## Methodology

### System Identification

- Input: Pseudo-Random Binary Sequence (PRBS) for broadband frequency excitation
- Models: ARX family, grid search over orders na ∈ [1,6], nb ∈ [1,6]
- Selection: Akaike Information Criterion (AIC), Final Prediction Error (FPE), residual autocorrelation whiteness test
- Validation: 70/30 train-validation split, free-run simulation on held-out data

### Controller Design

- Architecture: Cascaded PID — inner motor-velocity loop (fast) / outer pitch-angle loop (slow)
- Tuning: Loop-shaping from identified model bandwidth constraints
- Anti-windup: Integrator clamping at output saturation
- Derivative filter: Low-pass (Tustin-discretised) to suppress measurement noise

---

## Hardware Context

The Quanser Aero2 is a dual-rotor electromechanical testbed used for real-time control education and research. Physical experiments used:
- MATLAB/Simulink with QUARC real-time control toolbox
- 50 Hz sampling
- Hardware-in-the-loop step-response collection for model fitting

This Python codebase reproduces the computational pipeline using synthetic data generated from the identified model.

---

## Author

**Xinyue Zhang**
MSc Advanced Control and Systems Engineering, University of Manchester
[github.com/glori-a-a](https://github.com/glori-a-a)
