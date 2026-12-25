# Analytical Physics & Screening Operations Bounds (2026-11-26)

Generated deterministically by `tools/analytical_bounds.py` (`results/physics/analytical_bounds_2026-11-26.json`).

## 1. Magnetic / Inductive Portal Standoff Decay (vs. 0.45 m Portal Half-Width)

| Range R (m) | R / R_0 | Passive Field Attenuation (R^-3) | Field Drop (dB) | Active EMI Voltage Attenuation (R^-6) | Voltage Drop (dB) | Required TX Power Multiplier (R^12) |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 2.22 | 11 | -20.8 | 120 | -41.6 | 1.45e+04 |
| 2 | 4.44 | 87.8 | -38.9 | 7.71e+03 | -77.7 | 5.94e+07 |
| 8 | 17.78 | 5.62e+03 | -75.0 | 3.16e+07 | -150.0 | 9.97e+14 |
| 15 | 33.33 | 3.7e+04 | -91.4 | 1.37e+09 | -182.7 | 1.88e+18 |
| 25 | 55.56 | 1.71e+05 | -104.7 | 2.94e+10 | -209.4 | 8.64e+20 |

At 8 m standoff, active inductive / magnetic polarizability tensor (MPT) return voltage drops by **3.15e7x (-150.0 dB)** relative to a 0.9 m walk-through portal (half-width 0.45 m), requiring **~9.9e14x** transmit power.

## 2. Interferometric Synthetic-Aperture Passive Radiometry (D = 1.0 m, Filled NETD = 0.1 K)

| Band | Nyquist Receivers (lambda/2) | 15 m Spot (m) | N = 100 Penalty (NETD) | N = 500 Penalty (NETD) | N = 1000 Penalty (NETD) |
|---|---:|---:|---:|---:|---:|
| 35GHz | 54,520 | 0.128 | 545x (54.5 K) | 109x (10.9 K) | 55x (5.5 K) |
| 94GHz | 393,255 | 0.048 | 3933x (393.3 K) | 787x (78.7 K) | 393x (39.3 K) |

## 3. Entrance Tandem Queueing (600 Entrants / 20 min = 30 pax/min, T_sec = 45 s) & PPV (pi = 10^-4, TPR = 0.90)

| FAR p | Blocked Throughput (pax/min) | Blocked Clear Time (min) | Secondary Officers Needed (lambda * p * T_sec) | s=2 Throughput (pax/min) | s=2 Queued After 20 min | PPV (%) | FA per True Threat |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 1% | 24.49 | 24.5 | 0.22 (ceil 1) | 30.00 | 0 | 0.8921% | 111 |
| 5% | 14.12 | 42.5 | 1.12 (ceil 2) | 30.00 | 0 | 0.1797% | 556 |
| 10% | 9.23 | 65.0 | 2.25 (ceil 3) | 26.67 | 67 | 0.0899% | 1,111 |
| 20% | 5.45 | 110.0 | 4.50 (ceil 5) | 13.33 | 333 | 0.0450% | 2,222 |
| 35% | 3.38 | 177.5 | 7.88 (ceil 8) | 7.62 | 448 | 0.0257% | 3,888 |
| 50% | 2.45 | 245.0 | 11.25 (ceil 12) | 5.33 | 493 | 0.0180% | 5,555 |
| 75% | 1.68 | 357.5 | 16.88 (ceil 17) | 3.56 | 529 | 0.0120% | 8,332 |
