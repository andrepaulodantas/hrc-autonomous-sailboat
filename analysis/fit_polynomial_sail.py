import os
"""
Polynomial CL/CD fitting for sail control — as suggested by Eduardo Charles (ecrew team).

Strategy:
  1. Define realistic CL(α) and CD(α) curves for a Bermuda rig sail
     (from ITTC/IMS sail coefficients — literature values)
  2. Fit degree-4 polynomials to both curves
  3. For each AWA, find boom_angle that maximises driving force:
       F_drive ∝ CL(α)·sin(AWA) - CD(α)·cos(AWA)
     where α = AWA - boom_angle  (angle of attack, simplified)
  4. Fit a degree-3 polynomial  optimal_boom = p(AWA)  for fast lookup
  5. Validate against empirical data from mission CSVs
  6. Save coefficients and plot

Output:
  poly_sail_coeffs.npy   — polynomial coefficients for EboatV4_v0
  poly_sail_analysis.pdf — analysis figure
"""

import numpy as np
import pandas as pd
import glob
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.optimize import minimize_scalar
from numpy.polynomial import polynomial as P

# ── 1. Sail aerodynamic data (Bermuda rig, IMS coefficients) ──────────────────
# Source: Claughton & Campbell (1994), normalised for flat sail trim
# α = angle of attack in degrees (between apparent wind and sail chord line)

alpha_data = np.array([  0,  5, 10, 15, 20, 25, 30, 40, 50, 60, 70, 80, 90,
                        100,110,120,135,150,165,180], dtype=float)

CL_data    = np.array([0.00, 0.40, 0.90, 1.30, 1.50, 1.55, 1.45, 1.15, 0.95,
                        0.85, 0.80, 0.75, 0.70, 0.70, 0.75, 0.80, 0.85, 0.70,
                        0.40, 0.00], dtype=float)

CD_data    = np.array([0.05, 0.05, 0.06, 0.08, 0.11, 0.15, 0.20, 0.32, 0.48,
                        0.64, 0.77, 0.88, 0.97, 1.05, 1.10, 1.12, 1.10, 1.00,
                        0.75, 0.50], dtype=float)

# ── 2. Polynomial fit CL(α) and CD(α) ─────────────────────────────────────────
deg = 6
alpha_norm = alpha_data / 180.0   # normalise to [0,1]

cl_coeffs = np.polyfit(alpha_norm, CL_data, deg)
cd_coeffs = np.polyfit(alpha_norm, CD_data, deg)

def CL(alpha_deg):
    return np.polyval(cl_coeffs, np.clip(alpha_deg, 0, 180) / 180.0)

def CD(alpha_deg):
    return np.polyval(cd_coeffs, np.clip(alpha_deg, 0, 180) / 180.0)

# ── 3. Optimal boom for each AWA ───────────────────────────────────────────────
# Driving force (along boat heading) ∝ CL·sin(AWA) - CD·cos(AWA)
# α = AWA - boom_angle   (boom_angle in [0, 45°] → maps to sail AoA)
# We search boom ∈ [0, 45] that maximises F_drive

def drive_force(boom_deg, awa_deg):
    alpha = abs(awa_deg) - boom_deg          # effective AoA
    alpha = np.clip(alpha, 0, 180)
    awa_r = np.deg2rad(abs(awa_deg))
    return -(CL(alpha) * np.sin(awa_r) - CD(alpha) * np.cos(awa_r))

awa_range   = np.arange(0, 181, 5, dtype=float)
opt_boom    = np.zeros_like(awa_range)

for i, awa in enumerate(awa_range):
    if awa < 10:                    # no-go zone: keep boom closed
        opt_boom[i] = 0.0
        continue
    res = minimize_scalar(drive_force, args=(awa,),
                          bounds=(0, 45), method='bounded')
    opt_boom[i] = np.clip(res.x, 0, 45)

# ── 4. Polynomial  optimal_boom = p(AWA) ──────────────────────────────────────
boom_deg_poly = 3
boom_coeffs = np.polyfit(awa_range / 180.0, opt_boom, boom_deg_poly)

def poly_sail_control(awa_sensor_deg: float) -> float:
    """
    Convert raw sensor AWA to boom angle using polynomial CL/CD model.
    Sensor convention: 0° = tailwind, ±180° = headwind.
    Returns boom angle in degrees [0, 45].
    """
    # Remap to aeronautical: sensor 0° (tailwind) → aero 180°
    awa_aero = 180.0 - abs(float(awa_sensor_deg))
    awa_aero = np.clip(awa_aero, 0.0, 180.0)
    boom = np.polyval(boom_coeffs, awa_aero / 180.0)
    return float(np.clip(boom, 0.0, 45.0))

# ── 5. Validate against mission data ──────────────────────────────────────────
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
TRAJ_DIR = os.path.join(REPO_ROOT, "data", "trajectories")
OUT_DIR = os.path.join(os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")), "results", "analysis", "fit_polynomial_sail")
os.makedirs(OUT_DIR, exist_ok=True)
files = glob.glob(os.path.join(TRAJ_DIR, "*.csv"))
dfs   = []
for f in files:
    df = pd.read_csv(f)
    if all(c in df.columns for c in
           ['boom_angle', 'apparent_wind_angle', 'surge_velocity']):
        dfs.append(df[['apparent_wind_angle', 'boom_angle', 'surge_velocity']])

emp = pd.concat(dfs, ignore_index=True).dropna()
emp['awa_abs']  = emp['apparent_wind_angle'].abs()
emp = emp[(emp['surge_velocity'] > 0.1) & (emp['awa_abs'] <= 180)]

# Compute poly-predicted optimal boom for each observed AWA
emp['poly_boom'] = emp['awa_abs'].apply(
    lambda a: np.clip(np.polyval(boom_coeffs, a / 180.0), 0, 45))

# ── 6. Figure ─────────────────────────────────────────────────────────────────
fig, axes = plt.subplots(2, 2, figsize=(13, 9))
fig.suptitle('Polynomial CL/CD Sail Model — Optimal Boom Angle Fitting',
             fontsize=13, fontweight='bold')

alpha_plot = np.linspace(0, 180, 300)

# Panel A: CL and CD curves
ax = axes[0, 0]
ax.plot(alpha_data, CL_data, 'o', color='#1565C0', ms=5, label='CL data')
ax.plot(alpha_plot, CL(alpha_plot), '-', color='#1565C0', lw=2, label='CL poly fit')
ax.plot(alpha_data, CD_data, 's', color='#C62828', ms=5, label='CD data')
ax.plot(alpha_plot, CD(alpha_plot), '--', color='#C62828', lw=2, label='CD poly fit')
ax.set_xlabel('Angle of Attack α (°)'); ax.set_ylabel('Coefficient')
ax.set_title('A.  Sail Lift & Drag Coefficients  (Bermuda rig)')
ax.legend(fontsize=8); ax.grid(True, ls=':', alpha=0.4)

# Panel B: Optimal boom vs AWA
ax = axes[0, 1]
ax.plot(awa_range, opt_boom, 'o', color='#2E7D32', ms=5, label='Numerical optimum')
awa_fine = np.linspace(0, 180, 300)
ax.plot(awa_fine, np.clip(np.polyval(boom_coeffs, awa_fine / 180.0), 0, 45),
        '-', color='#2E7D32', lw=2, label=f'Poly fit (deg {boom_deg_poly})')
# Overlay Fuzzy reference
fuzzy_boom = []
for a in awa_fine:
    if   a <= 45:  fuzzy_boom.append(0.0)
    elif a <= 90:  fuzzy_boom.append((a - 45) * (20/45))
    elif a <= 135: fuzzy_boom.append(20 + (a - 90) * (20/45))
    else:          fuzzy_boom.append(40 + (a - 135) * (5/45))
ax.plot(awa_fine, fuzzy_boom, '--', color='#F57F17', lw=1.5, label='Fuzzy (v4)')
ax.set_xlabel('AWA aeronautical (°)'); ax.set_ylabel('Optimal Boom (°)')
ax.set_title('B.  Optimal Boom Angle vs AWA')
ax.legend(fontsize=8); ax.grid(True, ls=':', alpha=0.4)
ax.set_xlim(0, 180); ax.set_ylim(-2, 48)

# Panel C: Driving force vs boom at selected AWAs
ax = axes[1, 0]
for awa, col in [(45, '#1565C0'), (90, '#2E7D32'), (135, '#C62828'), (170, '#6A1B9A')]:
    booms = np.linspace(0, 45, 200)
    forces = [-drive_force(b, awa) for b in booms]
    opt = opt_boom[awa_range == awa][0] if awa in awa_range else \
          np.clip(np.polyval(boom_coeffs, awa/180), 0, 45)
    ax.plot(booms, forces, color=col, lw=1.8, label=f'AWA={awa}°')
    ax.axvline(opt, color=col, ls=':', lw=1)
ax.set_xlabel('Boom Angle (°)'); ax.set_ylabel('Drive Force (norm.)')
ax.set_title('C.  Drive Force vs Boom at Key AWAs\n(dotted = optimal)')
ax.legend(fontsize=8); ax.grid(True, ls=':', alpha=0.4)

# Panel D: Empirical scatter — actual boom used vs poly prediction
ax = axes[1, 1]
sc = ax.scatter(emp['awa_abs'], emp['boom_angle'],
                c=emp['surge_velocity'], cmap='RdYlGn',
                s=12, alpha=0.5, label='Mission data')
ax.plot(awa_fine, np.clip(np.polyval(boom_coeffs, awa_fine / 180.0), 0, 45),
        '-', color='#1565C0', lw=2.5, label='Poly optimal')
ax.plot(awa_fine, fuzzy_boom, '--', color='#F57F17', lw=1.5, label='Fuzzy (v4)')
plt.colorbar(sc, ax=ax, label='Surge velocity (m/s)')
ax.set_xlabel('|AWA| sensor (°)'); ax.set_ylabel('Boom Angle Used (°)')
ax.set_title('D.  Empirical Data vs Poly/Fuzzy Prediction\n(colour = surge velocity)')
ax.legend(fontsize=8); ax.grid(True, ls=':', alpha=0.4)
ax.set_xlim(0, 180); ax.set_ylim(-2, 98)

plt.tight_layout()
out = os.path.join(OUT_DIR, "poly_sail_analysis.pdf")
plt.savefig(out, bbox_inches='tight')
plt.savefig(out.replace('.pdf','.png'), bbox_inches='tight', dpi=150)
print(f"Saved: {out}")

# ── 7. Save coefficients ───────────────────────────────────────────────────────
np.save(os.path.join(OUT_DIR, "poly_sail_coeffs.npy"), boom_coeffs)
print(f"Boom polynomial coefficients (deg {boom_deg_poly}): {boom_coeffs}")

# Quick sanity check
print("\nSanity check poly_sail_control() [sensor convention: 0°=tailwind]:")
for s_awa in [0, 45, 90, 135, 180]:
    print(f"  sensor AWA={s_awa:3d}° → aero {180-s_awa:3d}° → boom={poly_sail_control(s_awa):.1f}°")
