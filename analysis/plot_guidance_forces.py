import os
"""
Regenerate force_visualization.pdf based on the actual simulation structure:
  - Start: (0, 0), Waypoint: (100, 0)
  - Obstacles: (20,0),(25,10),(20,2),(30,-5),(20,-2),(20,-5),(20,-7),(20,-10)
  - Wind: easterly tailwind (from +X toward -X), vector Point(-4.63, 0, 0)
  - Ocean current: uniform field, ~0.3 m/s at 45 deg
  - Boat snapshot position: (14, 4) — approaching obstacle cluster
  - APF params: K_att=15, K_rep=5, d0=1.5 m (as per appendix)
               w_rep=0.1 (as per eq in paper)
"""

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyArrowPatch
import matplotlib.patheffects as pe

# ── Scenario parameters ────────────────────────────────────────────────────
OBSTACLES = np.array([
    [20,  0], [25, 10], [20,  2], [30, -5],
    [20, -2], [20, -5], [20, -7], [20,-10],
])
WAYPOINT   = np.array([100.0, 0.0])
START      = np.array([0.0,   0.0])

# Boat snapshot: approaching the main obstacle cluster
BOAT = np.array([16.0, 5.0])

# APF parameters — D0 enlarged for conceptual illustration only
# (actual training value D0=1.5 m is documented in the Appendix)
K_ATT  = 15.0
K_REP  = 5.0
D0     = 8.0      # enlarged for visible repulsive arrow in this diagram
W_REP  = 0.1      # weight in net-force equation (as per paper eq.)

# Ocean current: 0.30 m/s at 45°
CURRENT_SPEED = 0.30
CURRENT_ANGLE = 45.0   # degrees
cx = CURRENT_SPEED * np.cos(np.deg2rad(CURRENT_ANGLE))
cy = CURRENT_SPEED * np.sin(np.deg2rad(CURRENT_ANGLE))
F_CURRENT = np.array([cx, cy])

# ── APF forces ─────────────────────────────────────────────────────────────
def attractive(pos, goal, k=K_ATT):
    diff = goal - pos
    mag  = np.linalg.norm(diff)
    if mag == 0:
        return np.zeros(2)
    return k * diff / mag          # unit-direction scaled by k

def repulsive(pos, obstacles, k=K_REP, d0=D0):
    total = np.zeros(2)
    for obs in obstacles:
        diff = pos - obs
        d    = np.linalg.norm(diff)
        if 0 < d <= d0:
            coeff = k * (1/d - 1/d0) / (d**3)
            total += coeff * diff
    return total

F_att = attractive(BOAT, WAYPOINT)
F_rep = repulsive(BOAT, OBSTACLES)
F_net = F_att + W_REP * F_rep + F_CURRENT

# Normalise for display (vectors are conceptual, not to scale)
def norm_vec(v, scale=4.0):
    mag = np.linalg.norm(v)
    if mag < 1e-9:
        return v
    return v / mag * scale

Fa_d  = norm_vec(F_att,    scale=6.0)
Fr_d  = norm_vec(F_rep,    scale=4.5)
Fc_d  = norm_vec(F_CURRENT,scale=3.5)
Fn_d  = norm_vec(F_net,    scale=7.0)

# ── Illustrative trajectory (hand-crafted arc around the obstacle cluster) ─
# Points: start → approach → arc above obstacles → resume → waypoint (cropped)
traj_x = np.array([0, 5, 10, 14, 18, 22, 26, 30, 38, 50])
traj_y = np.array([0, 1,  3,  4,  8, 10,  9,  5,  2,  0])

# ── Figure ─────────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(9, 7))

# Ocean current field (quiver grid)
gx = np.arange(-2, 52, 6)
gy = np.arange(-12, 16, 6)
GX, GY = np.meshgrid(gx, gy)
UU = np.full_like(GX, cx, dtype=float)
VV = np.full_like(GY, cy, dtype=float)
ax.quiver(GX, GY, UU, VV,
          color='#90CAF9', alpha=0.55, scale=6,
          width=0.003, headwidth=4, headlength=5,
          label='Ocean Current Field', zorder=1)

# Trajectory
ax.plot(traj_x, traj_y, '--', color='#757575', lw=1.8,
        label='Trajectory Path', zorder=2)

# Obstacles
ax.scatter(OBSTACLES[:,0], OBSTACLES[:,1],
           s=90, marker='s', color='#212121',
           label='Obstacles', zorder=5)

# Start & Waypoint (clipped to plot window — waypoint is at x=100, show arrow)
ax.scatter(*START, s=120, color='#E91E63', zorder=6, label='Initial Position')
ax.annotate('', xy=(51, 0), xytext=(46, 0),
            arrowprops=dict(arrowstyle='->', color='#F57F17', lw=2))
ax.text(51.5, 0.5, 'Goal\n(100, 0)', fontsize=8, color='#F57F17',
        va='bottom', fontweight='bold')

# Boat
ax.scatter(*BOAT, s=140, marker='^', color='#2E7D32', zorder=7, label='Sailboat')

# Force vectors
arrow_kw = dict(length_includes_head=True, head_width=0.6, head_length=0.4,
                lw=2.0, zorder=8)

ax.annotate('', xy=BOAT + Fa_d, xytext=BOAT,
            arrowprops=dict(arrowstyle='->', color='#1565C0', lw=2.5))
ax.annotate('', xy=BOAT + Fr_d, xytext=BOAT,
            arrowprops=dict(arrowstyle='->', color='#C62828', lw=2.5))
ax.annotate('', xy=BOAT + Fc_d, xytext=BOAT,
            arrowprops=dict(arrowstyle='->', color='#2E7D32', lw=2.5))
ax.annotate('', xy=BOAT + Fn_d, xytext=BOAT,
            arrowprops=dict(arrowstyle='->', color='#212121', lw=2.5))

# Wind annotation — tailwind coming from behind (+X direction)
ax.annotate('', xy=(6.5, 11.5), xytext=(1.0, 11.5),
            arrowprops=dict(arrowstyle='->', color='#795548', lw=2))
ax.text(0.0, 12.3, 'Wind 9 kn\n(tailwind)', fontsize=8, color='#795548',
        va='center', fontstyle='italic')

# Legend handles
handles = [
    mpatches.Patch(color='#1565C0', label=r'Attractive Force ($\mathbf{F}_{att}$)'),
    mpatches.Patch(color='#C62828', label=r'Repulsive Force ($0.1\!\times\!\mathbf{F}_{rep}$, scaled for illustration)'),
    mpatches.Patch(color='#2E7D32', label=r'Current Force ($\mathbf{F}_{cur}$)'),
    mpatches.Patch(color='#212121', label=r'Net Resultant Force ($\mathbf{F}_{net}$)'),
    plt.Line2D([0],[0], ls='--', color='#757575', label='Trajectory Path'),
    plt.Line2D([0],[0], ls='None', marker='^', color='#2E7D32',
               markersize=8, label='Sailboat'),
    plt.Line2D([0],[0], ls='None', marker='o', color='#E91E63',
               markersize=8, label='Initial Position $(0,0)$'),
    plt.Line2D([0],[0], ls='None', marker='s', color='#212121',
               markersize=8, label='Obstacles'),
    plt.Line2D([0],[0], ls='None', marker='>', color='#90CAF9',
               markersize=8, label='Ocean Current Field'),
]

ax.legend(handles=handles, loc='upper right', fontsize=8,
          framealpha=0.9, edgecolor='#BDBDBD')

ax.set_xlim(-3, 54)
ax.set_ylim(-13, 16)
ax.set_xlabel('X Position (m)', fontsize=11)
ax.set_ylabel('Y Position (m)', fontsize=11)
ax.set_title('HR-C Navigation Forces with Ocean Current\n'
             r'($\mathbf{F}_{net} = \mathbf{F}_{att} + 0.1\,\mathbf{F}_{rep} + \mathbf{F}_{cur}$)',
             fontsize=11)
ax.set_aspect('equal')
ax.grid(True, ls=':', alpha=0.4)

plt.tight_layout()

out_dir = os.path.join(os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")), "results", "analysis", "plot_guidance_forces")
os.makedirs(out_dir, exist_ok=True)
out = os.path.join(out_dir, "guidance_forces.pdf")
plt.savefig(out, bbox_inches='tight')
print(f'Saved: {out}')
