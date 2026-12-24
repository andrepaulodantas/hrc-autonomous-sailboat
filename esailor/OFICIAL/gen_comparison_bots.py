#!/usr/bin/env python3
"""
gen_comparison_bots.py — Comparação A*(RP)+PID vs ACO+PID vs HR-C com Bots Dinâmicos.

Lê os CSVs gerados pelos scripts v4 em OFICIAL/TAAS e salva os plots
em uma pasta nova (com timestamp) em esailor/TAAS/ — sem sobrepor nenhum
arquivo existente.

Uso:
  python src/esailor/OFICIAL/gen_comparison_bots.py
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import Circle
from datetime import datetime

# ── Caminhos ──────────────────────────────────────────────────────────────────
HERE     = os.path.dirname(os.path.abspath(__file__))
TAAS_SRC = os.path.join(HERE, "TAAS")           # onde os CSVs estão
TAAS_OUT = os.path.join(HERE, "..", "TAAS")     # esailor/TAAS/

TS       = datetime.now().strftime("%Y%m%d_%H%M%S")
OUT_DIR  = os.path.join(TAAS_OUT, f"bots_comparison_{TS}")
os.makedirs(OUT_DIR, exist_ok=True)
print(f"[compare] Output → {OUT_DIR}")

# ── Algoritmos ────────────────────────────────────────────────────────────────
ALGOS = [
    dict(
        label  = "A*(RP)+PID",
        csv    = os.path.join(TAAS_SRC, "trajectory_data_wind_4.63knots_ang180_AstarRP_PID_bots.csv"),
        color  = "#1565C0",
        ls     = "-",
        xcol   = "x_position",
        ycol   = "y_position",
        dcol   = "distance_to_waypoint",
        ctag   = "AstarRP_PID",
    ),
    dict(
        label  = "ACO+PID",
        csv    = os.path.join(TAAS_SRC, "trajectory_data_wind_4.63knots_ang180_ACO_PID_obstacles.csv"),
        color  = "#C62828",
        ls     = "--",
        xcol   = "x_position",
        ycol   = "y_position",
        dcol   = "distance_to_waypoint",
        ctag   = "ACO_PID",
    ),
    dict(
        label  = "HR-C",
        csv    = os.path.join(TAAS_SRC, "trajectory_data_wind_5knots_ang180_PPO_APF_Fuzzy_bots_obstacles.csv"),
        color  = "#2E7D32",
        ls     = (0,(5,2)),
        xcol   = "x_position",
        ycol   = "y_position",
        dcol   = "distance_to_waypoint",
        ctag   = "HRC",
    ),
]

# ── Ambiente ──────────────────────────────────────────────────────────────────
OBSTACLES = [
    (20,  0),(25, 10),(20,  2),
    (30, -5),(20, -2),(20, -5),(20, -7),(20,-10),
]
GOAL         = (100, 0)
SUCCESS_DIST = 8.0

# ── Carrega CSVs ──────────────────────────────────────────────────────────────
def _load(algo):
    if not os.path.exists(algo['csv']):
        print(f"  [AVISO] CSV não encontrado: {algo['csv']}")
        return None
    df = pd.read_csv(algo['csv'])
    return df

data = {}
for alg in ALGOS:
    df = _load(alg)
    if df is not None:
        data[alg['label']] = (alg, df)
        print(f"  [ok] {alg['label']}: {len(df)} steps, cols={list(df.columns[:5])}")

if not data:
    print("[compare] Nenhum CSV encontrado. Execute os scripts v4 primeiro.")
    raise SystemExit(1)

# ── Helpers ───────────────────────────────────────────────────────────────────
def _get_col(df, candidates, default=0.0):
    for c in candidates:
        if c in df.columns:
            return df[c].values
    return np.full(len(df), default)

def _bot_collisions(alg, df):
    """Retorna o número total de colisões com bots registrado no CSV."""
    if 'bot_collisions' in df.columns:
        return int(df['bot_collisions'].iloc[-1])
    # fallback: conta eventos
    if 'bot_collision_step' in df.columns:
        steps = df['bot_collision_step'].values
        return int(((steps[1:] == 1) & (steps[:-1] == 0)).sum())
    return 0

def _success(df, goal=GOAL, thresh=SUCCESS_DIST):
    xc = _get_col(df, ['x_position', 'X'])
    yc = _get_col(df, ['y_position', 'Y'])
    dist = float(np.sqrt((xc[-1]-goal[0])**2 + (yc[-1]-goal[1])**2))
    crossed = bool(np.any((xc >= 97.0) & (np.abs(yc - goal[1]) <= 12.0)))
    return dist <= thresh or crossed, dist

# ── Figura 1: Trajetórias sobrepostas ─────────────────────────────────────────
fig, ax = plt.subplots(figsize=(14, 8))
fig.suptitle("Dynamic Bots Scenario — 3-Algorithm Trajectory Comparison\n"
             "Same environment: 8 static obstacles + 6 dynamic bots (SDF physical)",
             fontsize=12, fontweight='bold')

# Obstáculos
for i, (ox, oy) in enumerate(OBSTACLES):
    ax.add_patch(Circle((ox, oy), 0.8, color='#424242', alpha=0.9, zorder=5))
    ax.add_patch(Circle((ox, oy), 3.0, color='#424242', alpha=0.08, zorder=4))

# Goal
ax.scatter(*GOAL, marker='*', s=400, color='gold', edgecolor='black', zorder=8, label="Goal WP (100,0)")

# Trajetórias + colisões
for label, (alg, df) in data.items():
    xc = _get_col(df, ['x_position', 'X'])
    yc = _get_col(df, ['y_position', 'Y'])
    ax.plot(xc, yc, color=alg['color'], lw=2.0, ls=alg['ls'],
            label=alg['label'], zorder=6, alpha=0.9)
    ax.plot(xc[0],  yc[0],  'o', color=alg['color'], ms=9, zorder=7)
    ax.plot(xc[-1], yc[-1], 's', color=alg['color'], ms=9, zorder=7)
    # Colisões com bots
    if 'bot_collision_step' in df.columns:
        coll = df[df['bot_collision_step'] == 1]
        if not coll.empty:
            xcc = _get_col(coll, ['x_position', 'X'])
            ycc = _get_col(coll, ['y_position', 'Y'])
            ax.scatter(xcc, ycc, marker='X', s=150, color=alg['color'],
                       edgecolor='black', linewidths=1.5, zorder=9)

legend_extra = [
    mpatches.Patch(color='#424242', alpha=0.85, label='Static obstacle'),
    plt.scatter([], [], marker='X', s=100, color='gray', label='Bot collision'),
    plt.scatter([], [], marker='o', s=60,  color='gray', edgecolor='k', label='Start'),
    plt.scatter([], [], marker='s', s=60,  color='gray', edgecolor='k', label='End'),
]
handles, labels_h = ax.get_legend_handles_labels()
ax.legend(handles=handles + legend_extra, fontsize=9, loc='upper left', framealpha=0.9)
ax.set_xlabel("X [m]", fontsize=11); ax.set_ylabel("Y [m]", fontsize=11)
ax.set_aspect('equal', adjustable='datalim'); ax.grid(True, alpha=0.3)
plt.tight_layout()
out1_pdf = os.path.join(OUT_DIR, "fig_bots_trajectories.pdf")
out1_png = os.path.join(OUT_DIR, "fig_bots_trajectories.png")
fig.savefig(out1_pdf, bbox_inches='tight'); fig.savefig(out1_png, dpi=180, bbox_inches='tight')
plt.close(fig)
print(f"  [ok] {out1_pdf}")

# ── Figura 2: Bar chart — colisões, steps, distância final ───────────────────
labels_bar  = [lbl for lbl in data]
colors_bar  = [data[l][0]['color'] for l in labels_bar]

n_coll_list = []
n_steps_list= []
dist_list   = []
success_list= []

for label in labels_bar:
    alg, df = data[label]
    nc  = _bot_collisions(alg, df)
    ns  = len(df)
    ok, dist = _success(df)
    n_coll_list.append(nc)
    n_steps_list.append(ns)
    dist_list.append(dist)
    success_list.append(ok)

fig2, axes2 = plt.subplots(1, 3, figsize=(14, 5))
fig2.suptitle("Dynamic Bots Scenario — Quantitative Comparison", fontsize=13, fontweight='bold')

def _bar(ax, vals, title, ylabel, lower_better=True, annot_fmt="{:.0f}"):
    bars = ax.bar(labels_bar, vals, color=colors_bar, edgecolor='black', lw=0.8)
    best = int(np.argmin(vals)) if lower_better else int(np.argmax(vals))
    bars[best].set_edgecolor('gold'); bars[best].set_linewidth(3.0)
    for b, v in zip(bars, vals):
        ax.text(b.get_x()+b.get_width()/2, b.get_height()*1.02,
                annot_fmt.format(v), ha='center', va='bottom', fontsize=10, fontweight='bold')
    ax.set_title(title, fontsize=11); ax.set_ylabel(ylabel)
    ax.grid(alpha=0.25, axis='y')
    plt.setp(ax.get_xticklabels(), rotation=15, ha='right', fontsize=9)

_bar(axes2[0], n_coll_list, "Bot Collisions\n(lower = better)", "# collisions")
_bar(axes2[1], n_steps_list, "Mission Steps\n(lower = faster)", "steps")
_bar(axes2[2], dist_list,   "Final Distance to Goal\n(lower = better)", "distance [m]")

# Adiciona SUCCESS/FAIL label em dist
for b, ok in zip(axes2[2].patches, success_list):
    axes2[2].text(b.get_x()+b.get_width()/2, 2,
                  "✓" if ok else "✗",
                  ha='center', fontsize=14,
                  color='green' if ok else 'red', fontweight='bold')
axes2[2].axhline(SUCCESS_DIST, color='green', ls='--', lw=1.2, alpha=0.7,
                 label=f"Success threshold ({SUCCESS_DIST}m)")
axes2[2].legend(fontsize=8)

plt.tight_layout()
out2_pdf = os.path.join(OUT_DIR, "fig_bots_bars.pdf")
out2_png = os.path.join(OUT_DIR, "fig_bots_bars.png")
fig2.savefig(out2_pdf, bbox_inches='tight'); fig2.savefig(out2_png, dpi=180, bbox_inches='tight')
plt.close(fig2)
print(f"  [ok] {out2_pdf}")

# ── Figura 3: Distance-to-goal over time ─────────────────────────────────────
fig3, ax3 = plt.subplots(figsize=(12, 5))
fig3.suptitle("Dynamic Bots — Distance to Goal Over Time", fontsize=12, fontweight='bold')

for label, (alg, df) in data.items():
    dc = _get_col(df, ['distance_to_waypoint'])
    steps = np.arange(len(dc))
    ax3.plot(steps, dc, color=alg['color'], lw=1.8, ls=alg['ls'], label=alg['label'])
    # Marca colisões com bots
    if 'bot_collision_step' in df.columns:
        coll_steps = df.index[df['bot_collision_step'] == 1].tolist()
        if coll_steps:
            ax3.scatter(coll_steps, dc[coll_steps], marker='X', s=80,
                        color=alg['color'], edgecolor='black', linewidths=1.0, zorder=5)

ax3.axhline(SUCCESS_DIST, color='green', ls='--', lw=1.2, alpha=0.7,
            label=f"Success threshold ({SUCCESS_DIST}m)")
ax3.set_xlabel("Step", fontsize=11); ax3.set_ylabel("Distance to Goal [m]", fontsize=11)
ax3.legend(fontsize=9); ax3.grid(True, alpha=0.3)
plt.tight_layout()
out3_pdf = os.path.join(OUT_DIR, "fig_bots_distance.pdf")
out3_png = os.path.join(OUT_DIR, "fig_bots_distance.png")
fig3.savefig(out3_pdf, bbox_inches='tight'); fig3.savefig(out3_png, dpi=180, bbox_inches='tight')
plt.close(fig3)
print(f"  [ok] {out3_pdf}")

# ── Tabela CSV resumo ─────────────────────────────────────────────────────────
rows = []
for label, (alg, df) in data.items():
    ok, dist = _success(df)
    nc = _bot_collisions(alg, df)
    surge_col = _get_col(df, ['surge_velocity'], 0.0)
    rows.append({
        'Algorithm':        label,
        'Steps':            len(df),
        'Bot Collisions':   nc,
        'Final Dist (m)':   f"{dist:.1f}",
        'Surge avg (m/s)':  f"{surge_col.mean():.2f}",
        'Result':           '✓ GOAL' if ok else '✗ FAILED',
    })

summary = pd.DataFrame(rows)
csv_out = os.path.join(OUT_DIR, "comparison_bots_summary.csv")
summary.to_csv(csv_out, index=False)
print(f"  [ok] {csv_out}")
print("\n" + summary.to_string(index=False))

# ── Figura 4: Tabela visual ───────────────────────────────────────────────────
fig4, ax4 = plt.subplots(figsize=(12, max(2.5, len(rows)*0.9+1.5)))
ax4.axis('off')
tbl = ax4.table(cellText=summary.values, colLabels=summary.columns,
                loc='center', cellLoc='center')
tbl.auto_set_font_size(False); tbl.set_fontsize(11)
tbl.auto_set_column_width(list(range(len(summary.columns))))
col_coll = list(summary.columns).index('Bot Collisions')
col_res  = list(summary.columns).index('Result')
for r_idx, row in enumerate(rows):
    if row['Bot Collisions'] > 0:
        tbl[r_idx+1, col_coll].set_facecolor('#FFCDD2')
    if '✓' in row['Result']:
        tbl[r_idx+1, col_res].set_facecolor('#C8E6C9')
    else:
        tbl[r_idx+1, col_res].set_facecolor('#FFCDD2')
# Destaca melhor: menos colisões → menos steps → menor distância final
winners = [i for i,r in enumerate(rows) if '✓' in r['Result']]
if winners:
    best_i = min(winners, key=lambda i: (
        rows[i]['Bot Collisions'],
        n_steps_list[i],
        float(rows[i]['Final Dist (m)'])
    ))
    for c in range(len(summary.columns)):
        tbl[best_i+1, c].set_facecolor('#A5D6A7')
fig4.suptitle("Dynamic Bots Comparison — Summary Table  (green=winner, red=collision/fail)",
              fontsize=11, fontweight='bold')
out4_pdf = os.path.join(OUT_DIR, "fig_bots_table.pdf")
out4_png = os.path.join(OUT_DIR, "fig_bots_table.png")
fig4.savefig(out4_pdf, bbox_inches='tight'); fig4.savefig(out4_png, dpi=180, bbox_inches='tight')
plt.close(fig4)
print(f"  [ok] {out4_pdf}")

print(f"\n[compare] ✓ {len([out1_pdf,out2_pdf,out3_pdf,out4_pdf,csv_out])} arquivos salvos em:")
print(f"          {OUT_DIR}")
