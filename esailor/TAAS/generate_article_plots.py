"""
Publication-quality figure generator for the sailboat navigation comparison paper.
Generates 6 figures suitable for IEEE/Elsevier submission.
"""

import os
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import FancyArrowPatch
from matplotlib.lines import Line2D
import matplotlib.ticker as ticker
import warnings
warnings.filterwarnings("ignore")

# ---------------------------------------------------------------------------
# Style — publication-ready
# ---------------------------------------------------------------------------
matplotlib.rcParams.update({
    "font.family":        "serif",
    "font.serif":         ["Times New Roman", "DejaVu Serif"],
    "font.size":          10,
    "axes.titlesize":     11,
    "axes.labelsize":     10,
    "xtick.labelsize":    9,
    "ytick.labelsize":    9,
    "legend.fontsize":    9,
    "figure.dpi":         150,
    "axes.linewidth":     0.8,
    "grid.linewidth":     0.4,
    "grid.alpha":         0.4,
    "lines.linewidth":    1.6,
    "axes.spines.top":    False,
    "axes.spines.right":  False,
})

# ---------------------------------------------------------------------------
# Paths & constants
# ---------------------------------------------------------------------------
SCRIPT_DIR  = os.path.dirname(os.path.abspath(__file__))
OFICIAL_DIR = os.path.join(os.path.dirname(SCRIPT_DIR), "OFICIAL", "TAAS")
OUT_DIR     = SCRIPT_DIR

OBSTACLE_POSITIONS = [(20,0),(25,10),(20,2),(30,-5),(20,-2),(20,-5),(20,-7),(20,-10)]
WAYPOINT = (100, 0)

COLORS  = {"HR-C": "#e74c3c", "A*+PID": "#2980b9", "ACO+PID": "#27ae60"}
STYLES  = {"HR-C": "-",       "A*+PID": "--",       "ACO+PID": "-."}
MARKERS = {"HR-C": "o",       "A*+PID": "s",        "ACO+PID": "^"}

# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------
def load_csv(fname):
    path = os.path.join(OFICIAL_DIR, fname)
    df = pd.read_csv(path)
    df["step"] = range(len(df))
    return df

hrc   = load_csv("trajectory_data_wind_9knots_ang180_PPO_APF_obstacles.csv")
astar = load_csv("trajectory_data_wind_4.63knots_ang180_Astar_PID.csv")
aco   = load_csv("trajectory_data_wind_4.63knots_ang180_ACO_PID_obstacles.csv")

# Normalise column names (A*+PID uses different distance column)
for df in [hrc, astar, aco]:
    if "distance_to_waypoint" not in df.columns and "waypoint_distance" in df.columns:
        df.rename(columns={"waypoint_distance": "distance_to_waypoint"}, inplace=True)

datasets = {"HR-C": hrc, "A*+PID": astar, "ACO+PID": aco}

# ---------------------------------------------------------------------------
# Helper: draw obstacles
# ---------------------------------------------------------------------------
def draw_obstacles(ax, size=1.5, alpha=0.75, zorder=3):
    for i, (ox, oy) in enumerate(OBSTACLE_POSITIONS):
        rect = plt.Rectangle(
            (ox - size/2, oy - size/2), size, size,
            facecolor="#95a5a6", edgecolor="#7f8c8d",
            linewidth=0.6, alpha=alpha, zorder=zorder,
            label="Obstacle" if i == 0 else "")
        ax.add_patch(rect)

def wind_arrow(ax, x=5, y=38, length=12):
    ax.annotate("", xy=(x + length, y), xytext=(x, y),
                arrowprops=dict(arrowstyle="-|>", color="#555555",
                                lw=1.0, mutation_scale=10))
    ax.text(x + length/2, y + 3, "Wind", ha="center", va="bottom",
            fontsize=8, color="#555555", style="italic")

# ===========================================================================
# FIGURE 1 — Trajectory comparison (two-column, single-row)
# ===========================================================================
def fig_trajectories():
    fig, ax = plt.subplots(figsize=(7.0, 3.8))

    draw_obstacles(ax)
    wind_arrow(ax, x=2, y=50)

    for name, df in datasets.items():
        ax.plot(df["x_position"], df["y_position"],
                color=COLORS[name], linestyle=STYLES[name],
                linewidth=1.8, label=name, zorder=5)
        # Mark start
        ax.scatter(df["x_position"].iloc[0], df["y_position"].iloc[0],
                   color=COLORS[name], s=40, marker="o", zorder=6)

    # Waypoint
    ax.scatter(*WAYPOINT, s=180, color="#f39c12", marker="*",
               zorder=7, label="Waypoint")
    ax.scatter(0, 0, s=60, color="black", marker="o", zorder=7, label="Start")

    # Straight-line reference
    ax.plot([0, WAYPOINT[0]], [0, WAYPOINT[1]], color="grey",
            linewidth=0.7, linestyle=":", alpha=0.6, label="Straight-line ref.")

    ax.set_xlim(-8, 128)
    ax.set_ylim(-58, 58)
    ax.set_xlabel("X position (m)")
    ax.set_ylabel("Y position (m)")
    ax.set_title("Trajectory Comparison — All Methods (9 kn Tailwind, With Obstacles)")
    ax.legend(loc="upper right", framealpha=0.9, edgecolor="#cccccc", ncol=1)
    ax.set_aspect("equal", adjustable="datalim")
    ax.grid(True, linestyle="--")

    fig.tight_layout()
    return fig

# ===========================================================================
# FIGURE 2 — Distance to waypoint over steps
# ===========================================================================
def fig_distance_convergence():
    fig, ax = plt.subplots(figsize=(5.5, 3.4))

    for name, df in datasets.items():
        steps = df["step"].values
        dist  = df["distance_to_waypoint"].values
        ax.plot(steps, dist, color=COLORS[name], linestyle=STYLES[name],
                linewidth=1.8, label=name)

    ax.axhline(5, color="#e67e22", linewidth=0.9, linestyle=":",
               label="Success threshold (5 m)")
    ax.set_xlabel("Step")
    ax.set_ylabel("Distance to waypoint (m)")
    ax.set_title("Convergence to Waypoint")
    ax.set_xlim(left=0)
    ax.set_ylim(bottom=0)
    ax.legend(framealpha=0.9, edgecolor="#cccccc")
    ax.grid(True, linestyle="--")
    fig.tight_layout()
    return fig

# ===========================================================================
# FIGURE 3 — Speed profiles over steps
# ===========================================================================
def fig_speed_profiles():
    fig, axes = plt.subplots(1, 2, figsize=(8.0, 3.4), sharey=False)

    # Left: surge velocity
    ax = axes[0]
    for name, df in datasets.items():
        ax.plot(df["step"], df["surge_velocity"],
                color=COLORS[name], linestyle=STYLES[name],
                linewidth=1.4, label=name, alpha=0.9)
    ax.set_xlabel("Step")
    ax.set_ylabel("Surge velocity (m/s)")
    ax.set_title("Speed over Time")
    ax.set_xlim(left=0)
    ax.legend(framealpha=0.9, edgecolor="#cccccc")
    ax.grid(True, linestyle="--")

    # Right: cumulative distance
    ax2 = axes[1]
    for name, df in datasets.items():
        dx   = df["x_position"].diff().fillna(0)
        dy   = df["y_position"].diff().fillna(0)
        cum  = np.sqrt(dx**2 + dy**2).cumsum()
        ax2.plot(df["step"], cum, color=COLORS[name], linestyle=STYLES[name],
                 linewidth=1.4, label=name, alpha=0.9)
    ax2.set_xlabel("Step")
    ax2.set_ylabel("Cumulative distance traveled (m)")
    ax2.set_title("Path Length over Time")
    ax2.set_xlim(left=0)
    ax2.legend(framealpha=0.9, edgecolor="#cccccc")
    ax2.grid(True, linestyle="--")

    fig.tight_layout()
    return fig

# ===========================================================================
# FIGURE 4 — Control effort (boom & rudder distributions)
# ===========================================================================
def fig_control_distributions():
    fig, axes = plt.subplots(1, 2, figsize=(8.0, 3.8))
    names = list(datasets.keys())
    palette = [COLORS[n] for n in names]

    # Boom angle violin
    ax = axes[0]
    boom_data = [np.abs(datasets[n]["boom_angle"].values) for n in names]
    parts = ax.violinplot(boom_data, positions=range(len(names)),
                          showmedians=True, showextrema=True)
    for pc, col in zip(parts["bodies"], palette):
        pc.set_facecolor(col)
        pc.set_alpha(0.65)
    parts["cmedians"].set_color("black")
    parts["cmedians"].set_linewidth(1.2)
    for key in ("cbars", "cmins", "cmaxes"):
        parts[key].set_color("#555555")
        parts[key].set_linewidth(0.8)
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names)
    ax.set_ylabel("|Boom angle| (°)")
    ax.set_title("Sail Control Distribution")
    ax.grid(True, axis="y", linestyle="--")

    # Rudder angle violin
    ax2 = axes[1]
    rudder_data = [np.abs(datasets[n]["rudder_angle"].values) for n in names]
    parts2 = ax2.violinplot(rudder_data, positions=range(len(names)),
                            showmedians=True, showextrema=True)
    for pc, col in zip(parts2["bodies"], palette):
        pc.set_facecolor(col)
        pc.set_alpha(0.65)
    parts2["cmedians"].set_color("black")
    parts2["cmedians"].set_linewidth(1.2)
    for key in ("cbars", "cmins", "cmaxes"):
        parts2[key].set_color("#555555")
        parts2[key].set_linewidth(0.8)
    ax2.set_xticks(range(len(names)))
    ax2.set_xticklabels(names)
    ax2.set_ylabel("|Rudder angle| (°)")
    ax2.set_title("Steering Effort Distribution")
    ax2.grid(True, axis="y", linestyle="--")

    fig.tight_layout()
    return fig

# ===========================================================================
# FIGURE 5 — Obstacle clearance over steps
# ===========================================================================
def fig_obstacle_clearance():
    fig, ax = plt.subplots(figsize=(5.5, 3.4))

    for name, df in datasets.items():
        ax.plot(df["step"], df["obstacle_distance"],
                color=COLORS[name], linestyle=STYLES[name],
                linewidth=1.4, label=name, alpha=0.9)

    ax.axhline(2.0, color="#c0392b", linewidth=0.9, linestyle=":",
               label="Danger zone (2 m)")
    ax.axhline(5.0, color="#e67e22", linewidth=0.9, linestyle="--",
               label="Caution zone (5 m)")
    ax.set_xlabel("Step")
    ax.set_ylabel("Distance to nearest obstacle (m)")
    ax.set_title("Obstacle Clearance During Navigation")
    ax.set_xlim(left=0)
    ax.set_ylim(bottom=0)
    ax.legend(loc="upper right", framealpha=0.9, edgecolor="#cccccc")
    ax.grid(True, linestyle="--")
    fig.tight_layout()
    fig.subplots_adjust(bottom=0.25)
    return fig

# ===========================================================================
# FIGURE 6 — Radar / spider chart (multi-metric)
# ===========================================================================
def fig_radar():
    criteria = [
        "Steps\n(fewer = better)",
        "Mean speed\n(m/s)",
        "Min. obstacle\nclearance (m)",
        "Sail use\n(boom °)",
        "Path\nefficiency",
    ]
    N = len(criteria)

    # Raw metrics per method (will be normalised 0→1, higher = better)
    raw = {
        "HR-C":    [52,  1.34, 0.26, 24.1, 100.0 / 137.0],
        "A*+PID":  [45,  1.20, 0.26, 90.0, 100.0 / 107.0],
        "ACO+PID": [62,  1.21, 0.26, 48.3, 100.0 / 149.0],
    }
    # Normalise each criterion across methods (0→1, higher = better)
    keys = list(raw.keys())
    arr  = np.array([raw[k] for k in keys], dtype=float)

    # Steps: fewer is better → invert
    arr[:, 0] = arr[:, 0].max() - arr[:, 0]

    # Normalise each column to [0, 1]
    col_min = arr.min(axis=0)
    col_max = arr.max(axis=0)
    col_rng = col_max - col_min
    col_rng[col_rng == 0] = 1
    norm = (arr - col_min) / col_rng

    # Angles
    angles = np.linspace(0, 2 * np.pi, N, endpoint=False).tolist()
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(5.0, 4.8), subplot_kw={"polar": True})

    for i, name in enumerate(keys):
        vals = norm[i].tolist() + norm[i][:1].tolist()
        ax.plot(angles, vals, color=COLORS[name], linestyle=STYLES[name],
                linewidth=1.6, label=name)
        ax.fill(angles, vals, color=COLORS[name], alpha=0.10)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(criteria, size=8.5)
    ax.set_yticks([0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels(["0.25", "0.50", "0.75", "1.00"], size=7)
    ax.set_ylim(0, 1)
    ax.set_title("Multi-Criteria Performance Radar\n(normalised, higher = better)",
                 pad=18, fontsize=10)
    ax.legend(loc="upper right", bbox_to_anchor=(1.35, 1.15),
              framealpha=0.9, edgecolor="#cccccc")
    ax.grid(True, linewidth=0.5)

    fig.tight_layout()
    return fig

# ===========================================================================
# FIGURE 7 — Apparent wind angle histograms (3-panel)
# ===========================================================================
def fig_wind_angle_hist():
    fig, axes = plt.subplots(1, 3, figsize=(9.0, 3.2), sharey=True)

    bins = np.linspace(0, 360, 37)
    for ax, (name, df) in zip(axes, datasets.items()):
        angles = df["apparent_wind_angle"].values % 360
        ax.hist(angles, bins=bins, color=COLORS[name], alpha=0.80,
                edgecolor="white", linewidth=0.4)
        ax.axvline(90,  color="#e67e22", linewidth=0.9, linestyle="--", label="90°")
        ax.axvline(180, color="#c0392b", linewidth=0.9, linestyle=":",  label="180°")
        ax.set_title(name)
        ax.set_xlabel("Apparent wind angle (°)")
        ax.set_xlim(0, 360)
        ax.set_xticks([0, 90, 180, 270, 360])
        ax.grid(True, axis="y", linestyle="--")
        if ax == axes[0]:
            ax.set_ylabel("Frequency (steps)")

    # shared legend
    axes[-1].legend(framealpha=0.9, edgecolor="#cccccc", loc="upper right")
    fig.suptitle("Apparent Wind Angle Distribution per Method", fontsize=11, y=1.01)
    fig.tight_layout()
    return fig

# ===========================================================================
# FIGURE 8 — Summary bar chart (6 metrics, grouped)
# ===========================================================================
def fig_summary_bars():
    metrics = {
        "Steps to\nwaypoint":       {"HR-C": 52,   "A*+PID": 45,   "ACO+PID": 62},
        "Mean speed\n(m/s)":        {"HR-C": 1.34, "A*+PID": 1.20, "ACO+PID": 1.21},
        "Path length\n(m)":         {"HR-C": 137,  "A*+PID": 107,  "ACO+PID": 149},
        "Min. obstacle\ndist. (m)": {"HR-C": 0.26, "A*+PID": 0.26, "ACO+PID": 0.26},
        "Mean boom\nangle (°)":     {"HR-C": 24.1, "A*+PID": 90.0, "ACO+PID": 48.3},
        "Mean rudder\nangle (°)":   {"HR-C": 46.0, "A*+PID": 8.6,  "ACO+PID": 31.0},
    }

    n_metrics = len(metrics)
    n_methods = 3
    x = np.arange(n_metrics)
    width = 0.26
    names = ["HR-C", "A*+PID", "ACO+PID"]
    offsets = [-width, 0, width]

    fig, ax = plt.subplots(figsize=(10.0, 4.0))

    for name, offset in zip(names, offsets):
        vals = [metrics[m][name] for m in metrics]
        bars = ax.bar(x + offset, vals, width * 0.92,
                      color=COLORS[name], alpha=0.85,
                      edgecolor="white", linewidth=0.5, label=name)
        for bar, val in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2,
                    bar.get_height() + ax.get_ylim()[1] * 0.005,
                    f"{val:.1f}", ha="center", va="bottom", fontsize=7.5)

    ax.set_xticks(x)
    ax.set_xticklabels(list(metrics.keys()))
    ax.set_ylabel("Value")
    ax.set_title("Quantitative Comparison — Key Performance Metrics")
    ax.legend(framealpha=0.9, edgecolor="#cccccc")
    ax.grid(True, axis="y", linestyle="--")
    fig.tight_layout()
    return fig

# ===========================================================================
# Save all figures
# ===========================================================================
figures = {
    "fig1_trajectories":        fig_trajectories,
    "fig2_convergence":         fig_distance_convergence,
    "fig3_speed_profiles":      fig_speed_profiles,
    "fig4_control_effort":      fig_control_distributions,
    "fig5_obstacle_clearance":  fig_obstacle_clearance,
    "fig6_radar":               fig_radar,
    "fig7_wind_angle_hist":     fig_wind_angle_hist,
    "fig8_summary_bars":        fig_summary_bars,
}

print("Generating publication-quality figures...\n")
for name, fn in figures.items():
    fig = fn()
    pdf_path = os.path.join(OUT_DIR, f"{name}.pdf")
    png_path = os.path.join(OUT_DIR, f"{name}.png")
    with PdfPages(pdf_path) as pdf:
        pdf.savefig(fig, bbox_inches="tight")
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {name}.pdf / .png")

print(f"\nAll figures saved to:\n  {OUT_DIR}")
