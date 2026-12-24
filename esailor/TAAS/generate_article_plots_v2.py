"""
generate_article_plots_v2.py — Paper 1 updated figures with A*(RP)+PID added.

Saves to TAAS/ with _v2 suffix — NO existing files are overwritten.
New files: fig1_trajectories_v2, fig2_convergence_v2, fig3_speed_profiles_v2,
           fig4_control_effort_v2, fig5_obstacle_clearance_v2, fig6_radar_v2,
           fig7_wind_angle_hist_v2, fig8_summary_bars_v2,
           fig_unknown_4way_v2, fig_unknown_4way_bars_v2
"""
import os, shutil
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.patches import Circle
from matplotlib.lines import Line2D
import warnings
warnings.filterwarnings("ignore")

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
    "pdf.fonttype":       42,
})

SCRIPT_DIR  = os.path.dirname(os.path.abspath(__file__))
OFICIAL_DIR = os.path.join(os.path.dirname(SCRIPT_DIR), "OFICIAL", "TAAS")
OUT_DIR     = SCRIPT_DIR

OBSTACLE_POSITIONS = [(20,0),(25,10),(20,2),(30,-5),(20,-2),(20,-5),(20,-7),(20,-10)]
WAYPOINT = (100, 0)
HIDDEN_OBS = (50, 0)

COLORS  = {"HR-C": "#e74c3c", "A*+PID": "#2980b9", "ACO+PID": "#27ae60",
           "A*(RP)+PID": "#00838F"}
STYLES  = {"HR-C": "-",       "A*+PID": "--",       "ACO+PID": "-.",
           "A*(RP)+PID": (0,(1,1))}
MARKERS = {"HR-C": "o",       "A*+PID": "s",        "ACO+PID": "^",
           "A*(RP)+PID": "D"}

# ── Data loading ─────────────────────────────────────────────────────────────
def load_csv(path):
    df = pd.read_csv(path)
    df["step"] = range(len(df))
    return df

hrc    = load_csv(os.path.join(OFICIAL_DIR, "trajectory_data_wind_9knots_ang180_PPO_APF_obstacles.csv"))
astar  = load_csv(os.path.join(OFICIAL_DIR, "trajectory_data_wind_4.63knots_ang180_Astar_PID.csv"))
aco    = load_csv(os.path.join(OFICIAL_DIR, "trajectory_data_wind_4.63knots_ang180_ACO_PID_obstacles.csv"))
astar_rp = load_csv(os.path.join(OFICIAL_DIR, "trajectory_data_wind_4.63knots_ang180_AstarRP_PID.csv"))

datasets = {"HR-C": hrc, "A*+PID": astar, "ACO+PID": aco, "A*(RP)+PID": astar_rp}

def _save(fig, name):
    pdf_path = os.path.join(OUT_DIR, f"{name}.pdf")
    png_path = os.path.join(OUT_DIR, f"{name}.png")
    with PdfPages(pdf_path) as pdf:
        pdf.savefig(fig, bbox_inches="tight")
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {name}.pdf / .png")

def draw_obstacles(ax, size=1.5, alpha=0.75, zorder=3):
    for i, (ox, oy) in enumerate(OBSTACLE_POSITIONS):
        ax.add_patch(plt.Rectangle(
            (ox-size/2, oy-size/2), size, size,
            facecolor="#95a5a6", edgecolor="#7f8c8d",
            lw=0.6, alpha=alpha, zorder=zorder,
            label="Obstacle" if i==0 else ""))

def wind_arrow(ax, x=5, y=38, length=12):
    ax.annotate("", xy=(x+length, y), xytext=(x, y),
                arrowprops=dict(arrowstyle="-|>", color="#555555",
                                lw=1.0, mutation_scale=10))
    ax.text(x+length/2, y+3, "Wind", ha="center", va="bottom",
            fontsize=8, color="#555555", style="italic")

# ===========================================================================
# FIG 1 — Trajectories (4 methods)
# ===========================================================================
def fig_trajectories():
    fig, ax = plt.subplots(figsize=(7.5, 3.8))
    draw_obstacles(ax)
    wind_arrow(ax, x=2, y=50)
    for name, df in datasets.items():
        ax.plot(df["x_position"], df["y_position"],
                color=COLORS[name], linestyle=STYLES[name],
                lw=1.8, label=name, zorder=5)
        ax.scatter(df["x_position"].iloc[0], df["y_position"].iloc[0],
                   color=COLORS[name], s=40, marker="o", zorder=6)
    ax.scatter(*WAYPOINT, s=180, color="#f39c12", marker="*", zorder=7, label="Waypoint")
    ax.scatter(0, 0, s=60, color="black", marker="o", zorder=7, label="Start")
    ax.plot([0, WAYPOINT[0]], [0, WAYPOINT[1]], color="grey",
            lw=0.7, ls=":", alpha=0.6, label="Straight-line ref.")
    ax.set_xlim(-8, 128); ax.set_ylim(-58, 58)
    ax.set_xlabel("X position (m)"); ax.set_ylabel("Y position (m)")
    ax.set_title("Trajectory Comparison — 4 Methods (With Obstacles)")
    ax.legend(loc="upper right", framealpha=0.9, edgecolor="#cccccc", ncol=2)
    ax.set_aspect("equal", adjustable="datalim")
    ax.grid(True, linestyle="--")
    fig.tight_layout()
    return fig

# ===========================================================================
# FIG 2 — Convergence to waypoint
# ===========================================================================
def fig_convergence():
    fig, ax = plt.subplots(figsize=(5.5, 3.4))
    for name, df in datasets.items():
        ax.plot(df["step"], df["distance_to_waypoint"],
                color=COLORS[name], linestyle=STYLES[name], lw=1.8, label=name)
    ax.axhline(5, color="#e67e22", lw=0.9, ls=":", label="Success threshold (5 m)")
    ax.set_xlabel("Step"); ax.set_ylabel("Distance to waypoint (m)")
    ax.set_title("Convergence to Waypoint")
    ax.set_xlim(left=0); ax.set_ylim(bottom=0)
    ax.legend(framealpha=0.9, edgecolor="#cccccc")
    ax.grid(True, linestyle="--")
    fig.tight_layout()
    return fig

# ===========================================================================
# FIG 3 — Speed profiles
# ===========================================================================
def fig_speed_profiles():
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.4), sharey=False)
    for name, df in datasets.items():
        axes[0].plot(df["step"], df["surge_velocity"],
                     color=COLORS[name], ls=STYLES[name], lw=1.4, label=name, alpha=0.9)
        dx   = df["x_position"].diff().fillna(0)
        dy   = df["y_position"].diff().fillna(0)
        cum  = np.sqrt(dx**2 + dy**2).cumsum()
        axes[1].plot(df["step"], cum,
                     color=COLORS[name], ls=STYLES[name], lw=1.4, label=name, alpha=0.9)
    for ax, title, ylabel in zip(axes,
                                 ["Speed over Time", "Path Length over Time"],
                                 ["Surge velocity (m/s)", "Cumulative distance (m)"]):
        ax.set_xlabel("Step"); ax.set_ylabel(ylabel); ax.set_title(title)
        ax.set_xlim(left=0)
        ax.legend(framealpha=0.9, edgecolor="#cccccc")
        ax.grid(True, linestyle="--")
    fig.tight_layout()
    return fig

# ===========================================================================
# FIG 4 — Control effort (violin)
# ===========================================================================
def fig_control_distributions():
    names   = list(datasets.keys())
    palette = [COLORS[n] for n in names]
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.8))
    for ax, col_key, title, ylabel in [
        (axes[0], "boom_angle",   "Sail Control Distribution",   "|Boom angle| (deg)"),
        (axes[1], "rudder_angle", "Steering Effort Distribution", "|Rudder angle| (deg)")
    ]:
        data  = [np.abs(datasets[n][col_key].values) for n in names]
        parts = ax.violinplot(data, positions=range(len(names)),
                              showmedians=True, showextrema=True)
        for pc, col in zip(parts["bodies"], palette):
            pc.set_facecolor(col); pc.set_alpha(0.65)
        parts["cmedians"].set_color("black"); parts["cmedians"].set_linewidth(1.2)
        for k in ("cbars","cmins","cmaxes"):
            parts[k].set_color("#555"); parts[k].set_linewidth(0.8)
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels(names, fontsize=8.5)
        ax.set_ylabel(ylabel); ax.set_title(title)
        ax.grid(True, axis="y", linestyle="--")
    fig.tight_layout()
    return fig

# ===========================================================================
# FIG 5 — Obstacle clearance
# ===========================================================================
def fig_obstacle_clearance():
    fig, ax = plt.subplots(figsize=(5.5, 3.4))
    for name, df in datasets.items():
        ax.plot(df["step"], df["obstacle_distance"],
                color=COLORS[name], ls=STYLES[name], lw=1.4, label=name, alpha=0.9)
    ax.axhline(2.0, color="#c0392b", lw=0.9, ls=":", label="Danger zone (2 m)")
    ax.axhline(5.0, color="#e67e22", lw=0.9, ls="--", label="Caution zone (5 m)")
    ax.set_xlabel("Step"); ax.set_ylabel("Distance to nearest obstacle (m)")
    ax.set_title("Obstacle Clearance During Navigation")
    ax.set_xlim(left=0); ax.set_ylim(bottom=0)
    ax.legend(loc="upper right", framealpha=0.9, edgecolor="#cccccc")
    ax.grid(True, linestyle="--")
    fig.tight_layout()
    return fig

# ===========================================================================
# FIG 6 — Radar (4 methods, raw values from data)
# ===========================================================================
def fig_radar():
    criteria = ["Steps\n(fewer)", "Mean speed\n(m/s)",
                "Min. obstacle\ndist (m)", "Boom angle\n(deg — lower)",
                "Path\nefficiency"]
    N = len(criteria)

    def _metrics(df):
        dx  = df["x_position"].diff().fillna(0)
        dy  = df["y_position"].diff().fillna(0)
        pth = np.sqrt(dx**2+dy**2).sum()
        eff = 100.0 / pth if pth > 0 else 0
        return [len(df),
                df["surge_velocity"].mean(),
                df["obstacle_distance"].min(),
                df["boom_angle"].abs().mean(),
                eff]

    raw  = {n: _metrics(df) for n, df in datasets.items()}
    keys = list(raw.keys())
    arr  = np.array([raw[k] for k in keys], dtype=float)

    # Steps, boom: lower is better → invert before normalise
    arr[:, 0] = arr[:, 0].max() - arr[:, 0]
    arr[:, 3] = arr[:, 3].max() - arr[:, 3]

    col_min = arr.min(axis=0); col_max = arr.max(axis=0)
    col_rng = col_max - col_min; col_rng[col_rng==0] = 1
    norm = (arr - col_min) / col_rng

    angles = np.linspace(0, 2*np.pi, N, endpoint=False).tolist()
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(5.5, 5.0), subplot_kw={"polar": True})
    for i, name in enumerate(keys):
        vals = norm[i].tolist() + norm[i][:1].tolist()
        ax.plot(angles, vals, color=COLORS[name], ls=STYLES[name], lw=1.6, label=name)
        ax.fill(angles, vals, color=COLORS[name], alpha=0.10)
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(criteria, size=8)
    ax.set_yticks([0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels(["0.25","0.50","0.75","1.00"], size=7)
    ax.set_ylim(0, 1)
    ax.set_title("Multi-Criteria Performance Radar\n(normalised, higher = better)", pad=20, fontsize=10)
    ax.legend(loc="upper right", bbox_to_anchor=(1.45, 1.15),
              framealpha=0.9, edgecolor="#cccccc")
    ax.grid(True, lw=0.5)
    fig.tight_layout()
    return fig

# ===========================================================================
# FIG 7 — Wind angle histograms (4 panels)
# ===========================================================================
def fig_wind_angle_hist():
    fig, axes = plt.subplots(1, 4, figsize=(13.0, 3.2), sharey=True)
    bins = np.linspace(0, 360, 37)
    for ax, (name, df) in zip(axes, datasets.items()):
        angles = df["apparent_wind_angle"].values % 360
        ax.hist(angles, bins=bins, color=COLORS[name], alpha=0.80,
                edgecolor="white", lw=0.4)
        ax.axvline(90,  color="#e67e22", lw=0.9, ls="--")
        ax.axvline(180, color="#c0392b", lw=0.9, ls=":")
        ax.set_title(name); ax.set_xlabel("Apparent wind angle (deg)")
        ax.set_xlim(0, 360); ax.set_xticks([0,90,180,270,360])
        ax.grid(True, axis="y", linestyle="--")
    axes[0].set_ylabel("Frequency (steps)")
    fig.suptitle("Apparent Wind Angle Distribution per Method", fontsize=11, y=1.01)
    fig.tight_layout()
    return fig

# ===========================================================================
# FIG 8 — Summary bars (6 metrics, 4 methods)
# ===========================================================================
def fig_summary_bars():
    def _m(df):
        dx = df["x_position"].diff().fillna(0)
        dy = df["y_position"].diff().fillna(0)
        pth = np.sqrt(dx**2+dy**2).sum()
        return {
            "Steps to\nwaypoint":       len(df),
            "Mean speed\n(m/s)":        round(df["surge_velocity"].mean(), 2),
            "Path length\n(m)":         round(pth, 1),
            "Min. obstacle\ndist. (m)": round(df["obstacle_distance"].min(), 2),
            "Mean boom\nangle (deg)":   round(df["boom_angle"].abs().mean(), 1),
            "Mean rudder\nangle (deg)": round(df["rudder_angle"].abs().mean(), 1),
        }

    names   = list(datasets.keys())
    metrics = list(_m(hrc).keys())
    data_m  = {n: _m(datasets[n]) for n in names}
    n_metrics = len(metrics)
    width   = 0.20
    x       = np.arange(n_metrics)
    offsets = np.linspace(-1.5*width, 1.5*width, 4)

    fig, ax = plt.subplots(figsize=(12, 4.2))
    for i, name in enumerate(names):
        vals = [data_m[name][m] for m in metrics]
        bars = ax.bar(x + offsets[i], vals, width, color=COLORS[name],
                      label=name, alpha=0.88, edgecolor="white", lw=0.5)
        for b, v in zip(bars, vals):
            ax.text(b.get_x()+b.get_width()/2, b.get_height()+0.5,
                    f"{v}", ha="center", va="bottom", fontsize=7.5)

    ax.set_xticks(x); ax.set_xticklabels(metrics, fontsize=9)
    ax.set_ylabel("Value"); ax.set_title("Summary Performance Metrics — All Methods")
    ax.legend(loc="upper right", framealpha=0.9, edgecolor="#cccccc")
    ax.grid(True, axis="y", linestyle="--")
    fig.tight_layout()
    return fig

# ===========================================================================
# FIG 9 — Unknown obstacle 4-way trajectories
# ===========================================================================
def fig_unknown_4way():
    uo_astar = load_csv(os.path.join(OFICIAL_DIR,
        "trajectory_data_wind_4.63knots_ang180_Astar_PID_unknown_obs.csv"))
    uo_aco   = load_csv(os.path.join(OFICIAL_DIR,
        "trajectory_data_wind_4.63knots_ang180_ACO_PID_unknown_obs.csv"))
    uo_hrc   = load_csv(os.path.join(OFICIAL_DIR,
        "trajectory_data_wind_9knots_ang180_PPO_APF_unknown_obs.csv"))
    uo_rp    = load_csv(os.path.join(OFICIAL_DIR,
        "trajectory_data_wind_4.63knots_ang180_AstarRP_PID_unknown_obs.csv"))
    # A*(RP) unknown obs uses 'x','y','dist_goal' columns
    if "x" in uo_rp.columns:
        uo_rp.rename(columns={"x":"x_position","y":"y_position",
                               "dist_goal":"distance_to_waypoint"}, inplace=True)

    uo = {"A*+PID": uo_astar, "ACO+PID": uo_aco,
          "HR-C": uo_hrc, "A*(RP)+PID": uo_rp}
    SUCCESS = 5.0

    fig, axes = plt.subplots(1, 4, figsize=(16, 4.8), sharey=True)
    fig.suptitle("Scenario 3 — Unknown Obstacle Robustness (hidden obs. at (50,0))",
                 fontsize=11, y=1.01)

    for ax, (name, df) in zip(axes, uo.items()):
        ax.plot(df["x_position"], df["y_position"],
                color=COLORS[name], ls=STYLES[name], lw=1.8)
        ax.scatter(df["x_position"].iloc[0],  df["y_position"].iloc[0],
                   marker="o", s=60, color=COLORS[name], edgecolor="black", zorder=5)
        ax.scatter(df["x_position"].iloc[-1], df["y_position"].iloc[-1],
                   marker="s", s=60, color=COLORS[name], edgecolor="black", zorder=5)
        ax.add_patch(Circle(HIDDEN_OBS, 2.0, color="black", alpha=0.65, zorder=4))
        ax.scatter(*WAYPOINT, marker="*", s=250, color="gold",
                   edgecolor="black", zorder=6)
        fd = float(df["distance_to_waypoint"].iloc[-1])
        ok = fd <= SUCCESS
        status = f"[OK] {fd:.1f}m" if ok else f"[FAIL] {fd:.1f}m"
        ax.set_title(f"{name}\n{status}", fontsize=10)
        ax.set_xlabel("X [m]"); ax.grid(alpha=0.3)
        ax.set_aspect("equal", adjustable="datalim")

    axes[0].set_ylabel("Y [m]")
    handles = [
        mpatches.Patch(color="black", alpha=0.65, label="Hidden obstacle"),
        plt.scatter([], [], marker="*", s=120, color="gold", edgecolor="black", label="Goal"),
        plt.scatter([], [], marker="o", s=50, color="grey", edgecolor="black", label="Start"),
        plt.scatter([], [], marker="s", s=50, color="grey", edgecolor="black", label="End"),
    ]
    fig.legend(handles=handles, loc="lower center", ncol=4, fontsize=9,
               bbox_to_anchor=(0.5, -0.05))
    fig.tight_layout()
    return fig

# ===========================================================================
# FIG 10 — Unknown obstacle 4-way bars
# ===========================================================================
def fig_unknown_bars():
    uo_astar = pd.read_csv(os.path.join(OFICIAL_DIR,
        "trajectory_data_wind_4.63knots_ang180_Astar_PID_unknown_obs.csv"))
    uo_aco   = pd.read_csv(os.path.join(OFICIAL_DIR,
        "trajectory_data_wind_4.63knots_ang180_ACO_PID_unknown_obs.csv"))
    uo_hrc   = pd.read_csv(os.path.join(OFICIAL_DIR,
        "trajectory_data_wind_9knots_ang180_PPO_APF_unknown_obs.csv"))
    uo_rp    = pd.read_csv(os.path.join(OFICIAL_DIR,
        "trajectory_data_wind_4.63knots_ang180_AstarRP_PID_unknown_obs.csv"))

    dist_col = {"A*+PID": "distance_to_waypoint", "ACO+PID": "distance_to_waypoint",
                "HR-C": "distance_to_waypoint", "A*(RP)+PID": "dist_goal"}
    dfs  = {"A*+PID": uo_astar, "ACO+PID": uo_aco, "HR-C": uo_hrc, "A*(RP)+PID": uo_rp}

    names  = list(dfs.keys())
    colors = [COLORS[n] for n in names]
    dists  = [float(dfs[n][dist_col[n]].iloc[-1]) for n in names]
    steps  = [len(dfs[n]) for n in names]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.5, 4.2))
    SUCCESS = 5.0

    def _bar(ax, vals, title, ylabel):
        bars = ax.bar(names, vals, color=colors, edgecolor="black", lw=0.9)
        best = int(np.argmin(vals))
        bars[best].set_edgecolor("gold"); bars[best].set_linewidth(2.5)
        for b, v in zip(bars, vals):
            ax.text(b.get_x()+b.get_width()/2, b.get_height()*1.02,
                    f"{v:.1f}", ha="center", va="bottom", fontsize=9)
        ax.set_title(title); ax.set_ylabel(ylabel)
        ax.grid(alpha=0.25, axis="y")
        plt.setp(ax.get_xticklabels(), rotation=15, ha="right", fontsize=9)

    _bar(ax1, dists, "Final distance to goal (lower = better)", "Distance [m]")
    ax1.axhline(SUCCESS, color="green", ls="--", lw=1.2, alpha=0.6,
                label=f"Success threshold ({SUCCESS}m)")
    for b, v in zip(ax1.patches, dists):
        txt = "OK" if v <= SUCCESS else "X"
        ax1.text(b.get_x()+b.get_width()/2, 1.5, txt, ha="center",
                 fontsize=14, color="green" if v<=SUCCESS else "red", fontweight="bold")
    ax1.legend(fontsize=8)

    _bar(ax2, steps, "Mission steps (lower = faster)", "Steps")
    fig.suptitle("Scenario 3 — Unknown Obstacle Robustness: Quantitative Summary", y=1.01)
    fig.tight_layout()
    return fig

# ===========================================================================
# Save all
# ===========================================================================
print("Generating updated figures (v2) with A*(RP)+PID...\n")

figures = {
    "fig1_trajectories_v2":       fig_trajectories,
    "fig2_convergence_v2":        fig_convergence,
    "fig3_speed_profiles_v2":     fig_speed_profiles,
    "fig4_control_effort_v2":     fig_control_distributions,
    "fig5_obstacle_clearance_v2": fig_obstacle_clearance,
    "fig6_radar_v2":              fig_radar,
    "fig7_wind_angle_hist_v2":    fig_wind_angle_hist,
    "fig8_summary_bars_v2":       fig_summary_bars,
    "fig_unknown_4way_v2":        fig_unknown_4way,
    "fig_unknown_bars_v2":        fig_unknown_bars,
}

for name, fn in figures.items():
    try:
        fig = fn()
        _save(fig, name)
    except Exception as e:
        print(f"  ERROR {name}: {e}")

print(f"\nAll v2 figures saved to:\n  {OUT_DIR}")
