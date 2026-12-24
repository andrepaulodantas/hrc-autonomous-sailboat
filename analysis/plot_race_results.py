"""Regenerate the race-level PDFs from the telemetry CSVs with the
Overleaf naming scheme:
  - Implicit HR-C  (was HR-C v3)
  - Fuzzy HR-C     (was HR-C v4 Fuzzy)
  - Polynomial HR-C (was HR-C v5 Poly)

Outputs into figs/:
  race_trajectories.pdf / .png
  race_metrics.pdf / .png
  comparison_v3_v4_v5.pdf / .png
  fig_hrc_v3_vs_v4_fuzzy.pdf / .png
  comparison_v3_vs_v5_poly.pdf / .png
  fig_unknown_obstacle_3way.pdf / .png
"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, Rectangle

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 10,
    "axes.labelsize": 11,
    "axes.titlesize": 12,
    "legend.fontsize": 9,
    "pdf.fonttype": 42,
})

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
# Race run to plot: pass a folder name or path as the first argument
# (default: the last archived benchmark run).
import sys
_run = sys.argv[1] if len(sys.argv) > 1 else "run_09_20260506_221104"
DATA = _run if os.path.isdir(_run) else os.path.join(REPO_ROOT, "data", "race_runs", _run)
OUT = os.path.join(REPO_ROOT, "results", "analysis", os.path.splitext(os.path.basename(__file__))[0], os.path.basename(os.path.normpath(DATA)))
os.makedirs(OUT, exist_ok=True)

COLORS = {
    "ASTAR_PID": "#1565C0",
    "ACO_PID":   "#C62828",
    "HRC_V3":    "#E65100",
    "HRC_V4":    "#2E7D32",
    "HRC_V5":    "#6A1B9A",
}
LABELS = {
    "ASTAR_PID": r"A$^{\star}$+PID",
    "ACO_PID":   "ACO+PID",
    "HRC_V3":    "Implicit HR-C",
    "HRC_V4":    "Fuzzy HR-C",
    "HRC_V5":    "Polynomial HR-C",
}
LS = {
    "ASTAR_PID": "-",
    "ACO_PID":   "--",
    "HRC_V3":    (0, (5, 1)),
    "HRC_V4":    ":",
    "HRC_V5":    (0, (3, 1, 1, 1)),
}
ORDER = ["ASTAR_PID", "ACO_PID", "HRC_V3", "HRC_V4", "HRC_V5"]
SUMMARY_KEY = {
    "A*+PID": "ASTAR_PID",
    "ACO+PID": "ACO_PID",
    "HR-C v3": "HRC_V3",
    "HR-C v4 Fuzzy": "HRC_V4",
    "HR-C v5 Poly": "HRC_V5",
}

def _save(fig, name):
    fig.savefig(os.path.join(OUT, name + ".pdf"))
    fig.savefig(os.path.join(OUT, name + ".png"), dpi=200)
    plt.close(fig)
    print(f"  wrote {name}.pdf")

def _load(tag):
    p = os.path.join(DATA, f"race_{tag}.csv")
    return pd.read_csv(p) if os.path.exists(p) else None

# ---------------------------------------------------------------
# race_trajectories.pdf
# ---------------------------------------------------------------
def plot_trajectories():
    fig, ax = plt.subplots(figsize=(10.0, 6.2))

    # waypoints and obstacles (mirroring what race.py renders)
    waypoints = [(70.0, 10.0), (100.0, 0.0)]
    obstacles = [(20.0, -4.0, 2.0), (22.0, 2.0, 2.0),
                 (25.0, -8.0, 2.0), (28.0, 0.0, 2.0)]

    # shaded exclusion zones for obstacles
    for (ox, oy, r) in obstacles:
        ax.add_patch(Circle((ox, oy), r*1.8, color="#555", alpha=0.18, zorder=1))
        ax.add_patch(Circle((ox, oy), r,     color="#222", alpha=0.55, zorder=2))

    for i, (wx, wy) in enumerate(waypoints, 1):
        ax.scatter(wx, wy, marker="*", s=260, color="gold",
                   edgecolor="black", zorder=5)
        ax.annotate(f"WP{i}", (wx, wy), xytext=(8, 8),
                    textcoords="offset points", fontsize=10, fontweight="bold")

    for tag in ORDER:
        df = _load(tag)
        if df is None:
            continue
        ax.plot(df["x"].values, df["y"].values,
                color=COLORS[tag], linestyle=LS[tag],
                linewidth=1.6, label=LABELS[tag], zorder=4)
        # start marker
        ax.scatter(df["x"].iloc[0], df["y"].iloc[0], marker="o",
                   s=60, color=COLORS[tag], edgecolor="black", zorder=6)
        # end marker
        ax.scatter(df["x"].iloc[-1], df["y"].iloc[-1], marker="s",
                   s=60, color=COLORS[tag], edgecolor="black", zorder=6)
        # collisions — only fixed obstacles, not bots
        coll = df[(df["collision"] == 1) & (df["coll_type"] == "obstacle")]
        if len(coll):
            ax.scatter(coll["x"].values, coll["y"].values, marker="X",
                       s=90, color=COLORS[tag], edgecolor="black", zorder=7)

    ax.set_xlabel("X [m]")
    ax.set_ylabel("Y [m]")
    ax.set_title("Autonomous navigation race — simultaneous trajectories\n"
                 "3 kn tailwind | 2 waypoints | static obstacles + dynamic bots",
                 fontsize=11)
    ax.set_aspect("equal", adjustable="datalim")
    ax.grid(alpha=0.3)
    ax.legend(loc="upper left", fontsize=9)
    fig.tight_layout()
    _save(fig, "race_trajectories")

# ---------------------------------------------------------------
# race_metrics.pdf
# ---------------------------------------------------------------
def plot_race_metrics():
    s = pd.read_csv(os.path.join(DATA, "race_summary.csv"))
    s["tag"] = s["Algorithm"].map(SUMMARY_KEY)
    s = s.set_index("tag").reindex(ORDER).dropna(how="all")

    metrics = [
        ("Completion (steps)", "Steps",                 True),
        ("Avg surge (m/s)",    "Surge avg (m/s)",       False),
        ("Rudder effort (°)",  "|Rudder| avg (°)", True),
        ("Motor usage",        "Motor avg",             True),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(10.0, 6.6))
    for ax, (title, col, lower_better) in zip(axes.ravel(), metrics):
        vals = s[col].values
        tags = list(s.index)
        cols = [COLORS[t] for t in tags]
        names = [LABELS[t] for t in tags]
        bars = ax.bar(names, vals, color=cols, edgecolor="black", linewidth=0.8)
        best_idx = int(np.argmin(vals)) if lower_better else int(np.argmax(vals))
        bars[best_idx].set_edgecolor("gold")
        bars[best_idx].set_linewidth(2.5)
        for b, v in zip(bars, vals):
            ax.text(b.get_x()+b.get_width()/2, b.get_height()*1.01,
                    f"{v:.2f}" if isinstance(v, float) else f"{v}",
                    ha="center", va="bottom", fontsize=8)
        ax.set_title(title + (" ↓" if lower_better else " ↑"), fontsize=10)
        ax.grid(alpha=0.25, axis="y")
        plt.setp(ax.get_xticklabels(), rotation=20, ha="right", fontsize=8)
    fig.suptitle("Aggregated metrics per controller (↓ lower is better, ↑ higher is better)",
                 y=1.00)
    fig.tight_layout()
    _save(fig, "race_metrics")

# ---------------------------------------------------------------
# comparison_v3_v4_v5.pdf  (three HR-C variants)
# ---------------------------------------------------------------
def plot_comparison_three_hrc():
    fig, axes = plt.subplots(2, 2, figsize=(10.0, 6.0))
    (ax1, ax2), (ax3, ax4) = axes

    for tag in ["HRC_V3", "HRC_V4", "HRC_V5"]:
        df = _load(tag)
        if df is None:
            continue
        t = df["time"].values - df["time"].iloc[0]
        ax1.plot(t, df["surge"].values, color=COLORS[tag],
                 label=LABELS[tag], linewidth=1.4)
        ax2.plot(t, df["boom"].values, color=COLORS[tag],
                 label=LABELS[tag], linewidth=1.4)
        ax3.plot(t, np.abs(df["rudder"].values), color=COLORS[tag],
                 label=LABELS[tag], linewidth=1.4)
        ax4.plot(t, df["motor"].values, color=COLORS[tag],
                 label=LABELS[tag], linewidth=1.4)
    ax1.set_ylabel("Surge [m/s]"); ax1.set_title("Surge velocity")
    ax2.set_ylabel("Boom angle [deg]"); ax2.set_title("Commanded boom")
    ax3.set_ylabel("|Rudder| [deg]"); ax3.set_title("Rudder effort")
    ax4.set_ylabel("Motor"); ax4.set_title("Motor usage")
    for ax in (ax3, ax4):
        ax.set_xlabel("Race time [s]")
    for ax in (ax1, ax2, ax3, ax4):
        ax.grid(alpha=0.3); ax.legend(fontsize=8)
    fig.suptitle("Three HR-C variants: Implicit vs Fuzzy vs Polynomial", y=1.00)
    fig.tight_layout()
    _save(fig, "comparison_v3_v4_v5")

# ---------------------------------------------------------------
# fig_hrc_v3_vs_v4_fuzzy.pdf  (Implicit vs Fuzzy)
# ---------------------------------------------------------------
def plot_implicit_vs_fuzzy():
    _pairwise_plot(["HRC_V3", "HRC_V4"],
                   "Implicit HR-C vs Fuzzy HR-C",
                   "fig_hrc_v3_vs_v4_fuzzy")

# ---------------------------------------------------------------
# comparison_v3_vs_v5_poly.pdf  (Implicit vs Polynomial)
# ---------------------------------------------------------------
def plot_implicit_vs_poly():
    _pairwise_plot(["HRC_V3", "HRC_V5"],
                   "Implicit HR-C vs Polynomial HR-C",
                   "comparison_v3_vs_v5_poly")

def _pairwise_plot(tags, title, fname):
    fig, axes = plt.subplots(2, 2, figsize=(10.0, 6.0))
    (ax1, ax2), (ax3, ax4) = axes
    for tag in tags:
        df = _load(tag)
        if df is None:
            continue
        t = df["time"].values - df["time"].iloc[0]
        ax1.plot(t, df["surge"].values, color=COLORS[tag],
                 label=LABELS[tag], linewidth=1.5)
        ax2.plot(t, df["boom"].values, color=COLORS[tag],
                 label=LABELS[tag], linewidth=1.5)
        ax3.plot(t, df["rudder"].values, color=COLORS[tag],
                 label=LABELS[tag], linewidth=1.5)
        ax4.plot(df["x"].values, df["y"].values, color=COLORS[tag],
                 label=LABELS[tag], linewidth=1.5)
    ax1.set_ylabel("Surge [m/s]"); ax1.set_xlabel("Time [s]")
    ax1.set_title("Surge velocity")
    ax2.set_ylabel("Boom [deg]"); ax2.set_xlabel("Time [s]")
    ax2.set_title("Commanded boom")
    ax3.set_ylabel("Rudder [deg]"); ax3.set_xlabel("Time [s]")
    ax3.set_title("Rudder command")
    ax4.set_ylabel("Y [m]"); ax4.set_xlabel("X [m]")
    ax4.set_title("Trajectory"); ax4.set_aspect("equal", adjustable="datalim")
    for ax in (ax1, ax2, ax3, ax4):
        ax.grid(alpha=0.3); ax.legend(fontsize=9)
    fig.suptitle(title, y=1.00)
    fig.tight_layout()
    _save(fig, fname)

# ---------------------------------------------------------------
# fig_unknown_obstacle_3way.pdf  (trajectory-only view, 3 HR-C)
# ---------------------------------------------------------------
def plot_unknown_obstacle_3way():
    fig, axes = plt.subplots(1, 3, figsize=(13.0, 4.2), sharey=True)
    obstacles = [(20.0, -4.0, 2.0), (22.0, 2.0, 2.0),
                 (25.0, -8.0, 2.0), (28.0, 0.0, 2.0)]
    waypoints = [(70.0, 10.0), (100.0, 0.0)]
    for ax, tag in zip(axes, ["HRC_V3", "HRC_V4", "HRC_V5"]):
        df = _load(tag)
        if df is None:
            continue
        for (ox, oy, r) in obstacles:
            ax.add_patch(Circle((ox, oy), r, color="#333", alpha=0.55))
        ax.plot(df["x"].values, df["y"].values,
                color=COLORS[tag], linewidth=1.8, label=LABELS[tag])
        ax.scatter(df["x"].iloc[0], df["y"].iloc[0], marker="o",
                   s=70, color=COLORS[tag], edgecolor="black")
        ax.scatter(df["x"].iloc[-1], df["y"].iloc[-1], marker="s",
                   s=70, color=COLORS[tag], edgecolor="black")
        for i, (wx, wy) in enumerate(waypoints, 1):
            ax.scatter(wx, wy, marker="*", s=180, color="gold",
                       edgecolor="black")
        coll = df[(df["collision"] == 1) & (df["coll_type"] == "obstacle")]
        if len(coll):
            ax.scatter(coll["x"], coll["y"], marker="X", s=110,
                       color=COLORS[tag], edgecolor="black")
        ax.set_title(LABELS[tag])
        ax.set_xlabel("X [m]")
        ax.grid(alpha=0.3)
    axes[0].set_ylabel("Y [m]")
    fig.suptitle("Trajectory response to unmapped obstacles", y=1.02)
    fig.tight_layout()
    _save(fig, "fig_unknown_obstacle_3way")

if __name__ == "__main__":
    print("regenerating race-level plots with new labels...")
    plot_trajectories()
    plot_race_metrics()
    plot_comparison_three_hrc()
    plot_implicit_vs_fuzzy()
    plot_implicit_vs_poly()
    plot_unknown_obstacle_3way()
    print("done.")
