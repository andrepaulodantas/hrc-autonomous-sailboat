"""Generate NEW plots for the Ocean Engineering paper (labels without v3/v4/v5).

Algorithm naming convention in this paper:
  - A*+PID         (classical planner + PID rudder)
  - ACO+PID        (classical ACO planner + PID rudder)
  - HR-C (PPO)     (HR-C baseline: PPO handles everything incl. sail)
  - HR-C (Fuzzy)   (HR-C with Fuzzy sail module)
  - HR-C (Poly)    (HR-C with Polynomial sail module)

Outputs (in figs/):
  1) fig_architecture.pdf         - HR-C block diagram with pluggable sail module
  2) fig_tradeoff.pdf             - Pareto trade-off (time vs actuation energy)
  3) fig_speed_timeseries.pdf     - Surge/boom time-series for all 5 boats
  4) fig_boom_vs_twa.pdf          - Commanded boom vs TWA (three HR-C variants)
  5) fig_radar.pdf                - Radar chart across normalised metrics
  6) fig_normalised_bars.pdf      - Normalised bars per metric
  7) fig_trajectory_deviation.pdf - Lateral deviation from reference path
  8) fig_boom_histograms.pdf      - Distribution of commanded boom angles
"""
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 10,
    "axes.labelsize": 11,
    "axes.titlesize": 11,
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
    "HRC_V3":    "#E65100",
    "HRC_V4":    "#2E7D32",
    "HRC_V5":    "#6A1B9A",
    "ACO_PID":   "#C62828",
}
LABELS = {
    "ASTAR_PID": r"A$^{\star}$+PID",
    "ACO_PID":   "ACO+PID",
    "HRC_V3":    "Implicit HR-C",
    "HRC_V4":    "Fuzzy HR-C",
    "HRC_V5":    "Polynomial HR-C",
}
SUMMARY_KEY = {
    "A*+PID": "ASTAR_PID",
    "ACO+PID": "ACO_PID",
    "HR-C v3": "HRC_V3",
    "HR-C v4 Fuzzy": "HRC_V4",
    "HR-C v5 Poly": "HRC_V5",
}
ORDER = ["ASTAR_PID", "ACO_PID", "HRC_V3", "HRC_V4", "HRC_V5"]

def _save(fig, name):
    fig.savefig(os.path.join(OUT, name + ".pdf"))
    fig.savefig(os.path.join(OUT, name + ".png"), dpi=200)
    plt.close(fig)
    print(f"  wrote {name}.pdf")

# ---------------------------------------------------------------
# 1) Architecture diagram
# ---------------------------------------------------------------
def plot_architecture():
    fig, ax = plt.subplots(figsize=(9, 4.2))
    ax.set_xlim(0, 10); ax.set_ylim(0, 5); ax.axis("off")

    def box(x, y, w, h, text, color):
        p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.05",
                           linewidth=1.2, edgecolor="black", facecolor=color)
        ax.add_patch(p)
        ax.text(x + w/2, y + h/2, text, ha="center", va="center", fontsize=10)

    def arrow(xy1, xy2, text=""):
        a = FancyArrowPatch(xy1, xy2, arrowstyle="-|>", mutation_scale=14,
                            linewidth=1.2, color="black")
        ax.add_patch(a)
        if text:
            mx, my = (xy1[0]+xy2[0])/2, (xy1[1]+xy2[1])/2
            ax.text(mx, my+0.12, text, ha="center", fontsize=8.5, style="italic")

    box(0.3, 3.3, 2.2, 1.0, "Global planner\nA$^\\star$ + APF", "#BBDEFB")
    box(4.0, 3.3, 2.2, 1.0, "Local PPO\n[rudder, motor]", "#FFE0B2")
    box(4.0, 1.8, 2.2, 1.0, "Sail module\n(Fuzzy or Poly)", "#C8E6C9")
    box(7.7, 2.5, 2.0, 1.2, "Gazebo sim\n(YARA hull)", "#EEEEEE")
    box(0.3, 1.0, 2.2, 1.0, "Sensors\n(TWA, AWS, LiDAR, pose)", "#F8BBD0")

    arrow((2.5, 3.8), (4.0, 3.8), "waypoints, heading")
    arrow((6.2, 3.8), (7.7, 3.3), "$\\delta_r, m$")
    arrow((6.2, 2.3), (7.7, 2.8), "$\\delta_b^\\star$")
    arrow((5.1, 3.3), (5.1, 2.8), "TWA, AWS")
    arrow((8.7, 2.5), (1.4, 2.0), "state")
    arrow((2.5, 1.5), (4.0, 2.0), "")
    arrow((1.4, 2.0), (1.4, 3.3), "")

    ax.set_title("Hierarchical Reinforcement Control with pluggable sail module", pad=8)
    fig.tight_layout()
    _save(fig, "fig_architecture")

# ---------------------------------------------------------------
# 2) Pareto trade-off (completion steps vs actuation energy proxy)
# ---------------------------------------------------------------
def _load_summary():
    summary = pd.read_csv(os.path.join(DATA, "race_summary.csv"))
    summary["tag"] = summary["Algorithm"].map(SUMMARY_KEY)
    return summary

def plot_tradeoff():
    summary = _load_summary()
    steps = summary["Steps"].values
    rudder = summary["|Rudder| avg (°)"].values
    motor = summary["Motor avg"].values
    energy = rudder/60.0 + motor/5.0
    tags = summary["tag"].values

    fig, ax = plt.subplots(figsize=(6.2, 4.2))
    for tag, s, e in zip(tags, steps, energy):
        ax.scatter(s, e, s=200, color=COLORS[tag], edgecolor="black",
                   zorder=3, label=LABELS[tag])
        ax.annotate(LABELS[tag], (s, e), xytext=(7, 7),
                    textcoords="offset points", fontsize=9)

    ax.set_xlabel("Completion steps (lower is better)")
    ax.set_ylabel("Actuation energy (rudder + motor, normalised)")
    ax.set_title("Speed vs. actuation-energy trade-off")
    ax.grid(alpha=0.3)
    ax.axvspan(40, 60, alpha=0.05, color="green")
    ax.axhspan(0.2, 0.6, alpha=0.05, color="green")
    fig.tight_layout()
    _save(fig, "fig_tradeoff")

# ---------------------------------------------------------------
# 3) Speed and boom time-series for all 5 boats
# ---------------------------------------------------------------
def plot_timeseries():
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8.0, 5.0), sharex=True)
    for tag in ORDER:
        fpath = os.path.join(DATA, f"race_{tag}.csv")
        if not os.path.exists(fpath):
            continue
        df = pd.read_csv(fpath)
        t = df["time"].values - df["time"].iloc[0]
        ax1.plot(t, df["surge"].values, color=COLORS[tag],
                 label=LABELS[tag], linewidth=1.3)
        ax2.plot(t, df["boom"].values, color=COLORS[tag],
                 label=LABELS[tag], linewidth=1.3)
    ax1.set_ylabel("Surge speed [m/s]")
    ax1.grid(alpha=0.3); ax1.legend(ncol=3, fontsize=8, loc="lower right")
    ax2.set_ylabel("Boom angle [deg]")
    ax2.set_xlabel("Race time [s]")
    ax2.grid(alpha=0.3)
    fig.suptitle("Surge and boom time-series during the competitive race")
    fig.tight_layout()
    _save(fig, "fig_speed_timeseries")

# ---------------------------------------------------------------
# 4) Boom vs TWA scatter for the three HR-C variants
# ---------------------------------------------------------------
def plot_boom_vs_twa():
    fig, ax = plt.subplots(figsize=(6.5, 4.2))
    for tag in ["HRC_V3", "HRC_V4", "HRC_V5"]:
        fpath = os.path.join(DATA, f"race_{tag}.csv")
        if not os.path.exists(fpath):
            continue
        df = pd.read_csv(fpath)
        twa = np.abs(df["wind_angle"].values)
        boom = df["boom"].values
        ax.scatter(twa, boom, s=10, alpha=0.5,
                   color=COLORS[tag], label=LABELS[tag])
    ax.set_xlabel(r"|TWA| [deg]")
    ax.set_ylabel(r"Commanded boom angle [deg]")
    ax.set_title("Sail-angle policy in the wind-angle space")
    ax.set_xlim(0, 180); ax.set_ylim(-5, 95)
    ax.grid(alpha=0.3); ax.legend()
    fig.tight_layout()
    _save(fig, "fig_boom_vs_twa")

# ---------------------------------------------------------------
# 5) Radar chart
# ---------------------------------------------------------------
def plot_radar():
    s = _load_summary().set_index("tag")
    metrics = [
        ("Speed",      "Steps",                 True),    # lower is better → invert
        ("Surge",      "Surge avg (m/s)",       False),
        ("Smoothness", "|Rudder| avg (°)", True),
        ("Energy",     "Motor avg",             True),
        ("Safety",     "Collisions",            True),
        ("Accuracy",   "Final dist (m)",        True),
    ]
    labels = [m[0] for m in metrics]

    def norm(col, invert):
        v = s[col].values.astype(float)
        if v.max() == v.min():
            return np.ones_like(v)
        n = (v - v.min()) / (v.max() - v.min())
        return 1.0 - n if invert else n

    data = np.stack([norm(c, inv) for _, c, inv in metrics], axis=1)
    angles = np.linspace(0, 2*np.pi, len(labels), endpoint=False).tolist()
    angles += angles[:1]

    fig, ax = plt.subplots(figsize=(6.5, 6.2), subplot_kw=dict(polar=True))
    for i, tag in enumerate(s.index):
        vals = data[i].tolist() + [data[i, 0]]
        ax.plot(angles, vals, color=COLORS[tag], linewidth=1.6,
                label=LABELS[tag])
        ax.fill(angles, vals, color=COLORS[tag], alpha=0.10)
    ax.set_xticks(angles[:-1]); ax.set_xticklabels(labels)
    ax.set_yticks([0.25, 0.5, 0.75, 1.0])
    ax.set_yticklabels(["0.25", "0.50", "0.75", "1.00"], fontsize=8)
    ax.set_ylim(0, 1.05)
    ax.set_title("Normalised multi-metric profile (higher is better)", pad=18)
    ax.legend(loc="upper right", bbox_to_anchor=(1.35, 1.08), fontsize=8)
    fig.tight_layout()
    _save(fig, "fig_radar")

# ---------------------------------------------------------------
# 6) Normalised bars per metric
# ---------------------------------------------------------------
def plot_normalised_bars():
    s = _load_summary().set_index("tag")
    metrics = [
        ("Completion (steps)",        "Steps",                 True),
        ("Avg surge (m/s)",           "Surge avg (m/s)",       False),
        ("Rudder effort (°)",    "|Rudder| avg (°)", True),
        ("Motor usage",               "Motor avg",             True),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(9.0, 6.0))
    for ax, (title, col, lower_better) in zip(axes.ravel(), metrics):
        vals = [s.loc[t, col] for t in ORDER if t in s.index]
        cols = [COLORS[t] for t in ORDER if t in s.index]
        names = [LABELS[t] for t in ORDER if t in s.index]
        bars = ax.bar(names, vals, color=cols, edgecolor="black", linewidth=0.8)
        # highlight best
        best_idx = int(np.argmin(vals)) if lower_better else int(np.argmax(vals))
        bars[best_idx].set_edgecolor("gold")
        bars[best_idx].set_linewidth(2.5)
        for b, v in zip(bars, vals):
            ax.text(b.get_x()+b.get_width()/2, b.get_height()*1.01,
                    f"{v:.2f}" if isinstance(v, float) else f"{v}",
                    ha="center", va="bottom", fontsize=8)
        ax.set_title(title + (" (lower is better)" if lower_better else " (higher is better)"),
                     fontsize=10)
        ax.grid(alpha=0.25, axis="y")
        plt.setp(ax.get_xticklabels(), rotation=20, ha="right", fontsize=8)
    fig.suptitle("Per-metric comparison across the five controllers", y=1.00)
    fig.tight_layout()
    _save(fig, "fig_normalised_bars")

# ---------------------------------------------------------------
# 7) Trajectory deviation (lateral error wrt straight-line path)
# ---------------------------------------------------------------
def plot_trajectory_deviation():
    fig, ax = plt.subplots(figsize=(7.5, 4.0))
    for tag in ORDER:
        fpath = os.path.join(DATA, f"race_{tag}.csv")
        if not os.path.exists(fpath):
            continue
        df = pd.read_csv(fpath)
        x = df["x"].values; y = df["y"].values
        t = df["time"].values - df["time"].iloc[0]
        # reference: straight line from start to last-known position of goal
        # use path-length vs lateral deviation |y|
        ax.plot(t, np.abs(y), color=COLORS[tag], label=LABELS[tag], linewidth=1.3)
    ax.set_xlabel("Race time [s]")
    ax.set_ylabel("Lateral deviation from starting line |y| [m]")
    ax.set_title("Lateral deviation during the race")
    ax.grid(alpha=0.3); ax.legend(ncol=2, fontsize=8)
    fig.tight_layout()
    _save(fig, "fig_trajectory_deviation")

# ---------------------------------------------------------------
# 8) Boom histograms
# ---------------------------------------------------------------
def plot_boom_histograms():
    fig, axes = plt.subplots(1, 3, figsize=(10.0, 3.3), sharey=True)
    for ax, tag in zip(axes, ["HRC_V3", "HRC_V4", "HRC_V5"]):
        fpath = os.path.join(DATA, f"race_{tag}.csv")
        if not os.path.exists(fpath):
            continue
        df = pd.read_csv(fpath)
        ax.hist(df["boom"].values, bins=18, color=COLORS[tag],
                edgecolor="black", alpha=0.85)
        ax.set_title(LABELS[tag])
        ax.set_xlabel("Boom angle [deg]")
        ax.grid(alpha=0.3, axis="y")
    axes[0].set_ylabel("count")
    fig.suptitle("Distribution of commanded boom angles", y=1.02)
    fig.tight_layout()
    _save(fig, "fig_boom_histograms")

if __name__ == "__main__":
    print("generating plots...")
    plot_architecture()
    plot_tradeoff()
    plot_timeseries()
    plot_boom_vs_twa()
    plot_radar()
    plot_normalised_bars()
    plot_trajectory_deviation()
    plot_boom_histograms()
    print("done.")
