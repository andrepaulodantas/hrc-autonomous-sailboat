#!/usr/bin/env python3
"""
race.py — Simultaneous race of autonomous navigation algorithms.

Each algorithm controls its own boat in Gazebo at the same time.
Course: 1 waypoint (100, 0) — same distance as in training (baseDist=100).
Physical obstacles + per-boat coloured waypoint marker + 6 dynamic bots.
Wind: 5 kn tailwind (+X).

Algorithms:
  1. A*+PID       (boat: eboat_astar, blue)
  2. ACO+PID      (boat: eboat_aco,   red)
  3. Fuzzy HR-C (v4) (boat: eboat_v4,   green)
  4. Polynomial HR-C (v5)  (boat: eboat_v5,   purple)

Usage (1 terminal):
  cd ~/Documents/SIMULADOR/yara_ws
  source devel/setup.bash && conda activate fboat
  python benchmarks/race.py
"""

import os, sys, time, math, heapq, threading, importlib.util, subprocess, re
import numpy as np
import pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import Circle, FancyArrowPatch
from matplotlib.lines import Line2D

# ── Workspace ROS ─────────────────────────────────────────────────────────────
_setup = os.path.expanduser("~/yara_ws/devel/setup.bash")
if "eboat_gazebo" not in os.environ.get("ROS_PACKAGE_PATH", ""):
    _env = subprocess.run(f"bash -c 'source {_setup} && env'",
                          shell=True, capture_output=True, text=True)
    for line in _env.stdout.splitlines():
        if "=" in line:
            k, _, v = line.partition("=")
            os.environ[k] = v

SCRIPT_DIR  = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, "..", "results", "race"))
LATEST_DIR  = os.path.join(RESULTS_DIR, "latest")

# Per-run archive folder: every execution of race.py writes its CSVs and plots
# to both RESULTS_DIR/ (canonical, overwritten) AND RESULTS_DIR/runs/<timestamp>/ (archived),
# so previous runs are preserved for later comparison or paper figures.
from datetime import datetime as _dt
RUN_ID  = _dt.now().strftime("%Y%m%d_%H%M%S")
RUN_DIR = os.path.join(RESULTS_DIR, RUN_ID)
os.makedirs(RUN_DIR, exist_ok=True)

def _dual_save_csv(df, fname):
    """Save CSV to both RESULTS_DIR/<fname> (canonical) and RESULTS_DIR/runs/<RUN_ID>/<fname>."""
    df.to_csv(os.path.join(LATEST_DIR, fname), index=False)
    df.to_csv(os.path.join(RUN_DIR, fname), index=False)

def _dual_save_fig(fname_pdf):
    """Save the current figure as PDF+PNG to both RESULTS_DIR/ and RESULTS_DIR/runs/<RUN_ID>/."""
    import matplotlib.pyplot as _plt
    for folder in (LATEST_DIR, RUN_DIR):
        out_pdf = os.path.join(folder, fname_pdf)
        _plt.savefig(out_pdf, bbox_inches='tight')
        _plt.savefig(out_pdf.replace('.pdf', '.png'), bbox_inches='tight', dpi=150)
    return os.path.join(RUN_DIR, fname_pdf)
LAUNCH_FILE = (os.path.expanduser("~/yara_ws/src/") +
               "eboat_gazebo/launch/empty_ocean.launch")
XACRO_FILE  = (os.path.expanduser("~/yara_ws/src/") +
               "eboat_description/urdf/eboat4.urdf.xacro")
# eboat4.urdf.xacro includes eboat4_sensors_plugins.xacro with bow_beam_detector
# visualize="True" → blue laser beams visible in Gazebo.
# eboat4tr.urdf.xacro did NOT include the laser sensor (no camera_link, no plugin).
os.makedirs(LATEST_DIR, exist_ok=True)

# ═══════════════════════════════════════════════════════════════════════════════
#  COURSE CONSTANTS
# ═══════════════════════════════════════════════════════════════════════════════

# 1 final waypoint at (100, 0) — same as the standalone tests.
# HR-C uses wpm_fixed=True → always aims at (100, 0).
# A*/ACO use wpm_fixed=False → they advance toward the single WP at (100, 0).
# Wind: 5 kn (PPO training distribution, same as hrc_fuzzy_moving_vessels.py).
WAYPOINTS = [(100.0, 0.0)]
# Obstacles identical to hrc_fuzzy_moving_vessels.py / aco_moving_vessels.py
OBSTACLES = np.array([
    [20,  0],[25, 10],[20,  2],
    [30, -5],[20, -2],[20, -5],[20, -7],[20,-10],
])
WIND_KN   = 5.0   # same as the PPO training distribution and hrc_fuzzy_moving_vessels.py
WIND_MS   = WIND_KN * 0.51444
RACE_DURATION = 600.0   # seconds — race ends after 10 minutes
MAX_STEPS     = 1300    # fallback: ~650s at 0.5s/step (never reached before timer)
WP_RADIUS = 5.0
COLL_DIST = 2.0
DMAX      = 125.0   # baseDist(100) + 25  — same as in training

# ── Boat configuration (one per algorithm) ────────────────────────────────
BOATS = [
    # ── Classical baselines ───────────────────────────────────────
    # ASTAR_RP = A*(RP)+PID with sensor-based replanning — used in the moving-vessel scenario.
    # ACO_PID  = ACO+PID with NUM_ANTS=100, MAX_ITER=100 — same as aco_core.py.
    # wpm_fixed=False → marker advances WP by WP (A*/ACO)
    # wpm_fixed=True  → marker fixed at WAYPOINTS[-1]=(100, 0) (HR-C)
    dict(tag="ASTAR_RP",  name="eboat_astar_rp", x0=  0.0, y0=0.0, wpm_fixed=False,
         label="A*+PID",        color="#1565C0", gazebo_mat="Gazebo/Blue",   ls="-"),
    dict(tag="ACO_PID",   name="eboat_aco",      x0=-10.0, y0=0.0, wpm_fixed=False,
         label="ACO+PID",       color="#C62828", gazebo_mat="Gazebo/Red",    ls="--"),
    # ── Fuzzy HR-C (PPO + fuzzy boom = HRC_V4) ─────────────────────────────
    dict(tag="HRC_V4",    name="eboat_v4",      x0=-20.0, y0=0.0, wpm_fixed=True,
         label="HR-C (Fuzzy)",  color="#2E7D32", gazebo_mat="Gazebo/Green",  ls=(0,(5,2))),
    # ── Polynomial HR-C (HRC_V5) ──────────────────────────
    dict(tag="HRC_V5",    name="eboat_v5",      x0=-30.0, y0=0.0, wpm_fixed=True,
         label="HR-C (Poly)",   color="#6A1B9A", gazebo_mat="Gazebo/Purple", ls=(0,(3,1,1,1))),
    # ── Extra: Implicit HR-C, pure PPO (HRC_V3), as an actuator-effort baseline ─────
    dict(tag="HRC_V3",    name="eboat_v3",      x0=-40.0, y0=0.0, wpm_fixed=True,
         label="HR-C (PPO)",    color="#E65100", gazebo_mat="Gazebo/Orange", ls=(0,(1,1))),
    # ── Extra reference: A*+PID without replanning ──────
    dict(tag="ASTAR_PID", name="eboat_astar",   x0=-50.0, y0=0.0, wpm_fixed=False,
         label="A*+PID (no-RP)", color="#00838F", gazebo_mat="Gazebo/Yellow", ls=(0,(2,2))),
]

# ── Dynamic bots ────────────────────────────────────────────────────────────
# Configurations must mirror EXACTLY the BOTS list in spawn_bots.py.
# vx,vy = (dx/|dir|)*speed conforme move_bot()
_BOTS_CFG = [
    dict(x0=85.0, y0= 20.0, vx= 0.0,   vy=-0.6),                        # bot_1 reta sul  (0.6 m/s)
    dict(x0=60.0, y0=-45.0, vx= 0.0,   vy= 0.6),                        # bot_2 reta norte (0.6 m/s)
    dict(x0=80.0, y0= 35.0, vx= 0.144, vy=-0.479),                      # bot_3 reta sudoeste (0.5 m/s)
    dict(x0=40.0, y0=  0.0, vx= 0.5,   vy= 0.0,  amp=0.6, period=8.0), # bot_4 zigzag leste suave
    dict(x0=55.0, y0= 15.0, vx= 0.479, vy=-0.144, amp=0.5, period=7.0),# bot_5 zigzag sudoeste suave
    dict(x0=70.0, y0=-12.0, vx= 0.490, vy= 0.098, amp=0.6, period=8.0),# bot_6 zigzag nordeste suave
]

def bot_pos(cfg, t):
    """Reproduce the position computed by move_bot() in spawn_bots.py.

    Linha reta: px = x0 + vx*t, py = y0 + vy*t
    Zigzag:     accumulates the perpendicular oscillation as the integral of the sine
      (same as spawn_bots, which does px += vx*dt at 20 Hz)
      integral de amp*sin(2π*t/T) = amp*T/(2π)*(1-cos(2π*t/T))
    """
    vx, vy = cfg['vx'], cfg['vy']
    px = cfg['x0'] + vx * t
    py = cfg['y0'] + vy * t
    if 'amp' in cfg:
        speed = math.sqrt(vx**2 + vy**2) or 1e-6
        pvx = -vy / speed   # perpendicular normalizado
        pvy =  vx / speed
        period = cfg['period']; amp = cfg['amp']
        # Zigzag integration (= exact formula from spawn_bots)
        integrated_osc = amp * period / (2 * math.pi) * (1 - math.cos(2 * math.pi * t / period))
        px += pvx * integrated_osc
        py += pvy * integrated_osc
    if not (-20 < px < 120 and -60 < py < 60):
        px, py = cfg['x0'], cfg['y0']
    return px, py

def _get_bot_obstacles(t_now, px, py, radius=28.0):
    """Return [x, y] positions of nearby bots to use as temporary obstacles in A*.

    Only include bots ahead of the boat (bx > px-3) so as not to redirect because of bots
    that have already been passed. Radius larger than the laser (28 m) so that A* plans
    a deviating route BEFORE getting close to the bot."""
    result = []
    for cfg in _BOTS_CFG:
        bx, by = bot_pos(cfg, t_now)
        dist = math.sqrt((bx - px)**2 + (by - py)**2)
        if dist <= radius and bx > px - 3.0:
            result.append([bx, by])
    return result

# ═══════════════════════════════════════════════════════════════════════════════
#  ALGORITHMS
# ═══════════════════════════════════════════════════════════════════════════════

def _astar_grid(obstacles, grid_size=120, res=1.0, margin=3):
    g = np.zeros((grid_size, grid_size), dtype=np.int8)
    for ox, oy in obstacles:
        ix, iy = int(ox/res), int((oy + grid_size//2)/res)
        for dx in range(-margin, margin+1):
            for dy in range(-margin, margin+1):
                nx, ny = ix+dx, iy+dy
                if 0 <= nx < grid_size and 0 <= ny < grid_size:
                    g[ny, nx] = 1
    return g

def _astar(grid, start, goal, res=1.0):
    gsize = grid.shape[0]
    def tg(p): return (int(p[0]/res), int((p[1]+gsize//2)/res))
    def tw(c): return (c[0]*res, c[1]*res - gsize//2)
    def h(a,b): return abs(a[0]-b[0]) + abs(a[1]-b[1])
    sg, gg = tg(start), tg(goal)
    open_set = [(0, sg)]; came_from = {}; g_score = {sg: 0}
    while open_set:
        _, cur = heapq.heappop(open_set)
        if cur == gg:
            path = []
            while cur in came_from:
                path.append(tw(cur)); cur = came_from[cur]
            return list(reversed(path))
        for ddx, ddy in [(-1,0),(1,0),(0,-1),(0,1),(-1,-1),(-1,1),(1,-1),(1,1)]:
            nb = (cur[0]+ddx, cur[1]+ddy)
            if not (0<=nb[0]<grid.shape[1] and 0<=nb[1]<grid.shape[0]): continue
            if grid[nb[1], nb[0]] == 1: continue
            ng = g_score[cur] + (1.414 if ddx and ddy else 1.0)
            if ng < g_score.get(nb, 1e9):
                came_from[nb] = cur; g_score[nb] = ng
                heapq.heappush(open_set, (ng + h(nb, gg), nb))
    return [tw(gg)]

def _aco_path(start, goal, obstacles, n_ants=40, n_iter=40, grid_res=2.0):
    gsize = 60
    grid  = _astar_grid(obstacles, grid_size=gsize, res=grid_res, margin=2)
    def tg(p): return (int(p[0]/grid_res), int((p[1]+gsize//2*grid_res)/grid_res))
    def tw(c): return (c[0]*grid_res, c[1]*grid_res - gsize//2*grid_res)
    sg, gg = tg(start), tg(goal)
    pheromone = np.ones((gsize, gsize)) * 0.1
    alpha, beta, rho = 1.0, 2.0, 0.5
    best_path = None
    dirs = [(-1,0),(1,0),(0,-1),(0,1),(-1,-1),(-1,1),(1,-1),(1,1)]
    for _ in range(n_iter):
        all_paths = []
        for _ in range(n_ants):
            cur = sg; path = [cur]; visited = {cur}
            for _s in range(200):
                if cur == gg: break
                candidates = []
                for ddx, ddy in dirs:
                    nb = (cur[0]+ddx, cur[1]+ddy)
                    if not (0<=nb[0]<gsize and 0<=nb[1]<gsize): continue
                    if grid[nb[1],nb[0]]==1 or nb in visited: continue
                    dist = math.sqrt((nb[0]-gg[0])**2+(nb[1]-gg[1])**2)+1e-6
                    candidates.append((nb, pheromone[nb[1],nb[0]]**alpha * (1/dist)**beta))
                if not candidates: break
                total = sum(w for _,w in candidates); r = np.random.random()*total; acc = 0
                chosen = candidates[-1][0]
                for nb, w in candidates:
                    acc += w
                    if acc >= r: chosen = nb; break
                path.append(chosen); visited.add(chosen); cur = chosen
            if cur == gg and (best_path is None or len(path)<len(best_path)):
                best_path = path
            all_paths.append(path)
        pheromone *= (1-rho)
        for path in all_paths:
            if path and path[-1] == gg:
                q = 1.0/len(path)
                for c in path: pheromone[c[1],c[0]] += q
    if best_path is None:
        return _astar(grid, start, goal, grid_res)
    pts = [tw(c) for c in best_path[::3]]
    if tw(best_path[-1]) != pts[-1]: pts.append(tw(best_path[-1]))
    return pts

def _pid_rudder(target, current, integral, prev_err, dt=0.5):
    err = ((target - current) + 180) % 360 - 180
    integral = max(-30, min(30, integral + err * dt))
    out = 0.7*err - 0.02*integral + 0.1*(err - prev_err)/dt
    return max(-60, min(60, out)), integral, err

def _estimate_yaw(obs, wp, px, py):
    """
    Estimate the boat yaw (degrees, world frame) from obs[1].
    obs[1] = bearing to the WP in the boat frame (degrees, ±180°).
    yaw_mundo = (world_angle_to_WP) − obs[1]
    """
    if len(obs) <= 1:
        return 0.0
    world_angle_to_wp = math.degrees(math.atan2(wp[1] - py, wp[0] - px))
    return world_angle_to_wp - float(obs[1])

def _nearest_path_point_ahead(path, pt_idx, px, py, lookahead=8.0):
    """Pure pursuit: find a lookahead point that is robust to fast motion.

    Previous bug: range=30 and advancing by <3 m left pt_idx stuck behind the boat
    when motor=3 it skips several nodes per step (2-3 m/step). Fix: find the nearest node
    within a window of 120, then advances to the lookahead."""
    max_ni = len(path) - 1

    # Find the node closest to the boat within [pt_idx, pt_idx+120]
    search_end = min(len(path), pt_idx + 120)
    best_d = math.sqrt((path[min(pt_idx, max_ni)][0]-px)**2 +
                        (path[min(pt_idx, max_ni)][1]-py)**2)
    for i in range(pt_idx, search_end):
        nx, ny = path[i]
        d = math.sqrt((nx-px)**2 + (ny-py)**2)
        if d < best_d:
            best_d = d; pt_idx = i
        elif d > best_d + 3.0:
            break

    # Starting from the nearest node, search for the lookahead
    tgt = path[min(pt_idx, max_ni)]
    for i in range(pt_idx, min(pt_idx + 120, len(path))):
        nx, ny = path[i]
        if math.sqrt((nx-px)**2 + (ny-py)**2) >= lookahead:
            tgt = (nx, ny); break
    return tgt[0], tgt[1], pt_idx

def _reactive_evade(ls):
    """Reactive evasion using the 180° laser (-90° to +90°, 720 rays).

    Correct mapping of the 5 sectors (-90° to +90°, 36° each):
      ls[0] = -90° a -54° — starboard (right)
      ls[1] = -54° a -18° — forward-starboard
      ls[2] = -18° to +18° — BOW (straight ahead) *** most important ***
      ls[3] = +18° a +54° — forward-port
      ls[4] = +54° a +90° — port (left)

    Limiares:
      Straight ahead (ls[2]):   8 m — earlier evasion for frontal obstacles
      Forward-side (ls[1,3]): 5 m — nearby lateral obstacles
      Sides (ls[0,4]):   3 m — safety limit
    """
    ls_fwd = ls[2]   # BOW — front sector (-18° to +18°)
    ls_fr  = ls[1]   # forward-starboard (right)
    ls_fl  = ls[3]   # forward-port (left)
    ls_sr  = ls[0]   # starboard side
    ls_sl  = ls[4]   # port side

    need_evade = (ls_fwd < 8.0) or (min(ls_fl, ls_fr) < 5.0) or (min(ls_sl, ls_sr) < 3.0)
    if need_evade:
        # Accumulated danger, left side vs right side (bow counted with equal weight)
        danger_right = min(ls_fwd, ls_fr, ls_sr)   # obstacles on the right
        danger_left  = min(ls_fwd, ls_fl, ls_sl)   # obstacles on the left
        # Turn toward the side with MORE space (danger_right < danger_left → right is more dangerous → turn left)
        return -50.0 if danger_right < danger_left else 50.0
    return None  # no evasion needed

def _inject_bot_readings(ls, px, py, yaw_deg, t_now, max_range=40.0):
    """Inject dynamic-bot positions as synthetic laser readings.

    The physical laser does not detect the bots (they are not physical models in Gazebo).
    Simulate detection by computing the relative angle and distance in the boat frame.

    Sensor: -90° to +90° (180° total), 5 sectors of 36° each:
      ls[0] = -90° a -54° — starboard (right)
      ls[1] = -54° a -18° — forward-starboard
      ls[2] = -18° a +18° — BOW
      ls[3] = +18° a +54° — forward-port
      ls[4] = +54° a +90° — port (left)
    Bots outside the arc (-90° to +90°) are not injected (stern outside the sensor).
    """
    ls_out = ls.copy()
    for cfg in _BOTS_CFG:
        bx, by = bot_pos(cfg, t_now)
        dist = math.sqrt((bx - px)**2 + (by - py)**2)
        if dist < max_range:
            world_angle = math.degrees(math.atan2(by - py, bx - px))
            # Angle relative to the bow: 0=bow, +90=port (left), -90=starboard (right)
            rel_angle = world_angle - yaw_deg
            rel_angle = (rel_angle + 180) % 360 - 180  # normaliza -180..+180
            # Only inject if within the sensor arc (-90° to +90°)
            if -90.0 <= rel_angle <= 90.0:
                # sector: -90°→0, +90°→4 (36° per sector)
                sector = int((rel_angle + 90.0) / 36.0)
                sector = max(0, min(4, sector))
                ls_out[sector] = min(ls_out[sector], dist)
    return ls_out

def ctrl_astar(obs, ls, step, wp_idx, wp, state, px, py, t_now=0.0):
    """Faithful to the original pidController(reactive=False) + avoid_obstacles():
    - A* plans directly to WAYPOINTS[-1]=(100, 0) (same as the original, which went to (100, 0))
    - WPM moved to the lookahead → obs[1] points to the lookahead on the next step
    - PID on obs[1] (bearing via plugin, same as the original)
    - epwr=3 (same as the original: 'constant propulsion')
    - Reactive evasion with a 6-step sticky hold to avoid immediate re-engagement
    - Dynamic bots included as temporary obstacles in A* (via t_now)"""

    goal = WAYPOINTS[-1]   # (100, 0) — same as the original

    # ── Sticky evasion: keep the evasion direction for 6 steps after the trigger ─────
    # Without the sticky hold, the boat evades and immediately returns to course, hitting the bot
    # that is still in the same place.
    if state.get('evade_n', 0) > 0:
        state['evade_n'] -= 1
        return 90.0, state['evade_dir'], 3, state

    evade_rud = _reactive_evade(ls)
    if evade_rud is not None:
        state['evade_dir'] = evade_rud
        state['evade_n'] = 6
        state['evading'] = True
        return 90.0, evade_rud, 3, state
    state['evading'] = False

    # ── A* with dynamic obstacles (nearby bots) ──────────────────────────
    bot_tmp  = _get_bot_obstacles(t_now, px, py, radius=28.0)
    near_bot = len(bot_tmp) > 0
    # Replan more often when bots are close (every 5 steps instead of 50)
    replan_freq = 5 if near_bot else 50
    replan = ('path' not in state or not state['path'] or step % replan_freq == 1)
    if replan:
        all_obs = list(OBSTACLES) + bot_tmp
        # Larger margin around bots (5 m) than around static obstacles (3 m)
        grid = _astar_grid(all_obs, margin=5 if near_bot else 3)
        state['path'] = _astar(grid, (max(0, px), py), goal)
        state['pi'] = state['pe'] = 0.0; state['pt'] = 0

    # ── Pure pursuit: 15 m lookahead — the WPM is moved to the lookahead in _run_boat ──
    tx, ty, state['pt'] = _nearest_path_point_ahead(
        state['path'], state['pt'], px, py, lookahead=15.0)
    if tx > px - 2.0:
        state['lookahead'] = (tx, ty)

    # ── PID on obs[1] (bearing to the WPM = lookahead, same as the original) ─────────
    rudder, state['pi'], state['pe'] = _pid_rudder(
        0.0, float(obs[1]), state.get('pi', 0.0), state.get('pe', 0.0))

    return 90.0, rudder, 3, state   # epwr=3 same as the original

def ctrl_astar_rp(obs, ls, step, wp_idx, wp, state, px, py, t_now=0.0):
    """A*(RP)+PID — A* with sensor-driven replanning (baseline).

    Difference vs ctrl_astar: keeps a dynamic map 'dyn_obs' that grows when the
    the laser detects something new (not in OBSTACLES). Trigger immediate replanning
    when an unknown obstacle is discovered. If replanning fails, keep the previous plan.
    Sticky reactive evasion (6 steps) is the fallback for imminent threats.
    Dynamic bots included as temporary obstacles in A* (via t_now)."""

    REPLAN_DIST    = 7.0   # narrow window: only imminent obstacles, not other boats
    MIN_LASER      = 4.0   # ignore the own hull
    MIN_DIST_SELF  = 8.0   # wider exclusion zone (covers adjacent boats)
    COOLDOWN       = 8
    LASER_RAYS     = 720
    FRONT          = slice(LASER_RAYS // 4, 3 * LASER_RAYS // 4)

    goal = WAYPOINTS[-1]

    # ── Initialisation ──────────────────────────────────────────────────────────
    if 'dyn_obs' not in state:
        state.update({'dyn_obs': set(), 'path': [], 'pt': 0,
                      'pi': 0.0, 'pe': 0.0, 'last_rp': -99, 'n_rp': 0})

    # ── Sticky evasion: keep the evasion direction for 6 steps after the trigger ─────
    if state.get('evade_n', 0) > 0:
        state['evade_n'] -= 1
        return 90.0, state['evade_dir'], 3, state

    evade = _reactive_evade(ls)
    if evade is not None:
        state['evade_dir'] = evade
        state['evade_n'] = 6
        state['evading'] = True
        return 90.0, evade, 3, state
    state['evading'] = False

    # ── Detect new obstacles with the laser (front sector) ──────────────────
    front   = ls[FRONT] if len(ls) >= LASER_RAYS else ls
    min_f   = float(front.min()) if len(front) else 40.0
    new_obs = False

    if MIN_LASER < min_f < REPLAN_DIST and (step - state['last_rp']) >= COOLDOWN:
        rel    = int(np.argmin(front))
        dist_o = float(front[rel])
        hdg    = math.atan2(goal[1] - py, goal[0] - px) - math.radians(float(obs[1]))
        ang    = hdg + math.radians((rel / max(len(front), 1) - 0.5) * 180.0)
        ox_e   = int(round(px + dist_o * math.cos(ang)))
        oy_e   = int(round(py + dist_o * math.sin(ang)))
        d_self = math.sqrt((ox_e - px)**2 + (oy_e - py)**2)
        # Only record obstacles well AHEAD (px+8 m) — removes false positives from other boats
        is_ahead  = ox_e > px + 8.0
        # 6 m margin to recognise ALREADY known obstacles (OBSTACLES static list)
        is_known  = any(abs(ox_e - kx) <= 6 and abs(oy_e - ky) <= 6 for kx, ky in OBSTACLES)
        if d_self > MIN_DIST_SELF and is_ahead and not is_known and (ox_e, oy_e) not in state['dyn_obs']:
            cells = {(ox_e+dx, oy_e+dy) for dx in range(-3,4) for dy in range(-3,4)}
            state['dyn_obs'] |= cells
            all_obs = list(OBSTACLES) + list(state['dyn_obs'])
            grid    = _astar_grid(all_obs, margin=2)
            new_path = _astar(grid, (max(0, int(px)), int(py)), goal)
            state['last_rp'] = step
            if new_path:
                state['path'] = new_path; state['pt'] = 0
                state['pi'] = state['pe'] = 0.0
                state['n_rp'] += 1
                new_obs = True
                print(f"  [ASTAR_RP] Replan #{state['n_rp']} step={step} "
                      f"obs@({ox_e},{oy_e}) → {len(new_path)} wps")
            else:
                state['dyn_obs'] -= cells  # revert the suspect obstacle

    # ── Initial or periodic plan (static + dynamic obstacles + bots) ───
    bot_tmp  = _get_bot_obstacles(t_now, px, py, radius=28.0)
    near_bot = len(bot_tmp) > 0
    replan_freq = 5 if near_bot else 80
    if not state['path'] or (step % replan_freq == 1 and not new_obs):
        all_obs = list(OBSTACLES) + list(state['dyn_obs']) + bot_tmp
        grid = _astar_grid(all_obs, margin=5 if near_bot else 3)
        state['path'] = _astar(grid, (max(0, int(px)), int(py)), goal)
        state['pt'] = 0; state['pi'] = state['pe'] = 0.0

    # ── Pure-pursuit lookahead 15m ────────────────────────────────────────────
    tx, ty, state['pt'] = _nearest_path_point_ahead(
        state['path'], state['pt'], px, py, lookahead=15.0)
    if tx > px - 2.0:
        state['lookahead'] = (tx, ty)

    rudder, state['pi'], state['pe'] = _pid_rudder(
        0.0, float(obs[1]), state['pi'], state['pe'])

    return 90.0, rudder, 3, state

def ctrl_aco(obs, ls, step, wp_idx, wp, state, px, py, t_now=0.0):
    """Faithful to the original aco_pid.py:
    ACO plans a path to (100, 0), 12 m pure pursuit, PID on obs[1].
    WPM moved to the lookahead → obs[1] points to the lookahead on the next step.
    Corrected reactive evasion: uses _reactive_evade (direction based on free space)."""

    goal = WAYPOINTS[-1]   # (100,0)

    # ── Sticky evasion with direction based on free space ─────────────────────
    if state.get('evade_n', 0) > 0:
        state['evade_n'] -= 1
        return 0.0, state['evade_dir'], 2, state

    min_distance = float(ls.min())
    if min_distance < 12.0:
        state['evading'] = True
        evade_rud = _reactive_evade(ls) or 60.0
        state['evade_dir'] = evade_rud
        state['evade_n'] = 6
        return 0.0, evade_rud, 2, state
    if min_distance < 15.5:
        state['evading'] = True
        evade_rud = _reactive_evade(ls) or 30.0
        state['evade_dir'] = evade_rud
        state['evade_n'] = 3
        return 0.0, evade_rud, 1, state
    state['evading'] = False

    # ── ACO path planning with bots as temporary obstacles ───────────────
    bot_tmp  = _get_bot_obstacles(t_now, px, py, radius=28.0)
    near_bot = len(bot_tmp) > 0
    replan_freq = 10 if near_bot else 120
    replan = ('path' not in state or not state['path'] or step % replan_freq == 1)
    if replan:
        all_obs = list(OBSTACLES) + bot_tmp
        state['path'] = _aco_path((max(0, px), py), goal, all_obs,
                                   n_ants=100, n_iter=100)  # same as aco_core.py NUM_ANTS/MAX_ITERATIONS
        state['pi'] = state['pe'] = 0.0; state['pt'] = 0

    # ── Pure-pursuit: lookahead 12m ────────────────────────────────────────────
    tx, ty, state['pt'] = _nearest_path_point_ahead(
        state['path'], state['pt'], px, py, lookahead=12.0)
    if tx > px - 2.0:
        state['lookahead'] = (tx, ty)

    # ── Dynamic boom + PID on obs[1] (bearing to the WPM = lookahead) ────────────
    abs_wind = abs(float(obs[4])) if len(obs) > 4 else 0.0
    bang = abs((abs_wind / 2) - 90.0)
    epwr = 5 if (abs_wind > 150 and abs_wind < 180) else 2

    rang, state['pi'], state['pe'] = _pid_rudder(
        0.0, float(obs[1]), state.get('pi', 0.0), state.get('pe', 0.0))

    if float(obs[0]) < 10 and epwr < 0:
        epwr = 2

    return bang, rang, epwr, state

def _make_hrc_v3_ctrl(model, dmax=DMAX):
    """HRC v3: 12 observations (boom included at [5]), 3 actions [boom, rudder, motor].
    Faithful to testModel2 of hrc_implicit.py: robs[:12], action=[boom,rud,mot]."""
    def ctrl(obs, ls, step, wp_idx, wp, state, px, py, t_now=0.0):
        laser_dist = float(ls.min()) if np.any(ls > 0) else 40.0
        robs = np.zeros(12, dtype=np.float32)
        robs[0] = 2*(obs[0]/dmax)-1
        robs[1] = obs[1]/180.0
        robs[2] = obs[2]/10.0
        robs[3] = obs[3]/15.0 - 1
        robs[4] = obs[4]/180.0
        robs[5] = (obs[5]/45.0)-1 if len(obs)>5 else 0
        robs[6] = obs[6]/60.0     if len(obs)>6 else 0
        robs[7] = obs[7]/5.0      if len(obs)>7 else 0
        robs[8] = obs[8]/180.0    if len(obs)>8 else 0
        robs[9] = laser_dist / 20.0 - 1
        robs[10] = 0.0
        robs[11] = 0.0
        action, _ = model.predict(robs, deterministic=True)
        boom   = (float(action[0]) + 1) * 45.0   # [-1,1] → [0°, 90°]
        rudder = float(action[1]) * 60.0
        motor  = int(round(float(action[2]) * 5))
        return boom, rudder, motor, state
    return ctrl

def _make_hrc_ctrl(model, sail_fn, dmax=DMAX):
    def ctrl(obs, ls, step, wp_idx, wp, state, px, py, t_now=0.0):
        # No reactive evasion — PPO learned to avoid obstacles via robs[9] (laser distance).
        # Faithful to testModel2() of hrc_fuzzy.py.
        laser_dist = float(ls.min()) if np.any(ls > 0) else 40.0

        robs = np.zeros(12, dtype=np.float32)
        robs[0] = 2*(obs[0]/dmax)-1
        robs[1] = obs[1]/180.0
        robs[2] = obs[2]/10.0
        robs[3] = obs[3]/15.0 - 1
        robs[4] = obs[4]/180.0
        robs[5] = (obs[5]/45.0)-1 if len(obs)>5 else 0
        robs[6] = obs[6]/60.0     if len(obs)>6 else 0
        robs[7] = obs[7]/5.0      if len(obs)>7 else 0
        robs[8] = obs[8]/180.0    if len(obs)>8 else 0
        robs[9] = laser_dist / 20.0 - 1     # dzones[0] = min(laser_scan)
        robs[10] = 0.0                       # ocean current X (no current in the race)
        robs[11] = 0.0                       # ocean current Y

        robs_11 = np.concatenate([robs[:5], robs[6:]])  # remove index 5 (boom)
        action, _ = model.predict(robs_11, deterministic=True)

        boom   = sail_fn(float(obs[4])) if sail_fn else 30.0
        rudder = float(action[0]) * 60.0
        motor  = int(round(float(action[1]) * 5))   # PPO decides the motor — no override

        return boom, rudder, motor, state
    return ctrl

# ═══════════════════════════════════════════════════════════════════════════════
#  HELPERS GAZEBO
# ═══════════════════════════════════════════════════════════════════════════════

def _hex_to_rgb01(hex_color):
    h = hex_color.lstrip('#')
    return tuple(int(h[i:i+2], 16)/255.0 for i in (0, 2, 4))

def _obs_sdf(name, radius=0.8):
    return f"""<?xml version="1.0"?>
<sdf version="1.5">
  <model name="{name}">
    <static>true</static>
    <link name="link">
      <collision name="c">
        <geometry><cylinder><radius>{radius}</radius><length>3.0</length></cylinder></geometry>
      </collision>
      <visual name="v">
        <geometry><cylinder><radius>{radius}</radius><length>3.0</length></cylinder></geometry>
        <material><ambient>0.15 0.15 0.15 1</ambient><diffuse>0.25 0.25 0.25 1</diffuse></material>
      </visual>
    </link>
  </model>
</sdf>"""

def _wpm_sdf(name, r, g, b):
    """Coloured buoy per boat — marks the next WP. static=true: it does not sink."""
    return f"""<?xml version="1.0"?>
<sdf version="1.5">
  <model name="{name}">
    <static>true</static>
    <link name="link">
      <visual name="sphere">
        <pose>0 0 2.0 0 0 0</pose>
        <geometry><sphere><radius>1.5</radius></sphere></geometry>
        <material>
          <ambient>{r:.3f} {g:.3f} {b:.3f} 1</ambient>
          <diffuse>{r:.3f} {g:.3f} {b:.3f} 1</diffuse>
          <emissive>{r*.5:.3f} {g*.5:.3f} {b*.5:.3f} 1</emissive>
        </material>
      </visual>
      <visual name="pole">
        <pose>0 0 0 0 0 0</pose>
        <geometry><cylinder><radius>0.12</radius><length>4.0</length></cylinder></geometry>
        <material><ambient>0.85 0.85 0.85 1</ambient></material>
      </visual>
    </link>
  </model>
</sdf>"""

def _course_wp_sdf(name):
    """Permanent golden buoy — marks the course WP positions for all boats."""
    return f"""<?xml version="1.0"?>
<sdf version="1.5">
  <model name="{name}">
    <static>true</static>
    <link name="link">
      <visual name="sphere">
        <pose>0 0 2.5 0 0 0</pose>
        <geometry><sphere><radius>1.2</radius></sphere></geometry>
        <material>
          <ambient>1.0 0.85 0.0 1</ambient>
          <diffuse>1.0 0.85 0.0 1</diffuse>
          <emissive>0.4 0.34 0.0 1</emissive>
        </material>
      </visual>
      <visual name="pole">
        <pose>0 0 0.5 0 0 0</pose>
        <geometry><cylinder><radius>0.15</radius><length>5.0</length></cylinder></geometry>
        <material><ambient>0.95 0.95 0.95 1</ambient></material>
      </visual>
    </link>
  </model>
</sdf>"""

def _make_flag_resources(tag, label, r, g, b):
    """Generate a PNG with the algorithm name + an OGRE .material script in /tmp/race_flags/.
    Return the directory and the material name for use in the SDF."""
    from PIL import Image, ImageDraw, ImageFont
    mat_dir = "/tmp/race_flags"
    os.makedirs(mat_dir, exist_ok=True)
    W, H = 512, 128
    cr, cg, cb = int(r*220), int(g*220), int(b*220)
    img = Image.new("RGBA", (W, H), (cr, cg, cb, 230))
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype(
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 52)
    except Exception:
        font = ImageFont.load_default()
    bbox = draw.textbbox((0, 0), label, font=font)
    tw, th = bbox[2]-bbox[0], bbox[3]-bbox[1]
    draw.text(((W-tw)//2, (H-th)//2), label, fill=(255, 255, 255, 255), font=font)
    img.save(os.path.join(mat_dir, f"flag_{tag}.png"))
    mat_name = f"FlagLabel_{tag}"
    with open(os.path.join(mat_dir, f"flag_{tag}.material"), "w") as f:
        f.write(f"material {mat_name}\n{{\n    technique\n    {{\n        pass\n"
                f"        {{\n            ambient 1 1 1 1\n            diffuse 1 1 1 1\n"
                f"            texture_unit\n            {{\n"
                f"                texture flag_{tag}.png\n"
                f"                filtering trilinear\n"
                f"            }}\n        }}\n    }}\n}}\n")
    return mat_dir, mat_name

def _flag_sdf(name, r, g, b, label, tag):
    """SDF: coloured sphere + plate with a PNG texture of the algorithm name.
    No <text> geometry (it causes a silent failure in Gazebo 11 spawn_sdf_model)."""
    mat_dir, mat_name = _make_flag_resources(tag, label, r, g, b)
    return f"""<?xml version="1.0"?>
<sdf version="1.6">
  <model name="{name}">
    <static>true</static>
    <link name="link">
      <visual name="sphere">
        <pose>0 0 0.7 0 0 0</pose>
        <geometry><sphere><radius>0.7</radius></sphere></geometry>
        <material>
          <ambient>{r:.3f} {g:.3f} {b:.3f} 1</ambient>
          <diffuse>{r:.3f} {g:.3f} {b:.3f} 1</diffuse>
          <emissive>{r*0.6:.3f} {g*0.6:.3f} {b*0.6:.3f} 1</emissive>
          <specular>0.4 0.4 0.4 1</specular>
        </material>
      </visual>
      <visual name="label_board">
        <pose>0 0 2.2 0 0 0</pose>
        <geometry><box><size>3.2 0.04 0.75</size></box></geometry>
        <material>
          <script>
            <uri>file://{mat_dir}/</uri>
            <name>{mat_name}</name>
          </script>
        </material>
      </visual>
    </link>
  </model>
</sdf>"""

def _spawn_sdf(name, sdf_str, x, y, z=0.5):
    import rospy
    from gazebo_msgs.srv import SpawnModel
    from geometry_msgs.msg import Pose
    rospy.wait_for_service("/gazebo/spawn_sdf_model", timeout=10)
    srv = rospy.ServiceProxy("/gazebo/spawn_sdf_model", SpawnModel)
    p = Pose(); p.position.x = x; p.position.y = y; p.position.z = z
    p.orientation.w = 1
    try:
        r = srv(name, sdf_str, "", p, "world")
        if not r.success:
            print(f"  [spawn] {name}: {r.status_message}")
    except Exception as e:
        print(f"  [spawn] {name} error: {e}")

def _move_model(name, x, y, z=2.0):
    """Move a Gazebo model via set_model_state (thread-safe)."""
    import rospy
    from gazebo_msgs.msg import ModelState
    pub = rospy.Publisher("/gazebo/set_model_state", ModelState, queue_size=1, latch=True)
    ms = ModelState()
    ms.model_name = name
    ms.pose.position.x = x; ms.pose.position.y = y; ms.pose.position.z = z
    ms.pose.orientation.w = 1; ms.reference_frame = "world"
    pub.publish(ms)
    time.sleep(0.1)

def _build_boat_urdf(tag, ns):
    """Generate a per-boat URDF: laser topic and waypoint marker."""
    tmp = f"/tmp/race_{tag}.urdf"
    ret = subprocess.run(f"xacro {XACRO_FILE} -o {tmp}",
                         shell=True, capture_output=True, text=True)
    if ret.returncode != 0:
        raise RuntimeError(f"xacro failed for {tag}:\n{ret.stderr}")
    with open(tmp) as f:
        urdf = f.read()
    urdf = urdf.replace('/eboat/laser/scan', f'/{ns}/laser/scan')
    urdf = urdf.replace('<way_point>wayPointMarker</way_point>',
                        f'<way_point>wpm_{tag}</way_point>')
    return urdf

def _spawn_boat(ns, y0, urdf, x0=0.0):
    import rospy
    from gazebo_msgs.srv import SpawnModel
    from geometry_msgs.msg import Pose
    rospy.wait_for_service("/gazebo/spawn_urdf_model", timeout=15)
    srv = rospy.ServiceProxy("/gazebo/spawn_urdf_model", SpawnModel)
    p = Pose(); p.position.x = x0; p.position.y = y0; p.position.z = 0.1
    p.orientation.w = 1
    try:
        r = srv(ns, urdf, ns, p, "world")
        ok = "OK" if r.success else r.status_message
        print(f"  [spawn] {ns} @ x={x0:+.1f} y={y0:+.1f}: {ok}")
        return r.success
    except Exception as e:
        print(f"  [spawn] {ns}: {e}"); return False

# ═══════════════════════════════════════════════════════════════════════════════
#  CONTROL THREAD OF EACH BOAT
# ═══════════════════════════════════════════════════════════════════════════════

def _run_boat(boat, ctrl_fn, result_dict, stop_evt, other_boat_names=None):
    """Run the control loop of one boat in its own thread."""
    if other_boat_names is None:
        other_boat_names = []
    import rospy
    from std_msgs.msg    import Float32, Int16, Float32MultiArray
    from sensor_msgs.msg import LaserScan
    from geometry_msgs.msg import Point
    from gazebo_msgs.srv import GetModelState, SetModelState
    from gazebo_msgs.msg import ModelState

    tag = boat['tag']
    ns  = boat['name']
    # Extracted before the publishers so that the conditional block can use it
    wpm_fixed  = boat.get('wpm_fixed', False)
    hrc_target = WAYPOINTS[-1]   # (100, 0)

    # Control publishers
    boom_pub   = rospy.Publisher(f"/{ns}/control_interface/sail",       Float32, queue_size=1)
    rudder_pub = rospy.Publisher(f"/{ns}/control_interface/rudder",     Float32, queue_size=1)
    motor_pub  = rospy.Publisher(f"/{ns}/control_interface/propulsion", Int16,   queue_size=1)
    # Single publisher for flags, WPM and set_model_state in general
    model_state_pub = rospy.Publisher("/gazebo/set_model_state", ModelState, queue_size=5)
    time.sleep(0.5)

    # Laser scan: 180° sensor (-90° to +90°), 720 rays, 5 sectors of 36° each.
    #   laser[0] = raios[0:144]    = -90° a -54° = starboard (right)
    #   laser[1] = raios[144:288]  = -54° a -18° = forward-starboard
    #   laser[2] = raios[288:432]  = -18° a +18° = BOW (front)
    #   laser[3] = raios[432:576]  = +18° a +54° = forward-port
    #   laser[4] = raios[576:720]  = +54° a +90° = port (left)
    laser = [np.full(5, 40.0)]
    def _lcb(msg):
        d = np.asarray(msg.ranges, dtype=np.float32)
        # inf → range_max (no obstacle detected)
        d[np.isinf(d)] = msg.range_max
        # 0 → 0.5 m: Gazebo returns 0 when the laser is INSIDE a solid
        # (boat touching the cylinder with the laser 2.2 m ahead, cylinder radius=0.8 m).
        # Treating it as 0.5 m keeps the "obstacle extremely close" signal
        # without letting ls.min()=0 confuse divisions or normalisations.
        d[d == 0] = 0.5
        n = len(d)
        step = max(1, n // 5)
        laser[0] = np.array([d[i*step : (i+1)*step].min() for i in range(5)])
    rospy.Subscriber(f"/{ns}/laser/scan", LaserScan, _lcb)

    # Wait for the first valid scan before starting the loop (same as the HR-C controllers).
    # Ensure the boat does not sail on default 40 m readings.
    print(f"  [{tag}] Waiting for laser /{ns}/laser/scan...")
    try:
        _first = rospy.wait_for_message(f"/{ns}/laser/scan", LaserScan, timeout=60)
        _lcb(_first)   # preenche laser[0] imediatamente
        print(f"  [{tag}] Laser OK — min={laser[0].min():.1f}m")
    except Exception as e:
        print(f"  [{tag}] WARNING: laser timeout ({e}), using 40 m as default")

    # get/set model state
    rospy.wait_for_service("/gazebo/get_model_state", timeout=15)
    get_state = rospy.ServiceProxy("/gazebo/get_model_state", GetModelState)
    rospy.wait_for_service("/gazebo/set_model_state", timeout=15)
    set_state = rospy.ServiceProxy("/gazebo/set_model_state", SetModelState)

    # ── Dedicated thread: moves the flag at 20 Hz through a service (independent of the loop) ──
    _flag_xy = [boat.get('x0', 0.0), boat.get('y0', 0.0)]

    def _flag_tracker():
        from gazebo_msgs.msg import ModelState as _MS
        rate = rospy.Rate(20)
        while not stop_evt.is_set() and not rospy.is_shutdown():
            ms = _MS()
            ms.model_name      = f"flag_{tag}"
            ms.pose.position.x = _flag_xy[0]
            ms.pose.position.y = _flag_xy[1]
            ms.pose.position.z = 5.5
            ms.pose.orientation.w = 1.0
            ms.reference_frame = "world"
            try:
                set_state(ms)
            except Exception:
                pass
            rate.sleep()

    _flag_th = threading.Thread(target=_flag_tracker, daemon=True)
    _flag_th.start()
    # ──────────────────────────────────────────────────────────────────────────

    wp_idx = 0
    path_state = {}
    trajectory = []
    t_start = time.time()
    prev_collided = False     # to detect a new collision immediately

    print(f"  [{tag}] >>> LARGADA!")

    for step in range(MAX_STEPS):
        if stop_evt.is_set() or rospy.is_shutdown():
            break

        # Observations
        try:
            obs_msg = rospy.wait_for_message(
                f"/{ns}/mission_control/observations",
                Float32MultiArray, timeout=15)
            obs = np.array(obs_msg.data, dtype=np.float32)
        except Exception as e:
            print(f"  [{tag}] obs timeout step={step}: {e}"); break

        ls = laser[0].copy()

        # Position + true yaw from the quaternion (needed before the laser filter)
        try:
            gs = get_state(ns, "world")
            px, py = gs.pose.position.x, gs.pose.position.y
            q = gs.pose.orientation
            yaw_rad = math.atan2(2*(q.w*q.z + q.x*q.y),
                                 1 - 2*(q.y**2 + q.z**2))
            path_state['yaw'] = math.degrees(yaw_rad)
        except:
            px = float(obs[9])  if len(obs) > 10 else 0.0
            py = float(obs[10]) if len(obs) > 10 else 0.0
        _flag_xy[0] = px   # the flag thread reads this at 20 Hz
        _flag_xy[1] = py

        # ── Filter other race boats from the laser ─────────────────────────
        # Remove other race boats from the laser readings for all
        # algorithms. None of them was trained/designed for multi-vessel traffic.
        # This replicates the condition of the individual tests (1 boat per simulation).
        for _oname in other_boat_names:
            try:
                _os = get_state(_oname, "world")
                _bx = _os.pose.position.x; _by = _os.pose.position.y
                _dx = _bx - px; _dy = _by - py
                _dist = math.sqrt(_dx**2 + _dy**2)
                if _dist > 40.0:
                    continue
                _world_ang = math.degrees(math.atan2(_dy, _dx))
                _rel_ang   = ((_world_ang - path_state.get('yaw', 0.0)) + 180) % 360 - 180
                if not (-90.0 <= _rel_ang <= 90.0):
                    continue
                _sector = int((_rel_ang + 90.0) / 36.0)
                _sector = max(0, min(4, _sector))
                if ls[_sector] < _dist + 3.0:
                    ls[_sector] = 40.0
            except Exception:
                pass

        t_now = time.time() - t_start

        # Bots are SDF static=true models in Gazebo: the physical laser already detects them.
        # No need to inject synthetic readings — the real laser reflects the bots.

        # HR-C: obs[0]/obs[1] always point to (100, 0) — the PPO model is unchanged.
        # All boats: current gate = WAYPOINTS[wp_idx] (they must pass both WPs).
        if wpm_fixed:
            tx, ty = hrc_target
            dx_t, dy_t = tx - px, ty - py
            true_dist = math.sqrt(dx_t**2 + dy_t**2)
            world_angle_to_tgt = math.degrees(math.atan2(dy_t, dx_t))
            yaw_deg = path_state.get('yaw', 0.0)
            bearing = ((world_angle_to_tgt - yaw_deg) + 180) % 360 - 180
            obs = obs.copy()
            obs[0] = float(true_dist)
            obs[1] = float(bearing)
        # Race gate: same for all boats (sequential WP required)
        wp = WAYPOINTS[wp_idx]
        dist_wp = math.sqrt((px-wp[0])**2 + (py-wp[1])**2)

        # Control
        boom, rudder, motor, path_state = ctrl_fn(
            obs, ls, step, wp_idx, wp, path_state, px, py, t_now)

        # ── Stuck escape: only for A*/ACO (wpm_fixed=False) ──────────────────
        # HR-C v4/v5 were trained with PPO — do not override their motor/rudder.
        if not wpm_fixed:
            _prev_xy = path_state.get('_prev_xy', (px, py))
            _stuck_n = path_state.get('_stuck_n', 0)
            if math.sqrt((px - _prev_xy[0])**2 + (py - _prev_xy[1])**2) < 0.3:
                _stuck_n += 1
            else:
                _stuck_n = 0
            path_state['_prev_xy'] = (px, py)
            path_state['_stuck_n'] = _stuck_n
            if _stuck_n >= 5:
                motor = -3
                # Turn toward the side with MORE free space (moves away from the obstacle,
                # does not reverse the previous rudder, which may point toward the same obstacle)
                ls_right = float(ls[0]) + float(ls[1])  # starboard
                ls_left  = float(ls[3]) + float(ls[4])  # port
                rudder = 60.0 if ls_right < ls_left else -60.0
                if _stuck_n % 20 == 5:
                    print(f"  [{tag}] ↩ STUCK-ESCAPE step={step} n={_stuck_n} "
                          f"rud={'porto' if rudder>0 else 'estr'}")
        # ─────────────────────────────────────────────────────────────────────

        boom_pub.publish(Float32(data=float(boom)))
        rudder_pub.publish(Float32(data=float(rudder)))
        motor_pub.publish(Int16(data=int(motor)))

        # A*: the WPM follows the lookahead of the A* path (= original avoid_obstacles);
        # ACO: WPM at the current WP (= original).
        if not wpm_fixed:
            if 'lookahead' in path_state:
                lx, ly = path_state['lookahead']
            else:
                lx, ly = wp
            _ms = ModelState()
            _ms.model_name = f"wpm_{tag}"
            _ms.pose.position.x = float(lx)
            _ms.pose.position.y = float(ly)
            _ms.pose.position.z = 2.0
            _ms.pose.orientation.w = 1.0
            _ms.reference_frame = "world"
            model_state_pub.publish(_ms)

        # Collision — only the Euclidean distance to obstacles/bots.
        # Does NOT use the laser: the laser detects other race boats as obstacles
        # (false positives since the sensor was enabled with eboat4.urdf.xacro).
        collided  = False
        coll_type = ""
        if not collided:
            # Real collision = the hull touched the obstacle.
            # Obstacle radius=0.8 m + boat half-width≈1.0 m → contact at 1.8 m.
            for ox, oy in OBSTACLES:
                if math.sqrt((px-ox)**2+(py-oy)**2) < 1.8:
                    collided = True; coll_type = "obstacle"; break
        if not collided:
            # Bot: 4×1.8 m collision box → contact at ~2.5 m centre to centre
            for cfg in _BOTS_CFG:
                bx, by = bot_pos(cfg, t_now)
                if math.sqrt((px-bx)**2+(py-by)**2) < 2.5:
                    collided = True; coll_type = "bot"; break
        # Print immediately on the first detection
        if collided and not prev_collided:
            print(f"  [{tag}] ✗ COLLISION [{coll_type}] step={step} pos=({px:.1f},{py:.1f})")
        prev_collided = collided

        trajectory.append({
            'step': step, 'time': t_now,
            'x': px, 'y': py,
            'dist_wp': dist_wp,
            'surge':      float(obs[2]) if len(obs)>2 else 0,
            'wind_speed': float(obs[3]) if len(obs)>3 else WIND_KN,
            'wind_angle': float(obs[4]) if len(obs)>4 else 0,
            'boom': float(boom), 'rudder': float(rudder), 'motor': float(motor),
            'laser_min': float(ls.min()),
            'wp_idx': wp_idx, 'collision': int(collided),
            'coll_type': coll_type, 'algo': tag,
        })

        # Advance the gate — pass within the radius OR cross the WP X line within ±20 m in Y.
        # Boats starting far from y=0 cross x=70 at y≈-7 (outside the 5 m radius)
        # but still within a reasonable width of the course.
        gate_ok = dist_wp <= WP_RADIUS or (px >= wp[0] and abs(py - wp[1]) <= 20.0)
        if gate_ok:
            print(f"  [{tag}] ★ WP{wp_idx+1}/{len(WAYPOINTS)} reached "
                  f"(step={step}, {t_now:.1f}s)")
            wp_idx += 1
            if not wpm_fixed:
                # A*/ACO: reset the path state and move the marker to the next WP
                yaw_saved = path_state.get('yaw')
                path_state = {}
                if yaw_saved is not None:
                    path_state['yaw'] = yaw_saved
                if wp_idx < len(WAYPOINTS):
                    _move_model(f"wpm_{tag}",
                                WAYPOINTS[wp_idx][0], WAYPOINTS[wp_idx][1])
            if wp_idx >= len(WAYPOINTS):
                print(f"  [{tag}] ✓ CURSO COMPLETO em {step} steps / {t_now:.1f}s")
                break

        if step % 20 == 0:
            print(f"  [{tag}] s={step:3d} WP{wp_idx+1}/{len(WAYPOINTS)} "
                  f"d={dist_wp:5.1f}m boom={boom:4.0f}° rud={rudder:5.1f}° "
                  f"col={'YES' if collided else 'no'} motor={motor} ls={ls.min():.1f}m")

    df = pd.DataFrame(trajectory)
    if not df.empty:
        _dual_save_csv(df, f"race_{tag}.csv")
    result_dict[tag] = df
    print(f"  [{tag}] Finalizado ({len(df)} steps, "
          f"{int(df['collision'].sum()) if not df.empty else 0} collisions)")

# ═══════════════════════════════════════════════════════════════════════════════
#  PLOT GENERATION
# ═══════════════════════════════════════════════════════════════════════════════

def _bot_traj(n_steps, dt=0.5):
    bots = []
    for cfg in _BOTS_CFG:
        xs, ys = [], []
        for s in range(n_steps):
            x, y = bot_pos(cfg, s*dt)
            xs.append(x); ys.append(y)
        bots.append((xs, ys))
    return bots

def generate_race_plots(dfs):
    n_steps = max(len(df) for df in dfs.values()) if dfs else 100
    bot_traj = _bot_traj(n_steps)

    # ── 1. TRAJECTORY MAP ────────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(18, 10))
    fig.suptitle("Autonomous Navigation Race — Simultaneous Trajectories\n"
                 f"{WIND_KN:.0f} kn Tailwind | 2 Waypoints | Static Obstacles + Dynamic Bots",
                 fontsize=13, fontweight='bold')

    for bx, by in bot_traj:
        ax.plot(bx, by, color='#BDBDBD', lw=0.7, alpha=0.4, zorder=1)

    for ox, oy in OBSTACLES:
        ax.add_patch(Circle((ox, oy), 0.8, color='#424242', alpha=0.85, zorder=3))
        ax.add_patch(Circle((ox, oy), 3.0, color='#424242', alpha=0.08, zorder=2))

    for i, (wx, wy) in enumerate(WAYPOINTS):
        ax.scatter(wx, wy, s=300, marker='*', color='gold', edgecolors='k',
                   linewidths=0.8, zorder=6)
        ax.annotate(f"WP{i+1}", (wx, wy), textcoords="offset points",
                    xytext=(5, 5), fontsize=8, fontweight='bold')

    boat_map = {b['tag']: b for b in BOATS}
    for tag, df in dfs.items():
        b = boat_map.get(tag)
        if b is None or df.empty: continue
        ax.plot(df['x'], df['y'], color=b['color'], lw=2.0, ls=b['ls'],
                label=b['label'], zorder=5, alpha=0.9)
        ax.plot(df['x'].iloc[0], df['y'].iloc[0], 'o', color=b['color'],
                ms=8, zorder=7)
        ax.plot(df['x'].iloc[-1], df['y'].iloc[-1], 's', color=b['color'],
                ms=8, zorder=7)
        coll_df = df[df['coll_type']=='obstacle']   # fixed obstacles only
        if not coll_df.empty:
            ax.scatter(coll_df['x'], coll_df['y'], marker='X', s=120,
                       color=b['color'], edgecolors='k', linewidths=0.7, zorder=8)

    ax.set_xlabel("X (m)"); ax.set_ylabel("Y (m)")
    ax.set_aspect('equal'); ax.grid(True, alpha=0.3)

    from matplotlib.patches import Patch
    legend_extra = [
        Patch(facecolor='#424242', label='Obstacle'),
        plt.scatter([], [], marker='*', color='gold', s=200, label='Waypoint'),
        plt.scatter([], [], marker='X', color='gray', s=100, label='Collision'),
        Line2D([0],[0], color='#BDBDBD', lw=1, label='Dynamic Bots'),
    ]
    ax.legend(handles=ax.get_legend_handles_labels()[0] + legend_extra,
              fontsize=8, loc='upper left', framealpha=0.9)

    plt.tight_layout()
    out = _dual_save_fig("race_trajectories.pdf")
    plt.close(); print(f"Saved: {out}")

    # ── 2. METRICS PER ALGORITHM ──────────────────────────────────────────────
    metric_labels = {
        'dist_wp':   'Distance to WP (m)',
        'boom':      'Boom Angle (°)',
        'rudder':    'Rudder Angle (°)',
        'motor':     'Motor Power',
        'laser_min': 'Min Laser (m)',
        'surge':     'Surge Speed (m/s)',
    }
    metrics = list(metric_labels.keys())
    fig = plt.figure(figsize=(18, 10))
    gs  = gridspec.GridSpec(3, 3, figure=fig, hspace=0.5, wspace=0.35)
    fig.suptitle("Autonomous Navigation Race — Metrics per Algorithm",
                 fontsize=12, fontweight='bold')

    axes = [fig.add_subplot(gs[r,c]) for r in range(2) for c in range(3)]
    for ax, col in zip(axes, metrics):
        for tag, df in dfs.items():
            b = boat_map.get(tag)
            if b is None or df.empty or col not in df.columns: continue
            ax.plot(df['step'], df[col], color=b['color'], lw=1.2, ls=b['ls'], alpha=0.85)
        ax.set_title(metric_labels[col], fontsize=9)
        ax.set_xlabel("Step", fontsize=7)
        ax.grid(True, alpha=0.3); ax.tick_params(labelsize=7)
        if col == 'laser_min':
            ax.axhline(COLL_DIST, color='red', ls='--', lw=1.0, label='Collision threshold')

    ax_leg = fig.add_subplot(gs[2,2]); ax_leg.axis('off')
    handles = [Line2D([0],[0], color=b['color'], ls=b['ls'], lw=2, label=b['label'])
               for b in BOATS if b['tag'] in dfs]
    handles.append(Line2D([0],[0], color='k', marker='X', ls='None', ms=8, label='Collision'))
    ax_leg.legend(handles=handles, fontsize=9, loc='center', framealpha=0.95)

    plt.tight_layout()
    out = _dual_save_fig("race_metrics.pdf")
    plt.close(); print(f"Saved: {out}")

    # ── Helper: actuator effort metrics ──────────────────────────────────────
    def _actuator_effort(arr):
        """Returns (sum_delta, n_reversals, rms_delta) for an angle series."""
        d = np.diff(arr)
        sum_d = float(np.sum(np.abs(d)))
        n_rev = int(np.sum((d[1:] * d[:-1]) < 0)) if len(d) > 1 else 0
        rms_d = float(np.sqrt(np.mean(d**2))) if len(d) > 0 else 0.0
        return sum_d, n_rev, rms_d

    # ── 3. SUMMARY TABLE (with actuator effort for Article 2) ────────────────
    rows = []
    effort_data = {}   # tag → dict of actuator metrics (used in Fig 4 & 5)
    for b in BOATS:
        tag = b['tag']
        if tag not in dfs: continue
        df = dfs[tag]
        wps = int(df['wp_idx'].max()) if not df.empty else 0

        rud_arr  = df['rudder'].values if not df.empty else np.array([])
        boom_arr = df['boom'].values   if not df.empty else np.array([])
        sr, nr, rr = _actuator_effort(rud_arr)
        sb, nb, rb = _actuator_effort(boom_arr)
        effort_data[tag] = dict(
            sum_rud=sr, nrev_rud=nr, rms_rud=rr,
            sum_boom=sb, nrev_boom=nb, rms_boom=rb,
        )

        rows.append({
            'Algorithm':           b['label'],
            'Steps':               len(df),
            'WPs':                 wps,
            'Fin dist (m)':        f"{df['dist_wp'].iloc[-1]:.1f}" if not df.empty else '-',
            'Surge (m/s)':         f"{df['surge'].mean():.2f}"     if not df.empty else '-',
            'Σ|Δrudder| (°)':      f"{sr:.0f}",
            'N_rev rud':           nr,
            'RMS rud (°)':         f"{rr:.1f}",
            'Σ|Δboom| (°)':        f"{sb:.0f}",
            'N_rev boom':          nb,
            'Collisions':          int(df['collision'].sum()) if not df.empty else 0,
        })

    summary = pd.DataFrame(rows)
    _dual_save_csv(summary, "race_summary.csv")
    print("\n" + summary.to_string(index=False))

    fig, ax = plt.subplots(figsize=(20, max(3, len(rows)*0.75+1.5)))
    ax.axis('off')
    tbl = ax.table(cellText=summary.values, colLabels=summary.columns,
                   loc='center', cellLoc='center')
    tbl.auto_set_font_size(False); tbl.set_fontsize(8)
    tbl.auto_set_column_width(list(range(len(summary.columns))))
    col_coll = list(summary.columns).index('Collisions')
    col_rud  = list(summary.columns).index('Σ|Δrudder| (°)')
    for r_idx, row in enumerate(rows):
        if row['Collisions'] > 0:
            tbl[r_idx+1, col_coll].set_facecolor('#FFCDD2')
    nc = [r for r in rows if r['Collisions']==0]
    if nc:
        best = min(nc, key=lambda r: int(r['Steps']))
        br = rows.index(best)
        for c in range(len(summary.columns)):
            tbl[br+1, c].set_facecolor('#C8E6C9')
        # Highlight minimum rudder effort (Article 2 key metric)
        best_rud = min(nc, key=lambda r: float(r['Σ|Δrudder| (°)']))
        br2 = rows.index(best_rud)
        tbl[br2+1, col_rud].set_facecolor('#FFF9C4')
    fig.suptitle("Race Summary — Performance + Actuator Effort  (green=fastest, yellow=least rudder wear)",
                 fontsize=10)
    out = _dual_save_fig("race_summary_table.pdf")
    plt.close(); print(f"Saved: {out}")

    # ── 4. ACTUATOR EFFORT BARS (Article 2 key figure) ───────────────────────
    hrc_tags  = [b['tag'] for b in BOATS
                 if b['tag'] in dfs and b['tag'].startswith('HRC')]
    all_tags  = [b['tag'] for b in BOATS if b['tag'] in dfs]

    if effort_data:
        fig4, axes4 = plt.subplots(1, 3, figsize=(16, 5))
        fig4.suptitle("Actuator Effort Comparison — Rudder  (Article 2: PPO vs Fuzzy vs Poly)\n"
                      "Lower = less mechanical wear",
                      fontsize=12, fontweight='bold')

        metrics_rud = [
            ('sum_rud',  'Σ|Δθ| Rudder (°)', 'Total angular displacement'),
            ('nrev_rud', 'N_rev Rudder',       'Direction reversals (load cycles)'),
            ('rms_rud',  'RMS Δθ Rudder (°)',  'RMS incremental displacement'),
        ]
        for ax4, (key, ylabel, title) in zip(axes4, metrics_rud):
            labels = [boat_map[t]['label'] for t in all_tags if t in effort_data]
            vals   = [effort_data[t][key]  for t in all_tags if t in effort_data]
            colors = [boat_map[t]['color'] for t in all_tags if t in effort_data]
            bars = ax4.bar(labels, vals, color=colors, edgecolor='black', lw=0.8)
            best_i = int(np.argmin(vals))
            bars[best_i].set_edgecolor('gold'); bars[best_i].set_linewidth(3.0)
            for bar, v in zip(bars, vals):
                ax4.text(bar.get_x()+bar.get_width()/2, bar.get_height()*1.02,
                         f"{v:.0f}", ha='center', va='bottom', fontsize=9, fontweight='bold')
            ax4.set_title(title, fontsize=10)
            ax4.set_ylabel(ylabel, fontsize=9)
            ax4.grid(alpha=0.25, axis='y')
            plt.setp(ax4.get_xticklabels(), rotation=20, ha='right', fontsize=8)

        plt.tight_layout()
        out = _dual_save_fig("race_actuator_effort.pdf")
        plt.close(); print(f"Saved: {out}")

        # ── 5. BOOM EFFORT BARS ───────────────────────────────────────────────
        fig5, axes5 = plt.subplots(1, 3, figsize=(16, 5))
        fig5.suptitle("Actuator Effort Comparison — Boom  (Article 2: sail control quality)\n"
                      "Lower = smoother sail trim",
                      fontsize=12, fontweight='bold')

        metrics_boom = [
            ('sum_boom',  'Σ|Δθ| Boom (°)', 'Total boom displacement'),
            ('nrev_boom', 'N_rev Boom',       'Boom reversals'),
            ('rms_boom',  'RMS Δθ Boom (°)',  'Boom RMS displacement'),
        ]
        for ax5, (key, ylabel, title) in zip(axes5, metrics_boom):
            labels = [boat_map[t]['label'] for t in all_tags if t in effort_data]
            vals   = [effort_data[t][key]  for t in all_tags if t in effort_data]
            colors = [boat_map[t]['color'] for t in all_tags if t in effort_data]
            bars = ax5.bar(labels, vals, color=colors, edgecolor='black', lw=0.8)
            best_i = int(np.argmin(vals))
            bars[best_i].set_edgecolor('gold'); bars[best_i].set_linewidth(3.0)
            for bar, v in zip(bars, vals):
                ax5.text(bar.get_x()+bar.get_width()/2, bar.get_height()*1.02,
                         f"{v:.0f}", ha='center', va='bottom', fontsize=9, fontweight='bold')
            ax5.set_title(title, fontsize=10)
            ax5.set_ylabel(ylabel, fontsize=9)
            ax5.grid(alpha=0.25, axis='y')
            plt.setp(ax5.get_xticklabels(), rotation=20, ha='right', fontsize=8)

        plt.tight_layout()
        out = _dual_save_fig("race_boom_effort.pdf")
        plt.close(); print(f"Saved: {out}")

    # ── 6. HRC RUDDER/BOOM TRACES (Article 2: smoothness comparison) ─────────
    hrc_active = [t for t in ['HRC_V3','HRC_V4','HRC_V5'] if t in dfs]
    if len(hrc_active) >= 2:
        fig6, axes6 = plt.subplots(2, 1, figsize=(14, 8), sharex=False)
        fig6.suptitle("HR-C Variants — Actuator Traces Over Time\n"
                      "Article 2: PPO (v3) vs Fuzzy boom (v4) vs Poly boom (v5)",
                      fontsize=12, fontweight='bold')

        for tag in hrc_active:
            b = boat_map[tag]
            df = dfs[tag]
            steps = df['step'].values
            axes6[0].plot(steps, df['rudder'].values,
                          color=b['color'], lw=1.2, ls=b['ls'], label=b['label'], alpha=0.85)
            axes6[1].plot(steps, df['boom'].values,
                          color=b['color'], lw=1.2, ls=b['ls'], label=b['label'], alpha=0.85)

        axes6[0].set_ylabel('Rudder Angle (°)', fontsize=10)
        axes6[0].set_xlabel('Step', fontsize=9)
        axes6[0].axhline(0, color='k', lw=0.5, ls=':')
        axes6[0].legend(fontsize=9); axes6[0].grid(True, alpha=0.3)
        axes6[0].set_title('Rudder — lower variance = less mechanical wear', fontsize=10)

        axes6[1].set_ylabel('Boom Angle (°)', fontsize=10)
        axes6[1].set_xlabel('Step', fontsize=9)
        axes6[1].legend(fontsize=9); axes6[1].grid(True, alpha=0.3)
        axes6[1].set_title('Boom — Fuzzy/Poly should show smoother trim vs pure PPO', fontsize=10)

        plt.tight_layout()
        out = _dual_save_fig("race_hrc_actuator_traces.pdf")
        plt.close(); print(f"Saved: {out}")

    print(f"[race] Run archived at: {RUN_DIR}")

# ═══════════════════════════════════════════════════════════════════════════════
#  KILL PROCESSOS ANTERIORES
# ═══════════════════════════════════════════════════════════════════════════════

def _kill_existing():
    my_pid = os.getpid()
    for pat in ('gzserver', 'gzclient', 'rosmaster', 'roslaunch', 'rosout'):
        subprocess.run(['pkill', '-9', '-f', pat],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    subprocess.run(
        f"ps aux | grep -E 'python.*(esailor|controllers|benchmarks|race)' | grep -v grep "
        f"| awk '{{print $2}}' | grep -v {my_pid} | xargs -r kill -9",
        shell=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    subprocess.run("fuser -k 11311/tcp 2>/dev/null; fuser -k 11411/tcp 2>/dev/null",
                   shell=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    time.sleep(3.0)
    print("[race] Processos anteriores terminados.")

# ═══════════════════════════════════════════════════════════════════════════════
#  MAIN
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    _kill_existing()

    # ── 1. Sobe Gazebo ────────────────────────────────────────────────────────
    print("[race] Starting Gazebo with GUI...")
    _roslaunch = subprocess.Popen(
        ["roslaunch", LAUNCH_FILE, "gui:=true", "paused:=false"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    # ── 2. Wait for the ROS master ─────────────────────────────────────────────────
    import xmlrpc.client
    print("[race] Waiting for ROS master", end="", flush=True)
    deadline = time.time() + 90
    while time.time() < deadline:
        r = subprocess.run(["ps","aux"], capture_output=True, text=True)
        m = re.search(r"rosmaster.*-p\s+(\d+)", r.stdout)
        if m:
            uri = f"http://localhost:{m.group(1)}"
            try:
                c,_,_ = xmlrpc.client.ServerProxy(uri).getSystemState("/race")
                if c==1:
                    os.environ["ROS_MASTER_URI"] = uri
                    print(f" OK (porta {m.group(1)})")
                    break
            except: pass
        print(".", end="", flush=True); time.sleep(2)
    else:
        print("\n[race] Error: ROS master timeout.")
        _roslaunch.terminate(); return

    import rospy
    rospy.init_node("race_node", anonymous=True)

    print("[race] Waiting for Gazebo to initialise...")
    rospy.wait_for_service("/gazebo/spawn_sdf_model", timeout=60)
    rospy.wait_for_service("/gazebo/spawn_urdf_model", timeout=30)
    rospy.wait_for_service("/gazebo/set_model_state", timeout=10)
    time.sleep(2.0)

    # ── 3. Spawn physical obstacles ──────────────────────────────────────────
    print("[race] Spawning obstacles...")
    for i, (ox, oy) in enumerate(OBSTACLES):
        _spawn_sdf(f"obs_{i}", _obs_sdf(f"obs_{i}"), float(ox), float(oy), 1.0)

    # ── 3b. Permanent golden buoys at the 3 course WPs ─────────────────
    print("[race] Spawning course buoys (WP1/2/3)...")
    for i, (wx, wy) in enumerate(WAYPOINTS):
        _spawn_sdf(f"course_wp{i+1}", _course_wp_sdf(f"course_wp{i+1}"),
                   float(wx), float(wy), 0.0)

    # ── 4. Carrega modelos PPO ────────────────────────────────────────────────
    from stable_baselines3 import PPO
    v3_path = (os.path.join(os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")), "models", "hrc_implicit_v3", "best_model.zip"))
    v4_path = (os.path.join(os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")), "models", "hrc_fuzzy_v4", "best_model.zip"))
    v5_path = (os.path.join(os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")), "models", "hrc_polynomial_v5", "best_model.zip"))

    ppo_models = {}
    for tag, path in [("HRC_V3", v3_path), ("HRC_V4", v4_path), ("HRC_V5", v5_path)]:
        if os.path.exists(path):
            ppo_models[tag] = PPO.load(path)
            print(f"  [race] Model {tag} loaded.")
        else:
            print(f"  [race] WARNING: {tag} not found: {path}")

    # ── 5. Carrega sail controllers ───────────────────────────────────────────
    EboatV3_local = EboatV4_local = None
    if ppo_models:
        _espec = importlib.util.spec_from_file_location(
            "eboat_envs_local",
            os.path.join(SCRIPT_DIR, "..", "esailor_gym", "envs", "eboat_envs.py"))
        _emod = importlib.util.module_from_spec(_espec)
        _espec.loader.exec_module(_emod)
        EboatV3_local = _emod.EboatV3_v0
        EboatV4_local = _emod.EboatV4_v0

    # ── 6. Build the control functions ──────────────────────────────────────────
    ctrl_fns = {
        "ASTAR_PID": ctrl_astar,
        "ASTAR_RP":  ctrl_astar_rp,
        "ACO_PID":   ctrl_aco,
    }
    # HRC_V3: 12 observations + 3 actions (boom/rudder/motor) — different format from v4/v5
    if "HRC_V3" in ppo_models:
        ctrl_fns["HRC_V3"] = _make_hrc_v3_ctrl(ppo_models["HRC_V3"])
    if "HRC_V4" in ppo_models and EboatV3_local:
        ctrl_fns["HRC_V4"] = _make_hrc_ctrl(ppo_models["HRC_V4"],
                                              EboatV3_local.fuzzy_sail_control)
    if "HRC_V5" in ppo_models and EboatV4_local:
        ctrl_fns["HRC_V5"] = _make_hrc_ctrl(ppo_models["HRC_V5"],
                                              EboatV4_local.poly_sail_control)

    active_boats = [b for b in BOATS if b['tag'] in ctrl_fns]
    print(f"[race] Active algorithms: {[b['tag'] for b in active_boats]}")

    # ── 7. Generate URDFs and spawn boats + waypoint markers ────────────────
    print("[race] Generating URDFs and spawning boats...")

    # Pre-generate ALL flag PNGs+materials before spawning anything.
    # Reason: when the first flag is loaded, Gazebo/OGRE scans /tmp/race_flags/
    # once and caches the .material files found. If the files are generated
    # just-in-time inside the loop, flags 2-5 point to materials that still
    # did not exist at scan time and appear without text.
    for b in active_boats:
        r, g, bv = _hex_to_rgb01(b['color'])
        _make_flag_resources(b['tag'], b['label'], r, g, bv)

    boat_ok = []
    for b in active_boats:
        r, g, bv = _hex_to_rgb01(b['color'])
        try:
            urdf = _build_boat_urdf(b['tag'], b['name'])
        except Exception as e:
            print(f"  [race] URDF error {b['tag']}: {e}"); continue

        # Marker coloured per boat.
        wpm_wp = WAYPOINTS[-1] if b.get('wpm_fixed', False) else WAYPOINTS[0]
        _spawn_sdf(f"wpm_{b['tag']}", _wpm_sdf(f"wpm_{b['tag']}", r, g, bv),
                   wpm_wp[0], wpm_wp[1], 0.0)
        time.sleep(0.5)

        if _spawn_boat(b['name'], b['y0'], urdf, x0=b.get('x0', 0.0)):
            boat_ok.append(b)
            # Flag SDF: coloured sphere + plate with a PIL texture of the name.
            _spawn_sdf(f"flag_{b['tag']}",
                       _flag_sdf(f"flag_{b['tag']}", r, g, bv, b['label'], b['tag']),
                       b.get('x0', 0.0), b['y0'], 5.5)
        time.sleep(1.5)

    if not boat_ok:
        print("[race] No boat spawned. Aborting."); _roslaunch.terminate(); return

    # ── 8. Spawn dynamic bots in the background ────────────────────────────────
    _bot_proc = None
    _bot_script = os.path.join(SCRIPT_DIR, "..", "controllers", "gazebo", "spawn_bots.py")
    if os.path.exists(_bot_script):
        _bot_proc = subprocess.Popen(
            [sys.executable, _bot_script],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        print("[race] Dynamic bots started in the background.")

    # ── 9. Configure the wind ────────────────────────────────────────────────────
    from geometry_msgs.msg import Point
    wind_pub = rospy.Publisher("/eboat/atmosferic_control/wind", Point, queue_size=1, latch=True)
    time.sleep(1.0)
    wind_pub.publish(Point(WIND_MS, 0.0, 0.0))
    print(f"[race] Wind: {WIND_KN} kn tailwind (+X)")
    print("[race] Waiting for the laser plugins to initialise (15 s)...")
    time.sleep(15.0)  # wait for bots, wind and Gazebo laser plugins to initialise

    # ── 10. SIMULTANEOUS START ────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print(f"  RACE STARTED — {len(boat_ok)} boats simultaneously")
    print(f"{'='*60}\n")

    results = {}
    stop_evt = threading.Event()
    # Each boat receives the names of the OTHER boats to filter them from the laser
    _all_ns = [b['name'] for b in boat_ok]
    threads = [
        threading.Thread(target=_run_boat,
                         args=(b, ctrl_fns[b['tag']], results, stop_evt),
                         kwargs={'other_boat_names': [n for n in _all_ns if n != b['name']]},
                         daemon=True)
        for b in boat_ok
    ]
    for t in threads:
        t.start()

    race_deadline = time.time() + RACE_DURATION
    try:
        for t in threads:
            remaining = max(0.0, race_deadline - time.time())
            t.join(timeout=remaining)
        elapsed = time.time() - (race_deadline - RACE_DURATION)
        if elapsed >= RACE_DURATION:
            print(f"\n[race] ⏱ Time is up ({RACE_DURATION:.0f}s). Ending race.")
        stop_evt.set()
        for t in threads:
            t.join(timeout=3)
    except KeyboardInterrupt:
        print("\n[race] Interrupted by the user.")
        stop_evt.set()
        for t in threads:
            t.join(timeout=3)

    # ── 11. Plots e limpeza ───────────────────────────────────────────────────
    if _bot_proc:
        _bot_proc.terminate()

    if results:
        print("\n[race] Generating comparison plots...")
        generate_race_plots(results)
    else:
        print("[race] No data to plot.")

    print("[race] Closing Gazebo...")
    _roslaunch.terminate()
    time.sleep(2.0)
    subprocess.run(['pkill', '-9', '-f', 'gzserver'],
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    subprocess.run(['pkill', '-9', '-f', 'gzclient'],
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    print("[race] Finished.")

if __name__ == "__main__":
    main()
