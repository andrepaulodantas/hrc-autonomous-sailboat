#!/usr/bin/env python3
"""
race_solo.py — Single-controller test in the race environment (obstacles + dynamic bots).

Same setup as race.py, but:
  - 1 single boat
  - 1 single waypoint: (100, 0)
  - No competition — used to debug each algorithm in isolation

Usage:
  python race_solo.py --algo astar_rp   # A*(RP)+PID  (default)
  python race_solo.py --algo astar      # A*+PID
  python race_solo.py --algo aco        # ACO+PID

Output: results/race_solo/race_solo_<algo>_<timestamp>.csv + .pdf
"""

import os, sys, time, math, heapq, argparse, subprocess, re, signal
import numpy as np
import pandas as pd
import matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt
from datetime import datetime

# ── ROS workspace ──────────────────────────────────────────────────────────────
_setup = os.path.expanduser("~/yara_ws/devel/setup.bash")
if "eboat_gazebo" not in os.environ.get("ROS_PACKAGE_PATH", ""):
    _env = subprocess.run(f"bash -c 'source {_setup} && env'",
                          shell=True, capture_output=True, text=True)
    for line in _env.stdout.splitlines():
        if "=" in line:
            k, _, v = line.partition("=")
            os.environ[k] = v

HERE    = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR    = os.path.abspath(os.path.join(HERE, "..", "results", "race_solo"))
os.makedirs(RESULTS_DIR, exist_ok=True)

LAUNCH_FILE = (os.path.expanduser("~/yara_ws/src/") +
               "eboat_gazebo/launch/empty_ocean.launch")
XACRO_FILE  = (os.path.expanduser("~/yara_ws/src/") +
               "eboat_description/urdf/eboat4.urdf.xacro")

# ══════════════════════════════════════════════════════════════════════════════
#  ENVIRONMENT PARAMETERS — identical to race.py
# ══════════════════════════════════════════════════════════════════════════════
GOAL      = (100.0, 0.0)
WIND_KN   = 3.0
WIND_MS   = WIND_KN * 0.51444
MAX_STEPS = 1500
WP_RADIUS = 5.0

OBSTACLES = np.array([
    [20,  0],[25, 10],[20,  2],
    [30, -5],[20, -2],[20, -5],[20, -7],[20,-10],
])

_BOTS_CFG = [
    dict(x0=85.0, y0= 20.0, vx= 0.0,   vy=-0.6),
    dict(x0=60.0, y0=-45.0, vx= 0.0,   vy= 0.6),
    dict(x0=80.0, y0= 35.0, vx= 0.144, vy=-0.479),
    dict(x0=40.0, y0=  0.0, vx= 0.5,   vy= 0.0,  amp=0.6, period=8.0),
    dict(x0=55.0, y0= 15.0, vx= 0.479, vy=-0.144, amp=0.5, period=7.0),
    dict(x0=70.0, y0=-12.0, vx= 0.490, vy= 0.098, amp=0.6, period=8.0),
]

# ══════════════════════════════════════════════════════════════════════════════
#  HELPER FUNCTIONS — faithful copies from race.py
# ══════════════════════════════════════════════════════════════════════════════

def bot_pos(cfg, t):
    vx, vy = cfg['vx'], cfg['vy']
    px = cfg['x0'] + vx * t
    py = cfg['y0'] + vy * t
    if 'amp' in cfg:
        speed = math.sqrt(vx**2 + vy**2) or 1e-6
        pvx = -vy / speed
        pvy =  vx / speed
        period = cfg['period']; amp = cfg['amp']
        osc = amp * period / (2*math.pi) * (1 - math.cos(2*math.pi*t/period))
        px += pvx * osc
        py += pvy * osc
    if not (-20 < px < 120 and -60 < py < 60):
        px, py = cfg['x0'], cfg['y0']
    return px, py

def _inject_bot_readings(ls5, px, py, yaw_deg, t_now, max_range=40.0):
    """Inject bot positions as synthetic readings into the 5 laser sectors."""
    ls_out = ls5.copy()
    for cfg in _BOTS_CFG:
        bx, by = bot_pos(cfg, t_now)
        dist = math.sqrt((bx-px)**2 + (by-py)**2)
        if dist < max_range:
            world_angle = math.degrees(math.atan2(by-py, bx-px))
            rel_angle   = ((world_angle - yaw_deg) + 180) % 360 - 180
            if -90.0 <= rel_angle <= 90.0:
                sector = max(0, min(4, int((rel_angle + 90.0) / 36.0)))
                ls_out[sector] = min(ls_out[sector], dist)
    return ls_out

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
    def h(a, b): return abs(a[0]-b[0]) + abs(a[1]-b[1])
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

def _aco_path(start, goal, obstacles, n_ants=30, n_iter=30, grid_res=2.0):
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

def _nearest_path_point_ahead(path, pt_idx, px, py, lookahead=15.0):
    """Logic identical to astar_replan_unknown_obstacle.py (works with motor=3).

    Skip nodes clearly behind the boat in X, then iterate forward until
    find the first point at >= lookahead metres — same as the original file."""
    # Skip nodes already passed in X (the boat goes east; pt_idx never goes back)
    while pt_idx < len(path) - 1 and path[pt_idx][0] < px - 3.0:
        pt_idx += 1

    # Iterate forward until >= lookahead metres (same as astar_replan)
    lh = None
    for i in range(pt_idx, len(path)):
        nx, ny = path[i]
        if math.sqrt((nx - px)**2 + (ny - py)**2) >= lookahead:
            lh = (nx, ny); pt_idx = i; break

    if lh is None:
        lh = (path[-1][0], path[-1][1])
    return lh[0], lh[1], pt_idx

def _reactive_evade(ls5):
    """Reactive evasion — 5 sectors (same as race.py).
    Return the rudder angle if evasion is needed, None otherwise."""
    ls_fwd = ls5[2]; ls_fr = ls5[1]; ls_fl = ls5[3]
    ls_sr  = ls5[0]; ls_sl = ls5[4]
    if not ((ls_fwd < 8.0) or (min(ls_fl, ls_fr) < 5.0) or (min(ls_sl, ls_sr) < 3.0)):
        return None
    danger_right = min(ls_fwd, ls_fr, ls_sr)
    danger_left  = min(ls_fwd, ls_fl, ls_sl)
    return -50.0 if danger_right < danger_left else 50.0

# ══════════════════════════════════════════════════════════════════════════════
#  ALGORITHMS
# ══════════════════════════════════════════════════════════════════════════════

def _direct_bearing(tx, ty, px, py, yaw_deg):
    """Bearing to the target (tx, ty) in the boat frame.
    Positive = target to the left (port); negative = to the right (starboard).
    Without relying on the WPM plugin — no 1-step lag."""
    bw = math.degrees(math.atan2(ty - py, tx - px))
    return (bw - yaw_deg + 180) % 360 - 180

def _run_astar(obs, ls5, step, state, px, py, yaw_deg, t_now, goal):
    """A*+PID with sticky reactive evasion (6 steps) and direct bearing (no WPM lag)."""
    if state.get('evade_n', 0) > 0:
        state['evade_n'] -= 1
        return 90.0, state['evade_dir'], 3, state

    evade = _reactive_evade(ls5)
    if evade is not None:
        state['evade_dir'] = evade; state['evade_n'] = 6
        return 90.0, evade, 3, state

    replan = 'path' not in state or not state['path'] or step % 50 == 1
    if replan:
        grid = _astar_grid(OBSTACLES, margin=3)
        state['path'] = _astar(grid, (max(0, int(px)), int(py)), goal)
        state['pi'] = state['pe'] = 0.0; state['pt'] = 0

    tx, ty, state['pt'] = _nearest_path_point_ahead(state['path'], state['pt'], px, py, lookahead=15.0)
    state['lookahead'] = (tx, ty)

    bearing = _direct_bearing(tx, ty, px, py, yaw_deg)
    rudder, state['pi'], state['pe'] = _pid_rudder(
        0.0, bearing, state.get('pi', 0.0), state.get('pe', 0.0))
    return 90.0, rudder, 3, state

def _run_astar_rp(obs, ls5, step, state, px, py, yaw_deg, t_now, goal):
    """A*(RP)+PID — identical to astar_replan_unknown_obstacle.py.

    Initial map EMPTY (as with obstacles=False in the original).
    The physical obstacles are 'unknown' to the planner — detected by the
    real-time laser and added to the dynamic map via replanning.
    REPLAN_DIST=18 m, same as the parameter in the original working file.
    Bots are not added to the map (they move)."""
    REPLAN_DIST   = 18.0   # same as astar_replan_unknown_obstacle.py
    MIN_LASER     = 4.0
    MIN_DIST_SELF = 5.0    # same as the original
    COOLDOWN      = 5      # same as the original
    LASER_RAYS    = 720

    if 'dyn_obs' not in state:
        state.update({'dyn_obs': set(), 'path': [], 'pt': 0,
                      'pi': 0.0, 'pe': 0.0, 'last_rp': -99, 'n_rp': 0})

    # Sticky evade
    if state.get('evade_n', 0) > 0:
        state['evade_n'] -= 1
        return 90.0, state['evade_dir'], 3, state

    evade = _reactive_evade(ls5)
    if evade is not None:
        state['evade_dir'] = evade; state['evade_n'] = 6
        return 90.0, evade, 3, state

    # Sensor replanning with the full laser — same as astar_replan_unknown_obstacle.py
    lr_full = state.get('laser_full', np.full(LASER_RAYS, 40.0))
    front   = lr_full[LASER_RAYS//4 : 3*LASER_RAYS//4]
    min_f   = float(front.min()) if len(front) else 40.0
    new_obs = False

    if MIN_LASER < min_f < REPLAN_DIST and (step - state['last_rp']) >= COOLDOWN:
        rel    = int(np.argmin(front))
        dist_o = float(front[rel])
        hdg    = math.atan2(goal[1]-py, goal[0]-px) - math.radians(float(obs[1]))
        ang    = hdg + math.radians((rel/max(len(front),1) - 0.5)*180.0)
        ox_e   = int(round(px + dist_o*math.cos(ang)))
        oy_e   = int(round(py + dist_o*math.sin(ang)))
        d_self = math.sqrt((ox_e-px)**2 + (oy_e-py)**2)
        # Do not add bots to the static map (they move)
        is_bot = any(math.sqrt((ox_e-bx)**2 + (oy_e-by)**2) < 8.0
                     for cfg in _BOTS_CFG for bx,by in [bot_pos(cfg, t_now)])
        already = (ox_e, oy_e) in state['dyn_obs']
        if d_self > MIN_DIST_SELF and not already and not is_bot:
            cells = {(ox_e+dx, oy_e+dy) for dx in range(-3,4) for dy in range(-3,4)}
            state['dyn_obs'] |= cells
            new_path = _astar(_astar_grid(list(state['dyn_obs']), margin=3),
                               (max(0,int(px)), int(py)), goal)
            state['last_rp'] = step
            if new_path:
                state['path'] = new_path; state['pt'] = 0
                state['pi'] = state['pe'] = 0.0
                state['n_rp'] += 1; new_obs = True
                print(f"  [A*(RP)] Replan #{state['n_rp']} step={step} "
                      f"obs@({ox_e},{oy_e}) laser={dist_o:.1f}m → {len(new_path)} wps")
            else:
                state['dyn_obs'] -= cells

    # Initial plan: EMPTY map (same as astar_replan_unknown_obstacle, obstacles=False)
    if not state['path'] or (step % 200 == 1 and not new_obs):
        state['path'] = _astar(_astar_grid(list(state['dyn_obs']), margin=3),
                                (max(0,int(px)), int(py)), goal)
        state['pt'] = 0; state['pi'] = state['pe'] = 0.0

    tx, ty, state['pt'] = _nearest_path_point_ahead(state['path'], state['pt'], px, py, lookahead=15.0)
    state['lookahead'] = (tx, ty)

    bearing = _direct_bearing(tx, ty, px, py, yaw_deg)
    rudder, state['pi'], state['pe'] = _pid_rudder(
        0.0, bearing, state['pi'], state['pe'])
    return 90.0, rudder, 3, state

def _run_aco(obs, ls5, step, state, px, py, yaw_deg, t_now, goal):
    """ACO+PID with corrected reactive evasion (direction chosen by free space)."""
    if state.get('evade_n', 0) > 0:
        state['evade_n'] -= 1
        return 0.0, state['evade_dir'], 2, state

    min_dist = float(ls5.min())
    if min_dist < 12.0:
        evade = _reactive_evade(ls5) or 60.0
        state['evade_dir'] = evade; state['evade_n'] = 6
        return 0.0, evade, 2, state
    if min_dist < 15.5:
        evade = _reactive_evade(ls5) or 30.0
        state['evade_dir'] = evade; state['evade_n'] = 3
        return 0.0, evade, 1, state

    replan = 'path' not in state or not state['path'] or step % 120 == 1
    if replan:
        state['path'] = _aco_path((max(0,px), py), goal, OBSTACLES, n_ants=20, n_iter=20)
        state['pi'] = state['pe'] = 0.0; state['pt'] = 0

    tx, ty, state['pt'] = _nearest_path_point_ahead(state['path'], state['pt'], px, py, lookahead=15.0)
    state['lookahead'] = (tx, ty)

    abs_wind = abs(float(obs[4])) if len(obs) > 4 else 0.0
    bang = abs((abs_wind/2) - 90.0)
    epwr = 5 if (abs_wind > 150 and abs_wind < 180) else 2

    bearing = _direct_bearing(tx, ty, px, py, yaw_deg)
    rudder, state['pi'], state['pe'] = _pid_rudder(
        0.0, bearing, state.get('pi', 0.0), state.get('pe', 0.0))
    return bang, rudder, epwr, state

# ══════════════════════════════════════════════════════════════════════════════
#  GAZEBO HELPERS
# ══════════════════════════════════════════════════════════════════════════════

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

def _goal_sdf(name):
    return f"""<?xml version="1.0"?>
<sdf version="1.5">
  <model name="{name}">
    <static>true</static>
    <link name="link">
      <visual name="sphere">
        <pose>0 0 2.5 0 0 0</pose>
        <geometry><sphere><radius>1.2</radius></sphere></geometry>
        <material>
          <ambient>1.0 0.85 0.0 1</ambient><diffuse>1.0 0.85 0.0 1</diffuse>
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

def _spawn_sdf_str(name, sdf_str, x, y, z=0.5):
    import rospy
    from gazebo_msgs.srv import SpawnModel
    from geometry_msgs.msg import Pose
    rospy.wait_for_service("/gazebo/spawn_sdf_model", timeout=10)
    srv = rospy.ServiceProxy("/gazebo/spawn_sdf_model", SpawnModel)
    p = Pose(); p.position.x=x; p.position.y=y; p.position.z=z; p.orientation.w=1
    try:
        r = srv(name, sdf_str, "", p, "world")
        print(f"  [spawn] {name} @ ({x},{y}): {'OK' if r.success else r.status_message}")
    except Exception as e:
        print(f"  [spawn] {name} error: {e}")

def _move_wpm(set_state_svc, name, x, y):
    from gazebo_msgs.msg import ModelState
    ms = ModelState(); ms.model_name = name
    ms.pose.position.x=x; ms.pose.position.y=y; ms.pose.position.z=2.0
    ms.pose.orientation.w=1; ms.reference_frame="world"
    try: set_state_svc(ms)
    except Exception: pass

# ══════════════════════════════════════════════════════════════════════════════
#  KILL
# ══════════════════════════════════════════════════════════════════════════════

def _kill_all():
    print("[race_solo] Shutting down Gazebo + ROS...")
    for p in ("gzserver","gzclient","rosmaster","roslaunch","rosout","spawn_bots"):
        subprocess.run(["pkill","-9","-f",p],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    time.sleep(1.0)

# ══════════════════════════════════════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════════════════════════════════════

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--algo", default="astar_rp",
                    choices=["astar_rp","astar","aco"],
                    help="Algorithm to test (default: astar_rp)")
    ap.add_argument("--no-bots", action="store_true",
                    help="Disable dynamic bots (test static obstacles only)")
    args = ap.parse_args()
    algo    = args.algo
    use_bots = not args.no_bots

    algo_fn = {"astar_rp": _run_astar_rp, "astar": _run_astar, "aco": _run_aco}[algo]
    print(f"\n{'='*60}")
    print(f"  RACE SOLO — {algo.upper()} → WP {GOAL}  |  {WIND_KN} kn tailwind")
    print(f"  Obstacles: {len(OBSTACLES)}  |  Bots: {'DISABLED' if not use_bots else len(_BOTS_CFG)}")
    print(f"{'='*60}\n")

    # ── 1. Kill processos anteriores ──────────────────────────────────────────
    _kill_all(); time.sleep(1.0)

    # ── 2. Sobe Gazebo ────────────────────────────────────────────────────────
    roslaunch_proc = subprocess.Popen(
        ["roslaunch", LAUNCH_FILE, "gui:=true", "paused:=false"],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    # ── 3. Wait for the ROS master ─────────────────────────────────────────────────
    import xmlrpc.client
    print("[race_solo] Waiting for ROS master", end="", flush=True)
    deadline = time.time() + 90
    while time.time() < deadline:
        r = subprocess.run(["ps","aux"], capture_output=True, text=True)
        m = re.search(r"rosmaster.*-p\s+(\d+)", r.stdout)
        if m:
            uri = f"http://localhost:{m.group(1)}"
            try:
                c,_,_ = xmlrpc.client.ServerProxy(uri).getSystemState("/race_solo")
                if c == 1:
                    os.environ["ROS_MASTER_URI"] = uri
                    print(f" OK (porta {m.group(1)})")
                    break
            except: pass
        print(".", end="", flush=True); time.sleep(2)
    else:
        print("\n[race_solo] Timeout ROS master."); roslaunch_proc.terminate(); return

    import rospy
    from std_msgs.msg    import Float32, Int16, Float32MultiArray
    from sensor_msgs.msg import LaserScan
    from geometry_msgs.msg import Point
    from gazebo_msgs.srv import GetModelState, SetModelState, SpawnModel
    from gazebo_msgs.msg import ModelState

    rospy.init_node("race_solo_node", anonymous=True)
    rospy.on_shutdown(_kill_all)

    print("[race_solo] Waiting for Gazebo to initialise...")
    rospy.wait_for_service("/gazebo/spawn_sdf_model", timeout=60)
    rospy.wait_for_service("/gazebo/spawn_urdf_model", timeout=30)
    rospy.wait_for_service("/gazebo/set_model_state",  timeout=10)
    time.sleep(2.0)

    # ── 4. Spawn obstacles ─────────────────────────────────────────────────
    print("[race_solo] Spawning obstacles...")
    for i, (ox, oy) in enumerate(OBSTACLES):
        _spawn_sdf_str(f"obs_{i}", _obs_sdf(f"obs_{i}"), float(ox), float(oy), 1.0)

    # ── 5. Spawn the waypoint marker ────────────────────────────────────────
    # The boat plugin tracks "wayPointMarker" by name — it must be exactly this name.
    # Initialise toward the goal (100, 0) so that obs[1] points east from step 0.
    _spawn_sdf_str("wpm_goal",       _goal_sdf("wpm_goal"),       GOAL[0], GOAL[1], 0.0)
    _spawn_sdf_str("wayPointMarker", _goal_sdf("wayPointMarker"), GOAL[0], GOAL[1], 0.0)

    # ── 6. Spawn the boat ───────────────────────────────────────────────────────
    print("[race_solo] Spawning boat...")
    tmp_urdf = f"/tmp/race_solo_eboat.urdf"
    ret = subprocess.run(f"xacro {XACRO_FILE} -o {tmp_urdf}",
                         shell=True, capture_output=True, text=True)
    if ret.returncode != 0:
        print(f"[race_solo] xacro failed:\n{ret.stderr}"); roslaunch_proc.terminate(); return

    rospy.wait_for_service("/gazebo/spawn_urdf_model", timeout=15)
    srv_spawn = rospy.ServiceProxy("/gazebo/spawn_urdf_model", SpawnModel)
    from geometry_msgs.msg import Pose
    with open(tmp_urdf) as f: urdf = f.read()
    p = Pose(); p.position.x=0.0; p.position.y=0.0; p.position.z=0.1; p.orientation.w=1
    r = srv_spawn("eboat", urdf, "eboat", p, "world")
    print(f"  [spawn] eboat @ (0,0): {'OK' if r.success else r.status_message}")
    time.sleep(1.5)

    # ── 7. Spawn dynamic bots (optional) ──────────────────────────────────
    bot_proc = None
    if use_bots:
        bot_script = os.path.join(HERE, "..", "controllers", "gazebo", "spawn_bots.py")
        if os.path.exists(bot_script):
            bot_proc = subprocess.Popen([sys.executable, bot_script],
                                        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            print("[race_solo] Dynamic bots started.")
        else:
            print(f"[race_solo] WARNING: {bot_script} not found — no bots!")
    else:
        print("[race_solo] Bots DISABLED (--no-bots).")

    # ── 8. Publishers ─────────────────────────────────────────────────────────
    boom_pub   = rospy.Publisher("/eboat/control_interface/sail",       Float32, queue_size=1)
    rudder_pub = rospy.Publisher("/eboat/control_interface/rudder",     Float32, queue_size=1)
    motor_pub  = rospy.Publisher("/eboat/control_interface/propulsion", Int16,   queue_size=1)
    wind_pub   = rospy.Publisher("/eboat/atmosferic_control/wind",      Point,   queue_size=1, latch=True)

    # ── 9. Laser: 720 raios → 5 setores ──────────────────────────────────────
    laser_5   = [np.full(5, 40.0)]
    laser_raw = [np.full(720, 40.0)]
    def _laser_cb(msg):
        d = np.asarray(msg.ranges, dtype=np.float32)
        d[np.isinf(d)] = msg.range_max
        d[d == 0] = 0.5
        laser_raw[0] = d
        n = len(d); step_s = max(1, n//5)
        laser_5[0] = np.array([d[i*step_s:(i+1)*step_s].min() for i in range(5)])
    rospy.Subscriber("/eboat/laser/scan", LaserScan, _laser_cb)

    print("[race_solo] Waiting for laser...")
    try:
        msg = rospy.wait_for_message("/eboat/laser/scan", LaserScan, timeout=60)
        _laser_cb(msg)
        print(f"[race_solo] Laser OK — min={laser_5[0].min():.1f}m")
    except Exception as e:
        print(f"[race_solo] Laser timeout ({e}), continuing with 40 m")

    # ── 10. Gazebo services ───────────────────────────────────────────────────
    rospy.wait_for_service("/gazebo/get_model_state", timeout=15)
    rospy.wait_for_service("/gazebo/set_model_state", timeout=15)
    get_state = rospy.ServiceProxy("/gazebo/get_model_state", GetModelState)
    set_state = rospy.ServiceProxy("/gazebo/set_model_state", SetModelState)

    # ── 11. Wind ─────────────────────────────────────────────────────────────
    time.sleep(1.0)
    wind_pub.publish(Point(WIND_MS, 0.0, 0.0))
    print(f"[race_solo] Wind: {WIND_KN} kn tailwind (+X)")
    print("[race_solo] Waiting for the laser plugins (15 s)...")
    time.sleep(15.0)

    # ── 12. Warm start: place the WPM at the first A* lookahead ───────────────
    # The boat plugin already read the wayPointMarker position at spawn.
    # Without warm start, at step 0 obs[1] points to (100, 0) = due east.
    # A* should go around the obstacles at x=20 by climbing to y≈6.
    # Move the WPM to the first lookahead BEFORE the loop so that the boat
    # already starts turning in the correct direction from step 1.
    # Warm start: A*(RP) starts with an empty map (straight path to the goal)
    # WPM points straight at the goal — same as astar_replan_unknown_obstacle.py
    _move_wpm(set_state, "wayPointMarker", GOAL[0], GOAL[1])
    print(f"[race_solo] Warm-start: WPM → goal {GOAL} (mapa inicial vazio)")
    time.sleep(0.5)  # let Gazebo update before the loop

    # ── 13. Navigation loop ─────────────────────────────────────────────────
    algo_state  = {}
    trajectory  = []
    t_start     = time.time()
    prev_xy     = (0.0, 0.0)
    stuck_n     = 0
    collisions  = 0
    prev_coll   = False

    print(f"\n[race_solo] >>> LARGADA!")

    for step in range(MAX_STEPS):
        if rospy.is_shutdown(): break

        # Observations
        try:
            obs_msg = rospy.wait_for_message(
                "/eboat/mission_control/observations", Float32MultiArray, timeout=10)
            obs = np.array(obs_msg.data, dtype=np.float32)
        except Exception as e:
            print(f"  [step {step}] obs timeout: {e}"); break

        # Position + yaw
        try:
            gs = get_state("eboat", "world")
            px, py = gs.pose.position.x, gs.pose.position.y
            q = gs.pose.orientation
            yaw_rad = math.atan2(2*(q.w*q.z + q.x*q.y), 1 - 2*(q.y**2 + q.z**2))
            yaw_deg = math.degrees(yaw_rad)
        except:
            px = float(obs[9]) if len(obs) > 10 else 0.0
            py = float(obs[10]) if len(obs) > 10 else 0.0
            yaw_deg = 0.0

        t_now = time.time() - t_start

        # Laser: 5 real sectors + bot injection (only if use_bots)
        ls5 = laser_5[0].copy()
        if use_bots:
            ls5 = _inject_bot_readings(ls5, px, py, yaw_deg, t_now)

        # Pass the full laser to the algorithm (for sensor replanning in A*(RP))
        algo_state['laser_full'] = laser_raw[0].copy()

        # Algorithm — yaw_deg passed in for a direct bearing without WPM lag
        boom, rudder, motor, algo_state = algo_fn(
            obs, ls5, step, algo_state, px, py, yaw_deg, t_now, GOAL)

        # Stuck-escape
        if math.sqrt((px-prev_xy[0])**2+(py-prev_xy[1])**2) < 0.3:
            stuck_n += 1
        else:
            stuck_n = 0; prev_xy = (px, py)
        if stuck_n >= 5:
            motor = -3
            ls_right = float(ls5[0]) + float(ls5[1])
            ls_left  = float(ls5[3]) + float(ls5[4])
            rudder = 60.0 if ls_right < ls_left else -60.0
            if stuck_n % 20 == 5:
                print(f"  [STUCK-ESCAPE] step={step} n={stuck_n} "
                      f"rud={'porto' if rudder>0 else 'estr'}")

        boom_pub.publish(Float32(data=float(boom)))
        rudder_pub.publish(Float32(data=float(rudder)))
        motor_pub.publish(Int16(data=int(motor)))

        # Move the lookahead marker — the boat plugin tracks "wayPointMarker"
        if 'lookahead' in algo_state:
            lx, ly = algo_state['lookahead']
            _move_wpm(set_state, "wayPointMarker", lx, ly)

        # Bot collision (logic = race.py)
        collided = False; coll_type = ""
        for ox, oy in OBSTACLES:
            if math.sqrt((px-ox)**2+(py-oy)**2) < 1.8:
                collided = True; coll_type = "obstacle"; break
        if not collided and use_bots:
            for cfg in _BOTS_CFG:
                bx, by = bot_pos(cfg, t_now)
                if math.sqrt((px-bx)**2+(py-by)**2) < 2.5:
                    collided = True; coll_type = "bot"; break
        if collided and not prev_coll:
            collisions += 1
            print(f"  [COLLISION #{collisions}] {coll_type} step={step} pos=({px:.1f},{py:.1f})")
        prev_coll = collided

        dist_goal = math.sqrt((GOAL[0]-px)**2+(GOAL[1]-py)**2)
        n_rp = algo_state.get('n_rp', 0)

        trajectory.append({
            'step': step, 'time': t_now, 'x': px, 'y': py,
            'dist_goal': dist_goal,
            'surge': float(obs[2]) if len(obs)>2 else 0,
            'wind_angle': float(obs[4]) if len(obs)>4 else 0,
            'boom': float(boom), 'rudder': float(rudder), 'motor': float(motor),
            'laser_min': float(ls5.min()),
            'collision': int(collided), 'coll_type': coll_type,
            'stuck_n': stuck_n, 'n_replans': n_rp,
        })

        if step % 20 == 0:
            print(f"  [{algo.upper()}] s={step:4d} pos=({px:.1f},{py:.1f}) "
                  f"dist={dist_goal:.1f}m rp={n_rp} "
                  f"col={'YES' if collided else 'no'} ls={ls5.min():.1f}m "
                  f"stuck={stuck_n}")

        if dist_goal <= WP_RADIUS:
            print(f"\n[race_solo] ✓ WAYPOINT REACHED! step={step} t={t_now:.1f}s "
                  f"dist={dist_goal:.2f}m collisions={collisions}")
            break

        if stuck_n > 300:
            print(f"[race_solo] ABORTED — stuck for {stuck_n} steps at ({px:.1f},{py:.1f})")
            break

    # ── 13. Save results ─────────────────────────────────────────────────
    df = pd.DataFrame(trajectory)
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    csv_out = os.path.join(RESULTS_DIR, f"race_solo_{algo}_{ts}.csv")
    df.to_csv(csv_out, index=False)
    print(f"\n[race_solo] CSV: {csv_out}")

    # Plot
    fig, ax = plt.subplots(figsize=(14, 7))
    ax.plot(df['x'], df['y'], color='teal', lw=2.0, label=f"{algo.upper()} trajectory")
    ax.plot(df['x'].iloc[0],  df['y'].iloc[0],  'o', color='teal', ms=10, zorder=6)
    ax.plot(df['x'].iloc[-1], df['y'].iloc[-1], 's', color='teal', ms=10, zorder=6)
    for ox, oy in OBSTACLES:
        ax.add_patch(plt.Circle((ox,oy), 0.8, color='#424242', alpha=0.85, zorder=3))
        ax.add_patch(plt.Circle((ox,oy), 3.0, color='#424242', alpha=0.08, zorder=2))
    ax.scatter(*GOAL, marker='*', s=350, color='gold', edgecolor='black', zorder=7,
               label="Goal WP (100,0)")
    coll_df = df[df['collision']==1]
    if not coll_df.empty:
        ax.scatter(coll_df['x'], coll_df['y'], marker='X', s=120,
                   color='red', edgecolor='k', zorder=8, label=f"Collision ({len(coll_df)} steps)")
    n_steps = len(df)
    n_rp    = int(df['n_replans'].iloc[-1]) if not df.empty else 0
    d_final = float(df['dist_goal'].iloc[-1]) if not df.empty else 999.0
    success = d_final <= WP_RADIUS
    ax.set_title(f"Race Solo — {algo.upper()}\n"
                 f"steps={n_steps} | replans={n_rp} | final_dist={d_final:.1f}m | "
                 f"collisions={collisions} | {'✓ GOAL' if success else '✗ FAILED'}")
    ax.set_xlabel("X [m]"); ax.set_ylabel("Y [m]")
    ax.set_aspect('equal', adjustable='datalim')
    ax.legend(fontsize=9); ax.grid(True, alpha=0.3)
    pdf_out = os.path.join(RESULTS_DIR, f"race_solo_{algo}_{ts}.pdf")
    plt.savefig(pdf_out, bbox_inches='tight')
    plt.close()
    print(f"[race_solo] PDF: {pdf_out}")
    print(f"\n{'='*60}")
    print(f"  RESULTADO: steps={n_steps} replans={n_rp} dist={d_final:.1f}m "
          f"collisions={collisions}")
    print(f"  {'✓ GOAL REACHED' if success else '✗ DID NOT REACH GOAL'}")
    print(f"{'='*60}\n")

    if bot_proc: bot_proc.terminate()
    _kill_all()

if __name__ == "__main__":
    main()
