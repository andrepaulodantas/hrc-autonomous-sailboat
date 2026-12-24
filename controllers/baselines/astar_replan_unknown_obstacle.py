#!/usr/bin/env python3
import os
"""
A*(RP)+PID — Unknown Obstacle Robustness Test  (Scenario 3)

Setup (identical to astar_unknown_obstacle.py and aco_unknown_obstacle.py):
  - NO known static obstacles (obstacles=False) → A* plans straight (0,0)→(100,0)
  - Hidden obstacle spawned at (50,0): physically in Gazebo, NOT told to the planner
  - A*(RP) detects it via laser, updates the dynamic map, replans immediately
  - Saves CSV + PDF to results/

Hypothesis:
  If A*(RP) succeeds → replanning alone solves the mapless problem.
  If A*(RP) fails    → the PPO in HR-C is essential, not just replanning.
"""

import time, random, numpy as np, glob, sys, os, signal, subprocess, atexit
import pandas as pd
from matplotlib import pyplot as plt
from simple_pid import PID


def _kill_all():
    """Kill every Gazebo/ROS process — pkill as in kill_gazebo.sh."""
    print("[cleanup] Killing Gazebo + ROS...")
    for name in ("gzserver", "gzclient", "rosmaster", "roslaunch", "rosout"):
        subprocess.call(["pkill", "-9", "-f", name],
                        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    time.sleep(0.5)
    print("[cleanup] done.")

atexit.register(_kill_all)
signal.signal(signal.SIGTERM, lambda s, f: (_kill_all(), sys.exit(0)))

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")))

import rospy
import gymnasium as gym
import esailor_gym
from std_srvs.srv import Empty
from std_msgs.msg import Float32, Int16, Float32MultiArray
from gazebo_msgs.srv import (SetModelState, GetModelState, SpawnModel,
                              DeleteModel, SetPhysicsProperties, GetPhysicsProperties)
from geometry_msgs.msg import Point, Pose
from gazebo_msgs.msg import ModelState
from sensor_msgs.msg import LaserScan
from tf.transformations import quaternion_from_euler


RESULTS_DIR = os.path.join(os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")), "results", "astar_replan_unknown_obstacle")
os.makedirs(RESULTS_DIR, exist_ok=True)

HIDDEN_OBS  = [(50, 0)]          # unknown obstacle position (same as other tests)
GOAL_POS    = (100, 0)
WIND_SPEED  = 4.63               # m/s — same as the unknown-obstacle experiments
LAUNCH_FILE = (os.path.expanduser("~/yara_ws/src/") +
               "eboat_gazebo/launch/empty_ocean.launch")
SDF_BOX     = (os.path.expanduser("~/yara_ws/src/") +
               "eboat_description/models/box2/model.sdf")
SDF_WPM     = (os.path.expanduser("~/yara_ws/src/") +
               "eboat_description/models/wayPointMarker/model.sdf")


# ── Helpers ────────────────────────────────────────────────────────────────────

def _spawn_sdf(name, sdf_path, x, y, z=0.0):
    rospy.wait_for_service("/gazebo/spawn_sdf_model")
    srv = rospy.ServiceProxy("/gazebo/spawn_sdf_model", SpawnModel)
    p = Pose(); p.position.x = x; p.position.y = y; p.position.z = z
    p.orientation.w = 1.0
    with open(sdf_path) as f:
        xml = f.read()
    r = srv(name, xml, name, p, "world")
    print(f"  [spawn] {name}: {'OK' if r.success else r.status_message}")

def _delete_model(name):
    try:
        rospy.wait_for_service("/gazebo/delete_model")
        rospy.ServiceProxy("/gazebo/delete_model", DeleteModel)(name)
    except Exception:
        pass

def _set_state(name, x, y, z=0.0):
    rospy.wait_for_service("/gazebo/set_model_state")
    ms = ModelState()
    ms.model_name = name
    ms.pose.position.x = x; ms.pose.position.y = y; ms.pose.position.z = z
    ms.pose.orientation.w = 1.0
    ms.reference_frame = "world"
    try:
        r = rospy.ServiceProxy("/gazebo/set_model_state", SetModelState)(ms)
        assert r.success
    except Exception as e:
        rospy.logwarn(f"set_model_state({name}): {e}")

def _a_star(start, goal, obstacles):
    """Simple A* on integer grid."""
    def h(a, b): return abs(a[0]-b[0]) + abs(a[1]-b[1])
    sg, gg = tuple(start), tuple(goal)
    open_set = [sg]; came_from = {}; g = {sg: 0}
    while open_set:
        cur = min(open_set, key=lambda n: g[n] + h(n, gg))
        if cur == gg:
            path = []
            while cur in came_from:
                path.append(cur); cur = came_from[cur]
            return list(reversed(path))
        open_set.remove(cur)
        for dx, dy in [(-1,0),(1,0),(0,-1),(0,1)]:
            nb = (cur[0]+dx, cur[1]+dy)
            if nb in obstacles or not (-10<=nb[0]<=150 and -50<=nb[1]<=50):
                continue
            ng = g[cur] + 1
            if ng < g.get(nb, 1e9):
                came_from[nb] = cur; g[nb] = ng
                if nb not in open_set:
                    open_set.append(nb)
    return [goal]  # fallback: go direct

def _obs_set(positions, margin=3):
    s = set()
    for ox, oy in positions:
        for dx in range(-margin, margin+1):
            for dy in range(-margin, margin+1):
                s.add((int(ox)+dx, int(oy)+dy))
    return s

def _pid_rudder(bearing_error, integral, prev_err, dt=0.5):
    # simple_pid convention: error = setpoint(0) - measured = -bearing_error
    kp, ki, kd = 0.7, -0.02, 0.1
    err = -bearing_error
    integral = max(-30, min(30, integral + err*dt))
    out = kp*err + ki*integral + kd*(err-prev_err)/dt
    return max(-60, min(60, out)), integral, err


# ── Main test ──────────────────────────────────────────────────────────────────

def run_astar_rp_unknown(wind_speed=WIND_SPEED):
    port_ros    = str(random.randint(10000, 15000))
    port_gazebo = str(int(port_ros) + 1)
    os.environ["ROS_MASTER_URI"]   = f"http://localhost:{port_ros}"
    os.environ["GAZEBO_MASTER_URI"] = f"http://localhost:{port_gazebo}"

    ros_path = os.path.dirname(subprocess.check_output(["which", "roscore"]))
    proc = subprocess.Popen([sys.executable,
                             os.path.join(ros_path, b"roslaunch"),
                             "-p", port_ros, LAUNCH_FILE])
    time.sleep(15)
    rospy.init_node("astar_rp_unknown_obs", anonymous=True)
    rospy.on_shutdown(_kill_all)   # Ctrl+C → rospy calls this
    time.sleep(2)

    # ── Spawn boat ─────────────────────────────────────────────────────────────
    files = glob.glob(os.path.expanduser("~/**/*eboat4.urdf.xacro"), recursive=True)
    urdf_xacro = files[0]
    os.system(f"xacro {urdf_xacro} > eboat4.urdf")
    rospy.wait_for_service("/gazebo/spawn_urdf_model")
    srv = rospy.ServiceProxy("/gazebo/spawn_urdf_model", SpawnModel)
    with open("eboat4.urdf") as f: urdf = f.read()
    srv("eboat", urdf, "eboat", Pose(), "world")
    print("[A*(RP)-UNK] Boat spawned.")

    # ── Publishers / subscribers ───────────────────────────────────────────────
    boom_pub   = rospy.Publisher("/eboat/control_interface/sail",       Float32, queue_size=1)
    rud_pub    = rospy.Publisher("/eboat/control_interface/rudder",     Float32, queue_size=1)
    prop_pub   = rospy.Publisher("/eboat/control_interface/propulsion", Int16,   queue_size=1)
    wind_pub   = rospy.Publisher("/eboat/atmosferic_control/wind",      Point,   queue_size=1)

    laser_raw = [np.full(720, 40.0)]   # default: all clear (40 m)
    def _laser_cb(msg):
        r = np.array(msg.ranges, dtype=float)
        r[r == np.inf] = msg.range_max
        laser_raw[0] = r
    rospy.Subscriber("/eboat/laser/scan", LaserScan, _laser_cb)

    # Unpause physics if needed, then wait briefly for laser
    try:
        rospy.wait_for_service("/gazebo/unpause_physics", timeout=10)
        rospy.ServiceProxy("/gazebo/unpause_physics", Empty)()
    except Exception:
        pass
    print("[A*(RP)-UNK] Waiting for laser (10 s)...")
    try:
        msg = rospy.wait_for_message("/eboat/laser/scan", LaserScan, timeout=10.0)
        r = np.array(msg.ranges, dtype=float); r[r == np.inf] = msg.range_max
        laser_raw[0] = r
        print(f"[A*(RP)-UNK] Laser OK — min={laser_raw[0].min():.1f}m")
    except Exception:
        print("[A*(RP)-UNK] Laser timeout — continuing with default (40 m)")

    # ── Spawn hidden obstacle (A* does NOT know about it) ─────────────────────
    print("[A*(RP)-UNK] Spawning HIDDEN obstacle at (50,0) — NOT in planner map.")
    for i, (hx, hy) in enumerate(HIDDEN_OBS):
        _delete_model(f"hidden_obs_{i}")
        _spawn_sdf(f"hidden_obs_{i}", SDF_BOX, hx, hy)

    # ── Spawn goal marker ──────────────────────────────────────────────────────
    _delete_model("wayPointMarker_0")
    _spawn_sdf("wayPointMarker_0", SDF_WPM, GOAL_POS[0], GOAL_POS[1])
    _delete_model("wayPointMarker")
    _spawn_sdf("wayPointMarker",   SDF_WPM, 0.0, 0.0)
    time.sleep(3)

    # ── Wind ──────────────────────────────────────────────────────────────────
    wv = Point(); wv.x = wind_speed; wv.y = 0.0; wv.z = 0.0
    wind_pub.publish(wv)
    time.sleep(1)

    # ── Initial A* plan: NO known obstacles → straight line ───────────────────
    known_obs = set()           # obstacles=False  (same as other unknown-obs tests)
    dynamic_obs = set()
    path = _a_star((0,0), GOAL_POS, known_obs)
    print(f"[A*(RP)-UNK] Initial plan: {len(path)} wps (straight — no known obstacles)")

    # ── Navigation constants ───────────────────────────────────────────────────
    LOOKAHEAD     = 15.0
    REPLAN_DIST   = 18.0   # trigger replan when laser < 18 m
    MIN_LASER     = 4.0    # ignore own hull (< 4 m)
    MIN_DIST_SELF = 5.0    # ignore obstacles too close to current position
    COOLDOWN      = 5
    LASER_N       = 720
    FRONT         = slice(LASER_N//4, 3*LASER_N//4)

    real_traj, traj_data = [], []
    path_idx = 0
    pi = pe = 0.0
    last_replan = -99
    total_replans = 0
    duration = 0
    mission = True
    stuck_counter = 0
    last_bx, last_by = 0.0, 0.0
    MAX_STEPS = 3000

    while mission and duration < MAX_STEPS and not rospy.is_shutdown():
        try:
            obsData = rospy.wait_for_message(
                "/eboat/mission_control/observations", Float32MultiArray, timeout=5).data
            obs = np.array(obsData)
        except Exception:
            if rospy.is_shutdown():
                break
            continue

        # ── Boat position ──────────────────────────────────────────────────────
        try:
            rospy.wait_for_service("/gazebo/get_model_state")
            pos = rospy.ServiceProxy("/gazebo/get_model_state", GetModelState)("eboat","").pose.position
            bx, by = pos.x, pos.y
        except Exception:
            continue
        real_traj.append((bx, by))

        # ── Laser: detect unknown obstacle ────────────────────────────────────
        lr = laser_raw[0].copy() if laser_raw[0] is not None else np.full(LASER_N, 40.0)
        front = lr[FRONT]
        min_front = float(front.min())

        if MIN_LASER < min_front < REPLAN_DIST and (duration - last_replan) >= COOLDOWN:
            rel_idx   = int(np.argmin(front))
            dist_obs  = float(front[rel_idx])
            heading   = np.arctan2(GOAL_POS[1]-by, GOAL_POS[0]-bx) - np.deg2rad(float(obs[1]))
            angle_ray = heading + np.deg2rad((rel_idx/max(len(front),1) - 0.5)*180.0)
            ox_est = int(round(bx + dist_obs*np.cos(angle_ray)))
            oy_est = int(round(by + dist_obs*np.sin(angle_ray)))

            dist_self = np.sqrt((ox_est-bx)**2 + (oy_est-by)**2)
            already   = (ox_est, oy_est) in dynamic_obs

            if dist_self > MIN_DIST_SELF and not already:
                # Add to dynamic map with margin
                new_cells = {(ox_est+dx, oy_est+dy)
                             for dx in range(-3,4) for dy in range(-3,4)}
                dynamic_obs |= new_cells
                all_obs = known_obs | dynamic_obs
                new_path = _a_star((int(bx), int(by)), GOAL_POS, all_obs)
                last_replan = duration
                if new_path:
                    path = new_path; path_idx = 0
                    total_replans += 1
                    print(f"[A*(RP)-UNK] REPLAN #{total_replans} step={duration} "
                          f"obs@({ox_est},{oy_est}) laser={dist_obs:.1f}m → {len(path)} wps")
                else:
                    dynamic_obs -= new_cells  # revert — couldn't find path

        # ── Pure-pursuit lookahead ─────────────────────────────────────────────
        lh = None
        for i in range(path_idx, len(path)):
            px, py = path[i]
            if np.sqrt((px-bx)**2+(py-by)**2) >= LOOKAHEAD:
                lh = (px, py); path_idx = i; break
        if lh is None:
            lh = GOAL_POS

        _set_state("wayPointMarker", lh[0], lh[1])

        # ── PID rudder on obs[1] (bearing error to WPM) ───────────────────────
        rudder, pi, pe = _pid_rudder(float(obs[1]), pi, pe)
        boom_pub.publish(Float32(90.0))
        rud_pub.publish(Float32(rudder))
        prop_pub.publish(Int16(3))

        # ── Logging ───────────────────────────────────────────────────────────
        dist_goal = np.sqrt((GOAL_POS[0]-bx)**2+(GOAL_POS[1]-by)**2)
        traj_data.append({
            'step': duration, 'x': bx, 'y': by,
            'dist_goal': dist_goal, 'surge': float(obs[2]),
            'wind_speed': float(obs[3]), 'wind_angle': float(obs[4]),
            'boom': 90.0, 'rudder': rudder, 'motor': 3,
            'laser_min': min_front, 'total_replans': total_replans,
            'algo': 'ASTAR_RP'
        })

        if duration % 20 == 0:
            print(f"[A*(RP)-UNK] s={duration:4d} pos=({bx:.1f},{by:.1f}) "
                  f"dist_goal={dist_goal:.1f}m replans={total_replans}")

        # ── Termination ───────────────────────────────────────────────────────
        if dist_goal <= 5.0:
            mission = False
            print(f"[A*(RP)-UNK] GOAL REACHED! step={duration} dist={dist_goal:.2f}m")

        if abs(bx-last_bx) < 0.1 and abs(by-last_by) < 0.1:
            stuck_counter += 1
        else:
            stuck_counter = 0; last_bx, last_by = bx, by
        if stuck_counter > 200:
            print(f"[A*(RP)-UNK] STUCK at ({bx:.1f},{by:.1f}) — aborting (blocked by unknown obs).")
            mission = False

        duration += 1

    # ── Save results ──────────────────────────────────────────────────────────
    df = pd.DataFrame(traj_data)
    csv_out = os.path.join(RESULTS_DIR, "trajectory_data_wind_4.63knots_ang180_AstarRP_PID_unknown_obs.csv")
    df.to_csv(csv_out, index=False)
    dist_final = float(df['dist_goal'].iloc[-1]) if len(df) else 999.0
    print(f"\n[A*(RP)-UNK] Steps={duration} | Replans={total_replans} | "
          f"Dist_final_goal={dist_final:.2f}m")
    print(f"[A*(RP)-UNK] CSV: {csv_out}")

    # ── Plot ──────────────────────────────────────────────────────────────────
    fig, ax = plt.subplots(figsize=(11, 6))
    if real_traj:
        xs, ys = zip(*real_traj)
        ax.plot(xs, ys, color='teal', lw=1.8, label="A*(RP)+PID trajectory")
    for hx, hy in HIDDEN_OBS:
        ax.add_patch(plt.Circle((hx, hy), 2.0, color='black', alpha=0.6,
                                label="Hidden obstacle (unknown to planner)"))
    ax.scatter(*GOAL_POS, marker='*', s=350, color='gold',
               edgecolor='black', zorder=5, label="Goal WP")
    # Mark replanning events
    if total_replans > 0:
        replan_steps = [r['step'] for r in traj_data if r['step'] == r.get('step') and False]
    ax.set_xlabel("X [m]"); ax.set_ylabel("Y [m]")
    ax.set_title(f"A*(RP)+PID — Unknown Obstacle Test\n"
                 f"steps={duration} | replans={total_replans} | "
                 f"final dist={dist_final:.1f}m | wind={wind_speed:.2f} kn")
    ax.legend(); ax.grid(True); ax.set_aspect('equal', adjustable='datalim')
    pdf_out = os.path.join(RESULTS_DIR, "trajectory_AstarRP_unknown_obs.pdf")
    plt.savefig(pdf_out, bbox_inches='tight')
    plt.close()
    print(f"[A*(RP)-UNK] Plot: {pdf_out}")

    # ── Shutdown — atexit/_sighandler handle the kill ──────────────────────────
    _kill_all()
    return df


if __name__ == "__main__":
    run_astar_rp_unknown(wind_speed=WIND_SPEED)
