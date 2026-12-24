#!/usr/bin/env python3
"""
HR-C v5 — Test: PPO + Polynomial CL/CD sail (EboatV4_v0)
5 kn tailwind, with obstacles. Saves trajectory CSV to TAAS/.

Run:
  cd ~/Documents/SIMULADOR/yara_ws
  source devel/setup.bash && conda activate fboat
  python src/esailor/OFICIAL/esailorHRC-OFICIALv5_test.py
"""

import os, sys, time, importlib.util, subprocess

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

# ── Garante que o workspace ROS está no ambiente ──────────────────────────────
_setup = os.path.expanduser("~/yara_ws/devel/setup.bash")
if "eboat_gazebo" not in os.environ.get("ROS_PACKAGE_PATH", ""):
    print(f"[setup] Sourcing {_setup}")
    _env = subprocess.run(
        f"bash -c 'source {_setup} && env'",
        shell=True, capture_output=True, text=True
    )
    for line in _env.stdout.splitlines():
        if "=" in line:
            k, _, v = line.partition("=")
            os.environ[k] = v
sys.path.insert(0, os.path.join(SCRIPT_DIR, '..'))

# ── Kill ALL stale Gazebo/ROS/python processes ────────────────────────────────
def _kill_existing():
    my_pid = os.getpid()
    # Kill ROS/Gazebo
    for pat in ('gzserver', 'gzclient', 'rosmaster', 'roslaunch', 'rosout'):
        subprocess.run(['pkill', '-9', '-f', pat],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    # Kill any python process running from the yara_ws/src/esailor directory
    subprocess.run(
        f"ps aux | grep -E 'python.*(esailor|OFICIAL)' | grep -v grep "
        f"| awk '{{print $2}}' | grep -v {my_pid} | xargs -r kill -9",
        shell=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    # Also kill by port in case ROS master is stuck on a port
    subprocess.run("fuser -k 11311/tcp 2>/dev/null; fuser -k 11411/tcp 2>/dev/null",
                   shell=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    time.sleep(2.0)   # wait longer for everything to die
    print("[kill] Stale processes terminated.")

_kill_existing()

# ── Load esailor class from v3 (hyphenated filename → importlib) ─────────────
_spec = importlib.util.spec_from_file_location(
    "esailor_v3", os.path.join(SCRIPT_DIR, 'esailorHRC-OFICIALv3.py'))
_mod = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_mod)
esailor = _mod.esailor

from stable_baselines3 import PPO
from esailor_gym.envs.eboatEnvs import EboatV4_v0

MODEL_PATH = (
    os.path.expanduser("~/yara_ws/models/PPO") +
    "/esailor_v5_poly_hrc_A6464_C6464_14042026_10_41_06"
    "/best/best_model.zip"
)

def main():
    print(f"\nLoading v5 Poly CL/CD model (best):\n  {MODEL_PATH}\n")
    refmodel = PPO.load(MODEL_PATH)

    agent = esailor()
    agent.testModel2(
        model           = refmodel,
        baseDistance    = 100.0,
        rlagent         = "PPO",
        wind_speed_knots= 5,
        obstacles       = True,
        sail_controller = EboatV4_v0.poly_sail_control,
        csv_tag         = "PPO_POLY",
    )
    agent.close()

if __name__ == "__main__":
    main()
