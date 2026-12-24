#!/usr/bin/env python3
"""
spawn_bots.py — spawna N barcos-bot idênticos ao barco principal como obstáculos dinâmicos.

Usa o URDF real do eboat (sem plugins) + set_model_state para mover em linha reta.
O lidar do barco principal detecta automaticamente sem mudança no agente.

Uso (com a simulação já rodando em outro terminal):
  cd ~/Documents/SIMULADOR/yara_ws
  conda activate fboat
  python src/esailor/OFICIAL/spawn_bots.py          # spawna e move os bots
  python src/esailor/OFICIAL/spawn_bots.py --delete  # remove todos os bots
  python src/esailor/OFICIAL/spawn_bots.py --bots 2  # spawna só 2 bots
"""

import os, sys, time, math, threading, argparse, subprocess, re

# ── Garante workspace ROS no ambiente ────────────────────────────────────────
_setup = os.path.expanduser("~/yara_ws/devel/setup.bash")
if "eboat_gazebo" not in os.environ.get("ROS_PACKAGE_PATH", ""):
    _env = subprocess.run(
        f"bash -c 'source {_setup} && env'",
        shell=True, capture_output=True, text=True
    )
    for line in _env.stdout.splitlines():
        if "=" in line:
            k, _, v = line.partition("=")
            os.environ[k] = v

# ── Detecta porta real do rosmaster e aguarda estar disponível ───────────────
def _find_master_port():
    r = subprocess.run(["ps", "aux"], capture_output=True, text=True)
    m = re.search(r"rosmaster.*-p\s+(\d+)", r.stdout)
    return int(m.group(1)) if m else None

def _wait_for_master(timeout=120):
    import xmlrpc.client
    print("[spawn_bots] Procurando ROS master ", end="", flush=True)
    deadline = time.time() + timeout
    while time.time() < deadline:
        port = _find_master_port()
        if port:
            uri = f"http://localhost:{port}"
            try:
                proxy = xmlrpc.client.ServerProxy(uri)
                code, _, _ = proxy.getSystemState("/spawn_bots_check")
                if code == 1:
                    os.environ["ROS_MASTER_URI"] = uri
                    print(f" OK (porta {port})")
                    return True
            except Exception:
                pass
        print(".", end="", flush=True)
        time.sleep(2)
    print(f"\n[spawn_bots] ERRO: inicie a simulação primeiro e tente novamente.")
    return False

if not _wait_for_master():
    sys.exit(1)

import rospy
from gazebo_msgs.srv   import SpawnModel, DeleteModel
from gazebo_msgs.msg   import ModelState
from geometry_msgs.msg import Pose, Point, Quaternion, Twist, Vector3

# ── Configuração dos bots ────────────────────────────────────────────────────
# pattern='straight' : linha reta
# pattern='zigzag'   : oscilação senoidal perpendicular à direção principal
#   zigzag_amp    : amplitude lateral do zigzag (metros/s)
#   zigzag_period : período da oscilação (segundos)
#
# Bots 1-3: linha reta, cruzam a rota do ego antes/sobre os obstáculos
# Bots 4-6: zigzag, navegam após os obstáculos (x > 35)

BOTS = [
    # ── linha reta ────────────────────────────────────────────────────────────
    dict(name="bot_1", x=85.0, y= 20.0, dx= 0.0, dy=-1.0, speed=0.6,
         pattern="straight"),  # entre WP1(70,0) e WP2(100,0), desce sul
    dict(name="bot_2", x=60.0, y=-45.0, dx= 0.0, dy= 1.0, speed=0.6,
         pattern="straight"),
    dict(name="bot_3", x=80.0, y= 35.0, dx= 0.3, dy=-1.0, speed=0.5,
         pattern="straight"),
    # ── zigzag suave (amp reduzida, período longo) ────────────────────────────
    dict(name="bot_4", x=40.0, y= 0.0,  dx= 1.0, dy= 0.0, speed=0.5,
         pattern="zigzag", zigzag_amp=0.6, zigzag_period=8.0),
    dict(name="bot_5", x=55.0, y= 15.0, dx= 1.0, dy=-0.3, speed=0.5,
         pattern="zigzag", zigzag_amp=0.5, zigzag_period=7.0),
    dict(name="bot_6", x=70.0, y=-12.0, dx= 1.0, dy= 0.2, speed=0.5,
         pattern="zigzag", zigzag_amp=0.6, zigzag_period=8.0),
]

def _bot_sdf(name: str) -> str:
    """Gera SDF de bot com static=true e caixa de colisão real.

    Usar SDF (não URDF) garante que static=true seja processado corretamente
    pelo ODE do Gazebo — mesmo que movido por set_model_state o bot é um
    obstáculo sólido: o eboat bate e para, igual aos cilindros estáticos."""
    return f"""<?xml version="1.0"?>
<sdf version="1.5">
  <model name="{name}">
    <static>true</static>
    <link name="link">
      <collision name="coll">
        <geometry>
          <box><size>4.0 1.8 1.4</size></box>
        </geometry>
        <surface>
          <contact><ode><min_depth>0.001</min_depth></ode></contact>
          <friction><ode><mu>1.0</mu><mu2>1.0</mu2></ode></friction>
        </surface>
      </collision>
      <visual name="vis">
        <geometry>
          <box><size>4.0 1.8 1.4</size></box>
        </geometry>
        <material>
          <ambient>0.9 0.45 0.0 1</ambient>
          <diffuse>0.9 0.45 0.0 1</diffuse>
          <emissive>0.3 0.15 0.0 1</emissive>
        </material>
      </visual>
    </link>
  </model>
</sdf>"""


# ── Helpers ──────────────────────────────────────────────────────────────────

def yaw_from_dir(dx: float, dy: float) -> float:
    return math.atan2(dy, dx)

def yaw_to_quat(yaw: float) -> Quaternion:
    return Quaternion(x=0.0, y=0.0, z=math.sin(yaw / 2), w=math.cos(yaw / 2))


# ── Spawn / Delete ────────────────────────────────────────────────────────────

def spawn_bot(bot: dict) -> bool:
    """Spawna bot como SDF static=true via spawn_sdf_model."""
    rospy.wait_for_service("/gazebo/spawn_sdf_model", timeout=15)
    srv  = rospy.ServiceProxy("/gazebo/spawn_sdf_model", SpawnModel)
    yaw  = yaw_from_dir(bot["dx"], bot["dy"])
    pose = Pose(
        position=Point(x=bot["x"], y=bot["y"], z=0.3),
        orientation=yaw_to_quat(yaw),
    )
    sdf = _bot_sdf(bot["name"])
    try:
        resp = srv(
            model_name=bot["name"],
            model_xml=sdf,
            robot_namespace="",
            initial_pose=pose,
            reference_frame="world",
        )
    except rospy.ServiceException as e:
        print(f"[spawn_bots] ERRO ao spawnar {bot['name']}: {e}")
        return False

    if resp.success:
        print(f"[spawn_bots] ✓ {bot['name']:8s}  "
              f"pos=({bot['x']:5.1f}, {bot['y']:5.1f})  "
              f"speed={bot['speed']:.1f} m/s  [SDF static]")
    else:
        print(f"[spawn_bots] ✗ {bot['name']}: {resp.status_message}")
    return resp.success


def delete_bot(name: str):
    try:
        rospy.wait_for_service("/gazebo/delete_model", timeout=5)
        srv  = rospy.ServiceProxy("/gazebo/delete_model", DeleteModel)
        resp = srv(name)
        print(f"[spawn_bots] {'✓' if resp.success else '✗'} Removido {name}")
    except Exception as e:
        print(f"[spawn_bots] Não foi possível remover {name}: {e}")


# ── Movimento via set_model_state ─────────────────────────────────────────────

def move_bot(bot: dict, stop_evt: threading.Event):
    """
    Move o bot a 20 Hz com dois padrões:
      straight : linha reta na direção (dx, dy)
      zigzag   : oscilação senoidal perpendicular à direção principal
    Reinicia ao ponto de origem quando sair da área útil [-20,120]×[-60,60].
    """
    pub  = rospy.Publisher("/gazebo/set_model_state", ModelState, queue_size=5)
    dt   = 1.0 / 20.0
    rate = rospy.Rate(20)

    # Direção principal normalizada
    mag  = math.sqrt(bot["dx"]**2 + bot["dy"]**2)
    mvx  = bot["dx"] / mag * bot["speed"]   # velocidade principal x
    mvy  = bot["dy"] / mag * bot["speed"]   # velocidade principal y

    # Vetor perpendicular (rotação 90° anti-horário)
    pvx = -mvy / bot["speed"]
    pvy =  mvx / bot["speed"]

    px, py = bot["x"], bot["y"]
    t0 = time.time()
    time.sleep(1.5)   # aguarda spawn estabilizar

    while not stop_evt.is_set() and not rospy.is_shutdown():
        t = time.time() - t0

        if bot.get("pattern") == "zigzag":
            # Oscilação senoidal na direção perpendicular
            amp    = bot.get("zigzag_amp", 1.0)
            period = bot.get("zigzag_period", 4.0)
            osc    = amp * math.sin(2 * math.pi * t / period)
            vx = mvx + pvx * osc
            vy = mvy + pvy * osc
        else:
            vx, vy = mvx, mvy

        px += vx * dt
        py += vy * dt

        # Reinicia ao sair da área útil
        if not (-20 < px < 120 and -60 < py < 60):
            px, py = bot["x"], bot["y"]
            t0 = time.time()

        # Orientação aponta para a direção atual de movimento
        yaw  = yaw_from_dir(vx, vy)
        quat = yaw_to_quat(yaw)

        state = ModelState()
        state.model_name       = bot["name"]
        state.pose.position.x  = px
        state.pose.position.y  = py
        state.pose.position.z  = 0.3
        state.pose.orientation = quat
        state.twist.linear.x   = vx
        state.twist.linear.y   = vy
        state.reference_frame  = "world"
        pub.publish(state)
        rate.sleep()


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--delete", action="store_true",
                        help="Remove todos os bots e sai")
    parser.add_argument("--bots", type=int, default=len(BOTS),
                        help=f"Quantos bots spawnar (max={len(BOTS)})")
    args = parser.parse_args()

    rospy.init_node("spawn_bots", anonymous=True)

    if args.delete:
        print("[spawn_bots] Removendo bots...")
        for bot in BOTS:
            delete_bot(bot["name"])
        return

    print("\n[spawn_bots] Spawnando bots como SDF static=true...")
    selected = BOTS[: args.bots]

    spawned = []
    for bot in selected:
        if spawn_bot(bot):
            spawned.append(bot)
        time.sleep(0.5)

    if not spawned:
        print("[spawn_bots] Nenhum bot spawnado.")
        return

    print(f"\n[spawn_bots] {len(spawned)} bot(s) em movimento. Ctrl+C para parar.\n")

    stop_evt = threading.Event()
    threads  = [
        threading.Thread(target=move_bot, args=(b, stop_evt), daemon=True)
        for b in spawned
    ]
    for t in threads:
        t.start()

    try:
        rospy.spin()
    except KeyboardInterrupt:
        pass
    finally:
        stop_evt.set()
        for t in threads:
            t.join(timeout=2.0)
        print("\n[spawn_bots] Removendo bots...")
        for bot in spawned:
            delete_bot(bot["name"])
        print("[spawn_bots] Pronto.")


if __name__ == "__main__":
    main()
