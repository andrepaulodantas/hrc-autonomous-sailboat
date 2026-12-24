#!/usr/bin/env python3

# -->PYTHON UTIL
import time
import random
import numpy as np
import glob
import sys
from datetime import datetime
import sys
import os
import signal
import subprocess

import pandas as pd

from matplotlib import pyplot as plt

from simple_pid import PID

# Add parent dir so esailor_gym is found when running from OFICIAL/
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))

# -->ROS
import rospy

# -->GYM
import gymnasium as gym

# -->GAZEBO
import esailor_gym
from std_srvs.srv import Empty
from std_msgs.msg import Float32, Int16, Float32MultiArray
from gazebo_msgs.srv import SetModelState, GetModelState, SpawnModel, DeleteModel, SetPhysicsProperties, GetPhysicsProperties
from geometry_msgs.msg import Point, Pose, Vector3
from gazebo_msgs.msg import ODEPhysics, ModelState
from sensor_msgs.msg import LaserScan
from tf.transformations import quaternion_from_euler

# -->STABLE-BASELINES3
from stable_baselines3 import PPO, SAC, A2C
from stable_baselines3.common.callbacks import CheckpointCallback, EvalCallback

# -->PYTORCH
import torch as th
import math as _math

# ── Bots dinâmicos (mesmo setup do esailorA*PID-OFICIALv4.py) ────────────────
_BOTS_CFG_HRC = [
    dict(name="bot_1", x0=85.0, y0= 20.0),
    dict(name="bot_2", x0=60.0, y0=-45.0),
    dict(name="bot_3", x0=80.0, y0= 35.0),
    dict(name="bot_4", x0=40.0, y0=  0.0),
    dict(name="bot_5", x0=55.0, y0= 15.0),
    dict(name="bot_6", x0=70.0, y0=-12.0),
]
BOT_COLL_DIST_HRC = 2.0   # contato físico real (SDF static bloqueia antes de 2m centro-a-centro)

import matplotlib.patches as patches

from fpdf import FPDF
from matplotlib.backends.backend_pdf import PdfPages

from esailor_gym.envs.eboatEnvs import HighLevelAgent, LowLevelAgent, CuriosityModule, HierarchicalAgent, EboatV3_v0

# Verifica se a GPU está disponível
device = th.device("cuda" if th.cuda.is_available() else "cpu")
print(f"Using device: {device}")

print(th.cuda.is_available())
print(th.cuda.get_device_name(0))

if device.type == 'cuda':
    print(f"Using GPU: {th.cuda.get_device_name(0)}")
    print(f"Memory Usage:")
    print(f"Allocated: {th.cuda.memory_allocated(0)/1024**3} GB")
    print(f"Cached: {th.cuda.memory_reserved(0)/1024**3} GB")


class LowLevelAgent:
    def __init__(self):
        # Remove the need for env_id
        self.model = None  # Initialize the model here, no environment needed.

    def load_model(self, model):
        # Load a pre-trained model or define a new one
        self.model = model

    def step(self, observation, goal):
        if self.model:
            action, _ = self.model.predict(
                np.append(observation, goal), deterministic=True)
            return action
        else:
            # Define some default action logic if no model is loaded
            action = np.zeros(3)  # For example, set default action to zeros
            return action

# CuriosityModule class


class CuriosityModule:
    def __init__(self):
        self.visited_states = []

    def calculate_intrinsic_reward(self, state):
        novelty = min(np.linalg.norm(state - np.array(vs))
                      for vs in self.visited_states) if self.visited_states else 1.0
        self.visited_states.append(state)
        return novelty

# HierarchicalAgent class


class HierarchicalAgent:
    def __init__(self, high_level_agent, low_level_agent, curiosity_module):
        self.high_level_agent = high_level_agent
        self.low_level_agent = low_level_agent
        self.curiosity_module = curiosity_module

    def step(self, observation):
        goal = self.high_level_agent.step(observation)
        action = self.low_level_agent.step(observation, goal)
        return action


class HighLevelAgent:
    def __init__(self, waypoints, grid):
        self.waypoints = waypoints  # Waypoints principais
        self.current_index = 0
        self.global_path = []  # Caminho calculado pelo A*
        self.grid = grid  # Grade para o A* (0 = livre, 1 = obstáculo)
        self.recalculate_global_path = True  # Flag para recalcular o caminho global
        self.saved_paths = []  # Para salvar os caminhos
        self.temporary_waypoints = []  # Inicializar a lista de waypoints temporários
        self.num_temp_waypoints = 5  # Número de waypoints temporários reduzido para 5

    @property
    def current_waypoint(self):
        # Usa o próximo ponto do caminho global ou o waypoint principal
        if self.global_path:
            return self.global_path[0]
        return self.waypoints[self.current_index]

    def step(self, observation):
        current_position = np.array([observation[0], observation[1]])
        goal = self.waypoints[self.current_index]

        # Se o caminho global precisar ser recalculado ou ainda não foi calculado
        if self.recalculate_global_path or not self.global_path:
            start = (int(current_position[0]), int(current_position[1]))
            goal = (int(goal[0]), int(goal[1]))
            print(f"Calculating A* path from {start} to {goal}")

            # Tentar calcular o caminho global com A*
            self.global_path = self.a_star_path(start, goal, self.grid)

            # Se não houver caminho, gerar waypoints temporários
            if not self.global_path:
                print(f"No path found from {start} to {goal}")
                self.generate_temporary_waypoints(current_position, goal)
            else:
                print(f"Global path: {self.global_path}")
                self.recalculate_global_path = False  # Desativa recalculação até novo progresso
                # Salva uma cópia do caminho atual
                self.saved_paths.append(self.global_path.copy())

        # Usar o próximo ponto do caminho global ou o waypoint temporário
        target_waypoint = self.global_path[0] if self.global_path else goal

        # Verificar se estamos próximos ao waypoint
        if np.linalg.norm(current_position - target_waypoint) < 5.0:
            if self.global_path:
                print(f"Reached global path waypoint: {self.global_path[0]}")
                self.global_path.pop(0)
            else:
                print(
                    f"Reached main waypoint: {self.waypoints[self.current_index]}")
                self.current_index = (
                    self.current_index + 1) % len(self.waypoints)
                # Recalcula o caminho global para o próximo waypoint
                self.recalculate_global_path = True

        return target_waypoint

    # Método A* para planejamento global
    def a_star_path(self, start, goal, grid):
        open_set = {start}
        came_from = {}
        g_score = {start: 0}
        f_score = {start: np.linalg.norm(np.array(start) - np.array(goal))}

        print(f"Starting A* from {start} to {goal}")

        while open_set:
            current = min(open_set, key=lambda x: f_score.get(x, float('inf')))
            print(f"Current Node: {current}")

            if current == goal:
                print("Goal reached")
                return self.reconstruct_path(came_from, current)

            open_set.remove(current)
            for neighbor in self.get_neighbors(current, grid):
                print(f"Checking neighbor: {neighbor}")
                tentative_g_score = g_score[current] + \
                    np.linalg.norm(np.array(current) - np.array(neighbor))

                if tentative_g_score < g_score.get(neighbor, float('inf')):
                    came_from[neighbor] = current
                    g_score[neighbor] = tentative_g_score
                    f_score[neighbor] = tentative_g_score + \
                        np.linalg.norm(np.array(neighbor) - np.array(goal))
                    open_set.add(neighbor)

        print(f"No path found from {start} to {goal}")
        return None

    def get_neighbors(self, current, grid):
        # Garantindo que x e y sejam inteiros
        x, y = int(current[0]), int(current[1])
        neighbors = []
        for dx, dy in [(-1, 0), (1, 0), (0, -1), (0, 1)]:  # Movimentos possíveis
            if 0 <= x + dx < grid.shape[0] and 0 <= y + dy < grid.shape[1] and grid[x + dx, y + dy] != 1:
                neighbors.append((x + dx, y + dy))
        return neighbors

    def reconstruct_path(self, came_from, current):
        total_path = [current]
        while current in came_from:
            current = came_from[current]
            total_path.append(current)
        return total_path[::-1]

    def generate_temporary_waypoints(self, current_position, goal_position, trajectory, max_waypoints=50):
        """
        Gerar waypoints temporários ao longo do caminho percorrido pelo barco (trajectory).
        """
        path_distance = np.linalg.norm(goal_position - current_position)

        # Se a trajetória já existir, usá-la para gerar os waypoints temporários
        if len(trajectory) > 1:
            path_length = len(trajectory)
            # Espaçamento entre os waypoints temporários
            step_size = max(1, path_length // max_waypoints)

            waypoints = []
            for i in range(0, path_length, step_size):
                if i < path_length:
                    waypoints.append(trajectory[i])
                if len(waypoints) >= max_waypoints:
                    break

            self.temporary_waypoints = waypoints
        else:
            # Caso não haja trajetória anterior, gerar waypoints lineares entre a posição atual e o objetivo
            direction_unit = (goal_position - current_position) / \
                path_distance if path_distance > 0 else np.zeros_like(
                    current_position)
            waypoints = []
            for i in range(1, max_waypoints + 1):
                waypoint_position = current_position + direction_unit * \
                    (path_distance * (i / (max_waypoints + 1)))
                waypoints.append(waypoint_position)

            # Garantir que temos no máximo 5 waypoints
            self.temporary_waypoints = waypoints[:max_waypoints]

    def generate_temporary_waypoints_direct(self, current_position, goal_position, max_waypoints=5):
        """Gerar waypoints temporários diretamente entre a posição atual e o objetivo."""
        path_direction = goal_position - current_position
        path_distance = np.linalg.norm(path_direction)
        direction_unit = path_direction / \
            path_distance if path_distance > 0 else np.zeros_like(
                path_direction)

        waypoints = []
        for i in range(1, max_waypoints + 1):
            waypoint_position = current_position + direction_unit * \
                (path_distance * (i / (max_waypoints + 1)))
            waypoints.append(waypoint_position)

        # Garantir que temos no máximo 5 waypoints
        self.temporary_waypoints = waypoints[:self.num_temp_waypoints]

    def compute_attractive_force(self, goal, position):
        K_att = 15.0  # Ajustar conforme a necessidade
        d_goal = np.linalg.norm(goal - position)
        theta_goal = np.arctan2(goal[1] - position[1], goal[0] - position[0])
        F_att = K_att * np.tanh(d_goal)  # Tanh para limitar a força atrativa
        Fx_att = F_att * np.cos(theta_goal)
        Fy_att = F_att * np.sin(theta_goal)
        return np.array([Fx_att, Fy_att])

    def compute_repulsive_force(self, position, obstacles):
        K_rep = 5.0  # Ajustar conforme a necessidade
        d0 = 1.5
        F_rep = np.zeros(2)
        for obs in obstacles:
            d = np.linalg.norm(position - obs)
            if d < d0:
                F_rep_i = K_rep * (1.0 / d - 1.0 / d0) * (1.0 / (d**2))
                angle = np.arctan2(position[1] - obs[1], position[0] - obs[0])
                Fx_rep = F_rep_i * np.cos(angle)
                Fy_rep = F_rep_i * np.sin(angle)
                F_rep += np.array([Fx_rep, Fy_rep])
        return F_rep

    def plot_path(self):
        """ Função para plotar o caminho percorrido pelo barco e os waypoints temporários """
        plt.figure(figsize=(8, 8))

        # Plotar os waypoints principais
        main_waypoints = np.array(self.waypoints)
        plt.plot(main_waypoints[:, 0], main_waypoints[:,
                 1], 'go-', label="Waypoints Principais")

        # Plotar o caminho gerado (global ou temporário)
        for path in self.saved_paths:
            path = np.array(path)
            plt.plot(path[:, 0], path[:, 1], 'b--', label="Caminho Global A*")

        # Plotar os waypoints temporários
        if self.temporary_waypoints:
            temp_wp = np.array(self.temporary_waypoints)
            plt.plot(temp_wp[:, 0], temp_wp[:, 1], 'ro-',
                     label="Waypoints Temporários")

        plt.legend()
        plt.xlabel('X')
        plt.ylabel('Y')
        plt.title('Caminho do Barco e Waypoints Temporários')
        plt.grid(True)
        plt.show()


class esailor():
    def __init__(self):
        random_number = random.randint(10000, 15000)
        self.port_ros = str(random_number)
        self.port_gazebo = str(random_number + 1)

        self.HOME = os.path.expanduser('~')

        self._roslaunch = None
        self._physics_properties = None
        self._pause = None
        self._unpause = None
        self._holdPhysiscsProperties = False
        self.DMAX = 1.0
        self.laser_scan = np.zeros(5, dtype=float)

        # Inicializar a corrente oceânica (valores de exemplo)
        self.current_speed = 0.00  # Velocidade da corrente oceânica em m/s
        self.current_direction_deg = 0.0  # Direção da corrente em graus

        # Initialize wind_directions
        self.wind_directions = np.array(
            [-150, -135, -90, -45, -5, 5, 45, 90, 135, 150])

        self.temporary_waypoints = []

    def _autoSarch4EmptyOceanLaunchFile(self):
        print("As the user did not provide a viable launch file, I will search for one.\nThis may take a while, please wait!")
        files = glob.glob(os.path.join(
            self.HOME, "**/*empty_ocean.launch"), recursive=True)
        path2launchfile = None
        if len(files) > 0:
            path2launchfile = files[0]
            del (files)
        else:
            path2launchfile = input(
                "\nI did not find a viable launch file!\nPlease provide an valid path:\n")
            if ((len(path2launchfile) > 0) & (not (os.path.exists(path2launchfile)))) | (len(path2launchfile) == 0):
                raise IOError("File " + path2launchfile + " does not exist")

        with open(self.logfile, "a") as f:
            f.writelines(
                f"\nLaunch file used to start the simulation: {path2launchfile}\n")

        return path2launchfile

    def launchGazeboSimulation(self, path2launchfile=None):
        os.environ["ROS_MASTER_URI"] = "http://localhost:" + self.port_ros
        os.environ["GAZEBO_MASTER_URI"] = "http://localhost:" + \
            self.port_gazebo

        self.logfile = "esailor_" + self.port_ros + ".log"
        with open(self.logfile, "w") as f:
            f.writelines("ROS_MASTER_URI = http://localhost:" +
                         self.port_ros + "\n")
            f.writelines("GAZEBO_MASTER_URI = http://localhost:" +
                         self.port_gazebo + "\n")

        if path2launchfile is None:
            path2launchfile = self._autoSarch4EmptyOceanLaunchFile()

        ros_path = os.path.dirname(
            subprocess.check_output(["which", "roscore"]))
        self._roslaunch = subprocess.Popen([sys.executable, os.path.join(
            ros_path, b"roslaunch"), "-p", self.port_ros, path2launchfile, "gzserver_only:=true"])

        try:
            rospy.init_node(f"esailor", anonymous=True)
        except:
            print("ROSMASTER is not running!")
            print(time.time())
            self.close()
            exit(1)

        # Aguardando o Gazebo estar pronto
        time.sleep(15)  # Espera até que o Gazebo esteja totalmente carregado

        self._pause = rospy.ServiceProxy('/gazebo/pause_physics', Empty)
        self._unpause = rospy.ServiceProxy('/gazebo/unpause_physics', Empty)
        self._physics_properties = rospy.ServiceProxy(
            "/gazebo/get_physics_properties", GetPhysicsProperties)

    def get_model_state(model_name, relative_entity_name="world"):
        rospy.wait_for_service('/gazebo/get_model_state')
        try:
            get_model_state = rospy.ServiceProxy(
                '/gazebo/get_model_state', GetModelState)
            model_state = get_model_state(model_name, relative_entity_name)
            return model_state
        except rospy.ServiceException as e:
            rospy.logerr(f"Service call failed: {e}")
            return None

    def getPhysicsProperties(self):
        if self._roslaunch is None:
            print("There is no simulation running!")
            return None
        else:
            rospy.wait_for_service('/gazebo/get_physics_properties')
            print("\n\n-------------------------------------")
            print(self._physics_properties())
            print("-------------------------------------\n")
            return self._physics_properties()

    def setPhysicsProperties(self, time_step=None, max_update_rate=None, gravity=None, ode_config=None):
        if time_step is None:
            time_step = self._physics_properties().time_step
        if max_update_rate is None:
            max_update_rate = self._physics_properties().max_update_rate
        if gravity is None:
            gravity = self._physics_properties().gravity
        if ode_config is None:
            ode_config = self._physics_properties().ode_config

    def holdPhysicsProperties(self, val=True):
        self._holdPhysiscsProperties = val

    def pauseSim(self, val=True):
        if val & (self._pause is not None):
            rospy.wait_for_service("/gazebo/pause_physics")
            try:
                self._pause()
            except (rospy.ServiceException) as e:
                print(("/gazebo/pause_physics service call failed!"))
        elif not (val) & (self._unpause is not None):
            rospy.wait_for_service("/gazebo/unpause_physics")
            try:
                self._unpause()
            except (rospy.ServiceException) as e:
                print(("/gazebo/unpause_physics service call failed!"))

    def _checkPhysicsProperties(self, timestep=0.01, max_update_rate=100.0):
        rospy.wait_for_service('/gazebo/get_physics_properties')
        if not (self._physics_properties().pause):
            self.pauseSim()

        if (self._physics_properties().time_step != 0.01) | (self._physics_properties().max_update_rate != 0):
            rospy.wait_for_service('/gazebo/set_physics_properties')
            set_physics_properties = rospy.ServiceProxy(
                "/gazebo/set_physics_properties", SetPhysicsProperties)
            try:
                result = set_physics_properties(time_step=np.float64(timestep),
                                                max_update_rate=np.float64(
                                                    max_update_rate),
                                                gravity=self._physics_properties().gravity,
                                                ode_config=self._physics_properties().ode_config)
            except rospy.ServiceException:
                result = "/gazebo/SetPhysicsProperties service call failed"

        rospy.wait_for_service('/gazebo/get_physics_properties')

    def checkEnv(self, envid="Eboat93-v1"):
        if self._roslaunch is None:
            print(
                "Gazebo simulation was not started by the user.\nStarting simulation with empty ocean world.")
            self.launchGazeboSimulation(
                os.path.expanduser("~/yara_ws/src/eboat_gazebo/launch/empty_ocean.launch"))

        if not (self._holdPhysiscsProperties):
            self._checkPhysicsProperties()

        env = gym.make(envid)

        for _ in range(3):
            _, _ = env.reset()
            for i in range(10):
                _, _, _, _, _ = env.step([1, 0, 0.2])

    def training(self,
                 rlagent="PPO",
                 policy="MlpPolicy",
                 envid="Eboat103-v0",
                 numofsteps=100000,
                 refmodel=None,
                 actor=[32, 32],
                 critic=[32, 32],
                 sufix="esailor",
                 logdir="logs",
                 env_class=None,
                 extra_callbacks=None):

        # --> LAUNCH GAZEBO SIMULATION IF IT IS NOT RUNNING YET
        if self._roslaunch is None:
            print(
                "Gazebo simulation was not started by the user.\nStarting simulation with empty ocean world.")
            self.launchGazeboSimulation(
                os.path.expanduser("~/yara_ws/src/eboat_gazebo/launch/empty_ocean.launch"))

        # --> ADJUST PHYSICS PROPERTIES
        if not self._holdPhysiscsProperties:
            self._checkPhysicsProperties(max_update_rate=0)

        # Define or load the grid (example: 100x100 grid with no obstacles, you should update this according to your environment)
        # Example grid, where 0 is free and 1 is an obstacle
        grid = np.zeros((100, 100))

        # Initialize hierarchical agent
        waypoints = [np.array([100.0, 0.0]), np.array(
            [50.0, 50.0]), np.array([0.0, 0.0])]
        high_level_agent = HighLevelAgent(
            waypoints=waypoints, grid=grid)  # Pass the grid here
        low_level_agent = LowLevelAgent()
        curiosity_module = CuriosityModule()
        self.hierarchical_agent = HierarchicalAgent(
            high_level_agent, low_level_agent, curiosity_module)

        sufix += "_A"
        for val in actor:
            sufix += f"{val}"
        sufix += "_C"
        for val in critic:
            sufix += f"{val}"
        sufix += "_" + datetime.now().strftime("%d%m%Y_%H_%M_%S")

        # --> START GYMNASIUM ENVIRONMENT
        _EnvClass = env_class if env_class is not None else EboatV3_v0
        env = _EnvClass(hierarchical_agent=self.hierarchical_agent)

        if not os.path.exists(logdir):
            os.makedirs(logdir)

        policy_kwargs = dict(activation_fn=th.nn.ReLU,
                             net_arch=(dict(pi=actor, vf=critic))
                             )

        if rlagent == "SAC":
            models_dir = f"models/SAC/{sufix}"
            tb_log_name = f"SAC_{sufix}"

            if not os.path.exists(models_dir):
                os.makedirs(models_dir)

            model = SAC(policy=policy,
                        env=env,
                        batch_size=64,
                        ent_coef=0.001,
                        tensorboard_log=logdir,
                        policy_kwargs=policy_kwargs,
                        device=device)  # Ensure the model uses GPU if available

        else:
            models_dir = f"models/PPO/{sufix}"
            tb_log_name = f"PPO_{sufix}"

            if not os.path.exists(models_dir):
                os.makedirs(models_dir)

            model = PPO(policy=policy,
                        env=env,
                        ent_coef=0.005,      # aumentado: mais exploração, menos overfitting
                        n_steps=2048,
                        batch_size=64,
                        n_epochs=10,
                        gamma=0.99,
                        gae_lambda=0.95,
                        clip_range=0.2,
                        clip_range_vf=None,
                        learning_rate=0.0003,
                        tensorboard_log=logdir,
                        policy_kwargs=policy_kwargs,
                        device=device)

        if device.type == 'cuda':
            print(f"Using GPU: {th.cuda.get_device_name(0)}")
            print(f"Memory Usage:")
            print(f"Allocated: {th.cuda.memory_allocated(0)/1024**3} GB")
            print(f"Cached: {th.cuda.memory_reserved(0)/1024**3} GB")

        if refmodel is not None:
            model.set_parameters(refmodel.get_parameters())
            # Preserva o contador de steps para retomar do ponto correto
            model.num_timesteps = refmodel.num_timesteps
            model._episode_num = getattr(refmodel, '_episode_num', 0)

        checkpoint_callback = CheckpointCallback(save_freq=10000,
                                                 save_path=models_dir,
                                                 name_prefix="esailor_model",
                                                 save_replay_buffer=True,
                                                 save_vecnormalize=True,
                                                 )

        # EvalCallback: avalia o modelo a cada 50k steps usando o mesmo ambiente
        # (equivalente à validação em RL — sem atualizar pesos, apenas mede performance)
        # Salva o melhor modelo automaticamente em models_dir/best/
        eval_callback = EvalCallback(eval_env=env,
                                     best_model_save_path=f"{models_dir}/best",
                                     log_path=f"{logdir}/eval",
                                     eval_freq=50000,
                                     n_eval_episodes=5,
                                     deterministic=True,
                                     render=False,
                                     warn=False)

        callbacks = [checkpoint_callback, eval_callback]
        if extra_callbacks:
            callbacks = extra_callbacks + callbacks

        model.learn(total_timesteps=numofsteps,
                    log_interval=1,
                    tb_log_name=tb_log_name,
                    callback=callbacks,
                    reset_num_timesteps=False,
                    progress_bar=False if extra_callbacks else True,
                    )

        if not os.path.exists(f"{models_dir}/esailor_model_{numofsteps}_steps.zip"):
            model.save(f"{models_dir}/esailor_model_{numofsteps}_steps")

    def spawnURDFModel(self, model_namespace, descriptor_file, ipose=None):
        spawn_urdf = rospy.ServiceProxy("/gazebo/spawn_urdf_model", SpawnModel)
        if ipose is None:
            ipose = Pose()
            ipose.position.x = 0.0
            ipose.position.y = 0.0
            ipose.position.z = 0.0
        count = 0
        spawnflag = "Fail"
        while (spawnflag == "Fail") & (count < 18):
            with open(f"{descriptor_file}.urdf", "r") as f:
                urdffile = f.read()
                try:
                    result = spawn_urdf(model_name=model_namespace,
                                        model_xml=urdffile,
                                        robot_namespace=model_namespace,
                                        initial_pose=ipose,
                                        reference_frame="world")
                    spawnflag = "Success"
                except rospy.ServiceException:
                    result = "/gazebo/SpawnModel service call failed"
                    count += 1
                    time.sleep(5)
        print(
            f"\n\n===========================\n{result}\n===========================\n")

    def spawnSDFModel(self, model_namespace, descriptor_file_path, ipose=None):
        rospy.wait_for_service("/gazebo/spawn_sdf_model")
        spawn_sdf = rospy.ServiceProxy("/gazebo/spawn_sdf_model", SpawnModel)
        if ipose is None:
            ipose = Pose()
            ipose.position.x = 100.0
            ipose.position.y = 0.0
            ipose.position.z = 0.0

        with open(descriptor_file_path, "r") as f:
            sdffile = f.read()
            try:
                result = spawn_sdf(model_name=model_namespace,
                                   model_xml=sdffile,
                                   robot_namespace=model_namespace,
                                   initial_pose=ipose,
                                   reference_frame="world")
            except rospy.ServiceException:
                result = "/gazebo/SpawnModel service call failed"
            print(
                f"\n\n===========================\n{result}\n===========================\n")

    def delete_model(self, model_name):
        rospy.wait_for_service("/gazebo/get_model_state")
        get_state = rospy.ServiceProxy(
            "/gazebo/get_model_state", GetModelState)

        try:
            model_state = get_state(model_name)
            if not model_state.success:
                print(f"Model {model_name} does not exist, skipping deletion.")
                return
        except rospy.ServiceException:
            print(
                f"Failed to get the state of {model_name}, skipping deletion.")
            return

        rospy.wait_for_service("/gazebo/delete_model")
        try:
            delmodel = rospy.ServiceProxy("/gazebo/delete_model", DeleteModel)
            result = delmodel(model_name)
            print(f"Model {model_name} deleted: {result.success}")
        except rospy.ServiceException as e:
            print(f"DeleteModel service call failed: {e}")

    def setState(self, model_name, ipose):
        state = ModelState()
        state.model_name = model_name
        state.reference_frame = "world"
        state.pose = ipose
        state.twist.linear.x = 0
        state.twist.linear.y = 0
        state.twist.linear.z = 0
        state.twist.angular.x = 0
        state.twist.angular.y = 0
        state.twist.angular.z = 0

        rospy.wait_for_service('/gazebo/set_model_state')
        set_state = rospy.ServiceProxy(
            '/gazebo/set_model_state', SetModelState)
        try:
            result = set_state(state)
            assert result.success is True
        except rospy.ServiceException:
            print("/gazebo/set_model_state service call failed")

    def _laser_scan_callback(self, data):
        laser_ranges = np.asarray(data.ranges)
        laser_ranges[laser_ranges == np.inf] = data.range_max

        # Grupo 4: Cobrirá os primeiros 144 feixes
        self.laser_scan[4] = np.min(laser_ranges[0:144])
        # Grupo 3: Cobrirá do feixe 145 ao 288
        self.laser_scan[3] = np.min(laser_ranges[144:288])
        # Grupo 2: Cobrirá do feixe 289 ao 432
        self.laser_scan[2] = np.min(laser_ranges[288:432])
        # Grupo 1: Cobrirá do feixe 433 ao 576
        self.laser_scan[1] = np.min(laser_ranges[432:576])
        # Grupo 0: Cobrirá os últimos 144 feixes
        self.laser_scan[0] = np.min(laser_ranges[576:720])

        print(f"Laser Scan Data: {self.laser_scan}")

    def nav(self, model, boomAng_pub, rudderAng_pub, propPwr_pub, model_namespace="eboat"):
        duration = 0
        mission = True
        actionVec = []
        states_and_actions = []

        while mission and duration < 180:
            obsData = None
            while obsData is None:
                try:
                    obsData = rospy.wait_for_message(f"/{model_namespace}/mission_control/observations",
                                                     Float32MultiArray,
                                                     timeout=20).data
                    obs = np.array(obsData)
                except:
                    pass

            # Previsão de ação pelo modelo treinado
            action, _ = model.predict(self.rescaleObs(obs, dzones=[self.DMAX]))

            # Publica as ações para o barco no sistema ROS
            actionVec = [((action[0] + 1) * 45.0),
                         (action[1] * 60.0), int(action[2] * 5)]
            boomAng_pub.publish(actionVec[0])
            rudderAng_pub.publish(actionVec[1])
            propPwr_pub.publish(actionVec[2])

            # Armazena os estados e ações
            states_and_actions.append(list(obs) + actionVec)

            # Verificar se o barco está próximo ao waypoint
            if obs[0] <= 5:
                mission = False
            else:
                duration += 1

        return states_and_actions

    def rescaleObs(self, observations, dzones):
        robs = np.zeros(12, dtype=np.float32)

        # Normalizando as observações:
        robs[0] = 2 * (observations[0] / self.DMAX) - \
            1  # Distância para o waypoint
        robs[1] = observations[1] / 180.0  # Ângulo de direção para o waypoint
        robs[2] = observations[2] / 10  # Velocidade de avanço
        robs[3] = observations[3] / 15 - 1  # Velocidade do vento
        robs[4] = observations[4] / 180.0  # Direção do vento
        robs[5] = (observations[5] / 45.0) - 1  # Ângulo da vela
        robs[6] = observations[6] / 60.0  # Ângulo do leme
        robs[7] = observations[7] / 5.0  # Potência do motor
        robs[8] = observations[8] / 180.0  # Ângulo de rotação

        # Adiciona as distâncias dos obstáculos
        robs[9] = dzones[0] / 20.0 - 1

        # Adiciona a força da corrente oceânica
        F_current = self.ocean_current_polar_to_cartesian(
            self.current_speed, self.current_direction_deg)
        robs[10] = F_current[0]  # Componente x da corrente
        robs[11] = F_current[1]  # Componente y da corrente

        return robs

    def delete_model(self, model_name):
        try:
            delmodel = rospy.ServiceProxy("/gazebo/delete_model", DeleteModel)
            rospy.wait_for_service("/gazebo/delete_model")
            result = delmodel(model_name)
            print(f"Model {model_name} deleted: {result.success}")
        except rospy.ServiceException as e:
            print(f"DeleteModel service call failed: {e}")

    def get_model_state(self, model_name, relative_entity_name="world"):
        rospy.wait_for_service('/gazebo/get_model_state')
        try:
            get_model_state = rospy.ServiceProxy(
                '/gazebo/get_model_state', GetModelState)
            model_state = get_model_state(model_name, relative_entity_name)
            return model_state
        except rospy.ServiceException as e:
            rospy.logerr(f"Service call failed: {e}")
            return None

    @staticmethod
    def cartesian_to_polar(x, y):
        radius = np.sqrt(x**2 + y**2)
        angle = np.arctan2(y, x)
        return radius, angle

    def ocean_current_polar_to_cartesian(self, speed, direction_deg):
        direction_rad = np.deg2rad(direction_deg)
        x_current = speed * np.cos(direction_rad)
        y_current = speed * np.sin(direction_rad)
        return np.array([x_current, y_current])

    def spawn_star_waypoints(self):
        sdffilepath = os.path.expanduser("~/yara_ws/src/eboat_description/models/wayPointMarker/model.sdf")
        if not os.path.isfile(sdffilepath):
            raise IOError(
                f"File wayPointMarker/model.sdf does not exist at {sdffilepath}")

        # Define apenas um waypoint à frente do agente
        star_points = [
            (100, 0)  # Um único waypoint à frente
        ]

        self.waypoints = []
        for i, (x, y) in enumerate(star_points):
            waypoint_name = f"wayPointMarker_{i}"
            self.delete_model(waypoint_name)
            ipose = Pose()
            ipose.position.x = x
            ipose.position.y = y
            rospy.wait_for_service("/gazebo/spawn_sdf_model")
            spawn_sdf = rospy.ServiceProxy(
                "/gazebo/spawn_sdf_model", SpawnModel)
            with open(sdffilepath, "r") as f:
                sdffile = f.read()
                result = spawn_sdf(model_name=waypoint_name, model_xml=sdffile,
                                   robot_namespace=waypoint_name, initial_pose=ipose, reference_frame="world")
                print(f"Waypoint {i} spawn result: {result.success}")
            self.waypoints.append((x, y))
            print(
                f"Waypoint {i} position: x={ipose.position.x}, y={ipose.position.y}")

    def create_static_obstacles(self, waypoints):
        sdffilepath = os.path.expanduser("~/yara_ws/src/eboat_description/models/box2/model.sdf")
        if not os.path.isfile(sdffilepath):
            raise IOError(
                f"File box2/model.sdf does not exist at {sdffilepath}")

        obstacle_positions = [(20, 0), (25, 10), (20, 2),
                              (30, -5), (20, -2), (20, -5), (20, -7), (20, -10)]
        for i, (x, y) in enumerate(obstacle_positions):
            obstacle_name = f"obstacle_{i}"
            self.delete_model(obstacle_name)
            ipose = Pose()
            ipose.position.x = x
            ipose.position.y = y
            self.spawnSDFModel(obstacle_name, sdffilepath, ipose)
            print(f"Static obstacle {i} at position x={x}, y={y} created.")
        return obstacle_positions

    def createObstacles(self, num_obstacles=10):
        return self.create_static_obstacles()

    def plot_wind(self, ax, wind_speed, wind_angle):
        ax.quiver(0, 0, 20, wind_speed * np.cos(np.deg2rad(wind_angle)), wind_speed * np.sin(np.deg2rad(wind_angle)),
                  angles='xyz', scale_units='xyz', scale=0.1, color='green', label="Wind")
        ax.legend()

    def plot_wind_compass(self, ax, wind_speed, wind_angle):
        ax.quiver(0, 0, wind_speed * np.cos(np.deg2rad(wind_angle)), wind_speed * np.sin(np.deg2rad(wind_angle)),
                  angles='xy', scale_units='xy', scale=1, color='green', label='Wind')
        ax.set_xlim(-10, 10)
        ax.set_ylim(-10, 10)
        ax.set_aspect('equal')
        ax.legend()

    def testModel2(self, model, baseDistance=50.0, rlagent="PPO", wind_speed_knots=3, obstacles=False, sail_controller=None, csv_tag="PPO_APF"):
        self.temporary_waypoints = []
        trajectory = []  # Lista para armazenar a trajetória do barco

        # Lista para armazenar dados da trajetória em formato detalhado
        trajectory_data = []
        real_trajectory = []

        # Função para converter a velocidade do vento para a escala de Beaufort
        def beaufort_scale(wind_speed_knots):
            if wind_speed_knots < 1:
                return 0  # Calm
            elif 1 <= wind_speed_knots <= 3:
                return 1  # Light air
            elif 4 <= wind_speed_knots <= 6:
                return 2  # Light breeze
            elif 7 <= wind_speed_knots <= 10:
                return 3  # Gentle breeze
            elif 11 <= wind_speed_knots <= 16:
                return 4  # Moderate breeze
            elif 17 <= wind_speed_knots <= 21:
                return 5  # Fresh breeze
            elif 22 <= wind_speed_knots <= 27:
                return 6  # Strong breeze
            elif 28 <= wind_speed_knots <= 33:
                return 7  # Near gale
            elif 34 <= wind_speed_knots <= 40:
                return 8  # Gale
            else:
                return 12  # Hurricane force

        # Calcular a escala de Beaufort
        beaufort_level = beaufort_scale(wind_speed_knots)
        print(
            f"Beaufort Level: {beaufort_level} for wind speed: {wind_speed_knots} knots")

        # Definir a velocidade do motor com base na escala de Beaufort
        if beaufort_level >= 5:  # Ventos fortes, motor desligado
            motor_speed = 0
        else:
            # Motor varia de 0 a 5V
            motor_speed = min(wind_speed_knots / 5.0, 5.0)

        # Inicializar o agente hierárquico, se necessário
        if not hasattr(self, 'hierarchical_agent'):
            # Garantir que o grid cobre todo o espaço
            grid = np.zeros((150, 150))
            obstacle_positions = [(x, y) for x in range(20, 80, 10)
                                  for y in range(-10, 10, 10)]  # Exemplo

            waypoints = [np.array([baseDistance, 0])]  # Um waypoint inicial
            high_level_agent = HighLevelAgent(waypoints=waypoints, grid=grid)
            low_level_agent = LowLevelAgent()
            curiosity_module = CuriosityModule()
            self.hierarchical_agent = HierarchicalAgent(
                high_level_agent, low_level_agent, curiosity_module)

        if self._roslaunch is None:
            print(
                "Gazebo simulation was not started by the user.\nStarting simulation with empty ocean world.")
            self.launchGazeboSimulation()

        rospy.wait_for_service('/gazebo/get_physics_properties')

        # Carregar e iniciar o modelo do barco
        modelname = f"eboat4"
        files = glob.glob(os.path.join(
            self.HOME, f"**/*{modelname}.urdf.xacro"), recursive=True)
        if len(files) > 0:
            urdffilepath = files[0]
        else:
            raise IOError(f"File {modelname}.urdf.xacro does not exist")

        os.system(f"xacro {urdffilepath} > {modelname}.urdf")
        model_namespace = "eboat"
        self.spawnURDFModel(model_namespace, modelname)

        # Publicadores ROS
        boomAng_pub = rospy.Publisher(
            f"/{model_namespace}/control_interface/sail", Float32, queue_size=1)
        rudderAng_pub = rospy.Publisher(
            f"/{model_namespace}/control_interface/rudder", Float32, queue_size=1)
        propPwr_pub = rospy.Publisher(
            f"/{model_namespace}/control_interface/propulsion", Int16, queue_size=1)
        wind_pub = rospy.Publisher(
            f"/eboat/atmosferic_control/wind", Point, queue_size=1)

        # Definir o objetivo final como (baseDistance, 0)
        start = (0, 0)
        goal = (baseDistance, 0)

        # Inicializa o agente de alto nível com o A*
        high_level_agent = HighLevelAgent(
            waypoints=[goal], grid=np.zeros((100, 100)))

        # Calcular o caminho A* inicialmente
        astar_path = high_level_agent.a_star_path(
            start, goal, high_level_agent.grid)

        if astar_path:
            print(f"Caminho A* gerado: {astar_path}")
        else:
            print("Nenhum caminho A* foi gerado.")

        files = glob.glob(os.path.join(
            self.HOME, f"**/*wayPointMarker/model.sdf"), recursive=True)
        if len(files) > 0:
            sdffilepath = files[0]
        else:
            raise IOError(f"File wayPointMarker/model.sdf does not exist")

        # Use baseDistance to set the waypoint correctly
        self.waypoints = [(baseDistance, 0)]
        path2follow = self.waypoints

        if obstacles:
            obstacle_positions = self.create_static_obstacles(self.waypoints)
        else:
            obstacle_positions = []

        model_pose = Pose()
        quaternion = quaternion_from_euler(0, 0, 0)
        waypoint = path2follow[0]
        baseDist = baseDistance
        self.DMAX = baseDist + 25.0  # Match training: DMAX = initial_distance + DTOL(25)
        model_pose.position.x = waypoint[0]
        model_pose.position.y = waypoint[1]
        # Delete existing waypoint marker if present, then spawn at correct position
        self.delete_model("wayPointMarker")
        self.delete_model("wayPointMarker_0")
        time.sleep(1)
        self.spawnSDFModel("wayPointMarker", sdffilepath, model_pose)
        time.sleep(5)
        self.pauseSim(True)
        self.setState("wayPointMarker", model_pose)
        time.sleep(2)
        self.pauseSim(False)

        print(f"Waypoint definido na posição: {waypoint}")

        wind_directions_at_waypoints = []
        wind_speeds = []
        states_and_actions = []

        # ── Spawna bots dinâmicos (SDF static=true — detectados pelo laser real) ─
        _bot_script = os.path.join(os.path.dirname(os.path.abspath(__file__)), "spawn_bots.py")
        _bot_proc = None
        if os.path.exists(_bot_script):
            _bot_proc = subprocess.Popen([sys.executable, _bot_script],
                                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            print(f"[HRC-v4] Bots dinâmicos iniciados ({len(_BOTS_CFG_HRC)} bots — SDF static).")
            time.sleep(4.0)   # aguarda spawn dos bots antes de navegar
        else:
            print(f"[HRC-v4] AVISO: spawn_bots.py não encontrado.")

        # Subscribe to laser scan so obstacle distances reach the PPO model
        self.laser_scan = np.zeros(5, dtype=float)
        rospy.Subscriber("/eboat/laser/scan", LaserScan, self._laser_scan_callback)
        # Wait until first laser message arrives
        try:
            rospy.wait_for_message("/eboat/laser/scan", LaserScan, timeout=10.0)
            print("Laser scan subscriber ready.")
        except Exception:
            print("Warning: laser scan not available, using max distance.")

        # Wind direction: easterly (270° meteorological), blowing westward in simulation
        # This matches HR-C training conditions (theta_wind=180 gives cos=-1, Point(-ws,0,0))
        theta_wind = 180  # Wind blowing in -X direction (matches training distribution)
        ws = wind_speed_knots  # Wind speed in knots

        wind_pub.publish(Point(ws * 0.51444, 0.0, 0.0))  # Tailwind +X: same as A* no-motor test
        wind_directions_at_waypoints.append((theta_wind, waypoint))
        wind_speeds.append(ws)

        duration = 0
        mission = True
        temporary_waypoints = []
        bot_collisions  = 0
        prev_bot_coll   = False
        t_start         = time.time()

        rospy.wait_for_service('/gazebo/get_model_state')
        _get_state = rospy.ServiceProxy('/gazebo/get_model_state', GetModelState)

        while mission and duration < 800:
            obsData = None
            while obsData is None:
                try:
                    obsData = rospy.wait_for_message(
                        f"/{model_namespace}/mission_control/observations", Float32MultiArray, timeout=20).data
                    obs = np.array(obsData)
                    print(f"Observations: {obs}")
                except:
                    pass

            current_pose = self.get_model_state(model_namespace).pose
            trajectory.append(
                [current_pose.position.x, current_pose.position.y])

            # Adicionar à lista de trajetória real para plotagem
            real_trajectory.append(
                (current_pose.position.x, current_pose.position.y))

            if model is not None:
                # 40.0 = max laser range sem obstáculos (equivalente ao treino)
                laser_dist = min(self.laser_scan) if np.any(self.laser_scan > 0) else 40.0
                dzones = np.array([laser_dist])
                robs = self.rescaleObs(obs, dzones)

                # ── Sail controller: Fuzzy (v4) or Poly CL/CD (v5) ──────
                # obs[4] = AWA bruto do sensor (0°=popa, ±180°=proa)
                if sail_controller is not None:
                    boom_cmd = sail_controller(obs[4])
                else:
                    from esailor_gym.envs.eboatEnvs import EboatV3_v0
                    boom_cmd = EboatV3_v0.fuzzy_sail_control(obs[4])
                # PPO recebe 11D (sem boom angle — índice 5 removido)
                robs_11 = np.concatenate([robs[:5], robs[6:]])  # remove índice 5
                action, _ = model.predict(robs_11, deterministic=True)
                # action[0]=rudder, action[1]=motor
                actionROS = [boom_cmd,
                             float(action[0]) * 60.0,
                             np.int16(float(action[1]) * 5)]
                ctrl_name = "Poly" if sail_controller is not None else "Fuzzy"
                print(f"Action Predicted (rudder={action[0]:.3f}, motor={action[1]:.3f}) | {ctrl_name} boom={boom_cmd:.1f}°")

                # Gerar waypoints temporários
                self.hierarchical_agent.high_level_agent.generate_temporary_waypoints(
                    current_position=np.array(
                        [current_pose.position.x, current_pose.position.y]),
                    goal_position=np.array(goal),
                    trajectory=trajectory
                )
                temporary_waypoints = self.hierarchical_agent.high_level_agent.temporary_waypoints

                # theta_wind = predominant_direction + np.random.uniform(-10, 10)
                theta_wind = 180  # Wind direction matching training conditions
                ws = wind_speed_knots
                wind_directions_at_waypoints.append(theta_wind)
                wind_speeds.append(ws)

                if temporary_waypoints:
                    print(
                        f"Temporary waypoints generated: {temporary_waypoints}")
                else:
                    print("No temporary waypoints generated.")
            else:
                actionROS = self.pidController(obs)

            boomAng_pub.publish(actionROS[0])
            rudderAng_pub.publish(actionROS[1])
            # Usar a velocidade do motor ajustada
            propPwr_pub.publish(actionROS[2])
            print(f"Action: {actionROS[0]} | {actionROS[1]} | {actionROS[2]}")
            states_and_actions.append(list(obs) + actionROS)

            # Armazenar dados para CSV com identificação PPO+APF
            trajectory_data.append({
                'timestamp': time.time(),
                'x_position': current_pose.position.x,
                'y_position': current_pose.position.y,
                'distance_to_waypoint': obs[0],
                'trajectory_angle': obs[1],
                'surge_velocity': obs[2],
                'apparent_wind_speed': obs[3],
                'apparent_wind_angle': obs[4],
                'boom_angle': actionROS[0],
                'rudder_angle': actionROS[1],
                'propulsion_power': actionROS[2],
                'waypoint_number': 0,
                'waypoint_x': waypoint[0],
                'waypoint_y': waypoint[1],
                'wind_speed': wind_speed_knots,
                'wind_angle': theta_wind,
                'obstacle_distance': min(self.laser_scan) if len(self.laser_scan) > 0 else 40.0,
                'control_method': csv_tag,
                'bot_collision_step': 0,   # atualizado logo abaixo após colisão
                'bot_collisions':     0,
            })

            current_pose2 = self.get_model_state(model_namespace).pose
            bx_now = current_pose2.position.x
            by_now = current_pose2.position.y

            # ── Colisão com bot — posições reais via get_model_state ──────────
            bot_coll = False
            for cfg in _BOTS_CFG_HRC:
                try:
                    gs_b = _get_state(cfg['name'], "world")
                    bx_b, by_b = gs_b.pose.position.x, gs_b.pose.position.y
                    if abs(bx_b) < 1e-3 and abs(by_b) < 1e-3:
                        bx_b, by_b = cfg['x0'], cfg['y0']
                except Exception:
                    bx_b, by_b = cfg['x0'], cfg['y0']
                if _math.sqrt((bx_now-bx_b)**2 + (by_now-by_b)**2) < BOT_COLL_DIST_HRC:
                    bot_coll = True; break
            if bot_coll and not prev_bot_coll:
                bot_collisions += 1
                print(f"  [HRC-v4] ✗✗✗ COLISÃO BOT #{bot_collisions} step={duration} "
                      f"pos=({bx_now:.1f},{by_now:.1f})")
            prev_bot_coll = bot_coll

            # Registra colisão no trajectory_data
            if trajectory_data:
                trajectory_data[-1]['bot_collision_step'] = int(bot_coll)
                trajectory_data[-1]['bot_collisions']     = bot_collisions

            distance_to_waypoint = np.sqrt((bx_now-waypoint[0])**2 + (by_now-waypoint[1])**2)
            goal_reached = (distance_to_waypoint <= 8.0 or
                            (bx_now >= 97.0 and abs(by_now - waypoint[1]) <= 12.0))
            if goal_reached:
                mission = False
                print(f"[HRC-v4] ✓ GOAL! dist={distance_to_waypoint:.2f}m steps={duration} "
                      f"bot_coll={bot_collisions}")
            else:
                duration += 1

        # Build trajectory DataFrame
        trajectory_df = pd.DataFrame(trajectory_data)

        # Ensure TAAS output directory exists
        taas_dir = os.path.join(os.path.dirname(
            os.path.abspath(__file__)), "TAAS")
        if not os.path.exists(taas_dir):
            os.makedirs(taas_dir)

        # Save detailed trajectory data (PPO+APF, tailwind ang0)
        csv_filename = os.path.join(
            taas_dir, f"trajectory_data_wind_{int(ws)}knots_ang180_{csv_tag}_obstacles.csv")
        trajectory_df.to_csv(csv_filename, index=False)
        print(f"\nDetailed trajectory data saved to: {csv_filename}")

        # Salvar também no formato original
        original_filename = os.path.join(
            taas_dir, f"PPO_PPO_APF_mission_{ws}.csv")

        # Definir colunas para o formato original
        columns = ["distance", "dirang", "surge", "apwindSpd", "apwindAng", "boomAng",
                   "rudderAng", "propPwr", "roll", "boomAct", "rudderAct", "propPwrAct", "X", "Y", "control_method", "waypoint_number", "obstacle_distance"]

        df = pd.DataFrame(states_and_actions, columns=["distance", "dirang", "surge", "apwindSpd", "apwindAng", "boomAng",
                                                       "rudderAng", "propPwr", "roll", "X", "Y", "boomAct", "rudderAct",
                                                       "propPwrAct"])
        df.to_csv(original_filename, sep=";", index=False)
        print(f"Original format data saved to: {original_filename}")

        # Criar resumo estatístico
        summary_data = {
            'method': csv_tag,
            'wind_speed': int(ws),
            'total_distance': trajectory_df['distance_to_waypoint'].iloc[0] - trajectory_df['distance_to_waypoint'].iloc[-1] if len(trajectory_df) > 0 else 0,
            'avg_speed': trajectory_df['surge_velocity'].mean() if len(trajectory_df) > 0 else 0,
            'max_speed': trajectory_df['surge_velocity'].max() if len(trajectory_df) > 0 else 0,
            'time_steps': len(trajectory_df),
            'success': 1 if (len(trajectory_df) > 0 and trajectory_df['distance_to_waypoint'].iloc[-1] <= 5) else 0,
            'final_distance': trajectory_df['distance_to_waypoint'].iloc[-1] if len(trajectory_df) > 0 else 0,
            'avg_rudder': trajectory_df['rudder_angle'].abs().mean() if len(trajectory_df) > 0 else 0,
            'avg_boom': trajectory_df['boom_angle'].mean() if len(trajectory_df) > 0 else 0,
            'avg_power': trajectory_df['propulsion_power'].mean() if len(trajectory_df) > 0 else 0,
        }

        # Salvar resumo
        summary_df = pd.DataFrame([summary_data])
        summary_filename = os.path.join(
            taas_dir, f"summary_wind_{int(ws)}knots_ang180_{csv_tag}.csv")
        summary_df.to_csv(summary_filename, index=False)
        print(f"Statistical summary saved to: {summary_filename}")

        # Plotar e salvar resultados (não-crítico — falha silenciosa)
        try:
            self.plot_and_save_results(df, astar_path, temporary_waypoints,
                                       obstacle_positions, wind_speeds,
                                       wind_directions_at_waypoints, ws)
        except Exception as _e:
            print(f"[plot_and_save_results] aviso: {_e}")

        if len(real_trajectory) < 2:
            print("Trajetória insuficiente para gerar plot.")
            return df

        # Detailed trajectory plot
        fig, ax = plt.subplots(figsize=(10, 8))

        ax.plot(*zip(*real_trajectory), color='red',
                label=f"Boat Trajectory ({csv_tag})", zorder=5)

        # Obstacles
        for i, obs_pos in enumerate(obstacle_positions):
            ax.add_patch(plt.Rectangle((obs_pos[0] - 0.75, obs_pos[1] - 0.75), 1.5, 1.5,
                                       color='#7f8c8d', alpha=0.8,
                                       label='Obstacle' if i == 0 else None))

        # Waypoints
        for i, waypoint in enumerate(self.waypoints):
            ax.scatter(waypoint[0], waypoint[1], s=250, color='gold', marker='*',
                       zorder=6, label="Waypoint" if i == 0 else "")
            ax.text(waypoint[0]+2, waypoint[1]+2, f"WP{i}", fontsize=12)

        # Start position
        ax.scatter(0, 0, s=100, color='black', marker='o', zorder=6, label="Start")

        # Wind arrow (tailwind: blowing in +X direction)
        ax.annotate("", xy=(15, 40), xytext=(0, 40),
                    arrowprops=dict(arrowstyle='->', color='green', lw=2))
        ax.text(7, 43, f"Wind {wind_speed_knots} kn (tailwind)",
                fontsize=9, color='green', ha='center')

        ax.set_xlim(-10, 120)
        ax.set_ylim(-50, 50)
        ax.set_xlabel('X (m)')
        ax.set_ylabel('Y (m)')
        ax.set_title(f'Autonomous Navigation — HR-C ({csv_tag}) — {wind_speed_knots} kn Tailwind')
        ax.grid(True)
        ax.legend(loc='upper right')

        detailed_plot_filename = os.path.join(
            taas_dir, f"trajectory_plot_detailed_{int(ws)}knots_ang180_{csv_tag}.pdf")
        plt.savefig(detailed_plot_filename, bbox_inches='tight', dpi=150)
        plt.close()
        print(f"Detailed plot saved to: {detailed_plot_filename}")

        # Standard trajectory plot com colisões de bots destacadas
        fig, ax = plt.subplots(figsize=(14, 9))

        # Trajetória do barco
        if real_trajectory:
            xs_r, ys_r = zip(*real_trajectory)
            ax.plot(xs_r, ys_r, color='#C62828', lw=2.0, zorder=4,
                    label=f"HR-C ({csv_tag}) trajectory")
            ax.plot(xs_r[0],  ys_r[0],  'o', color='#C62828', ms=10, zorder=7, label="Start")
            ax.plot(xs_r[-1], ys_r[-1], 's', color='#C62828', ms=10, zorder=7, label="End")

        # Obstáculos estáticos
        for i, obs_pos in enumerate(obstacle_positions):
            ax.add_patch(plt.Circle((obs_pos[0], obs_pos[1]), 0.8,
                                    color='#424242', alpha=0.9, zorder=5))
            ax.add_patch(plt.Circle((obs_pos[0], obs_pos[1]), 3.0,
                                    color='#424242', alpha=0.07, zorder=4))
        ax.scatter([], [], marker='o', s=80, color='#424242',
                   label=f"Static obstacle ({len(obstacle_positions)})")

        # Waypoint / Goal
        for i, wp in enumerate(self.waypoints):
            ax.scatter(wp[0], wp[1], s=400, color='gold', marker='*',
                       edgecolor='black', zorder=8,
                       label="Goal WP (100,0)" if i == 0 else "")

        # Colisões com bots
        if 'bot_collision_step' in trajectory_df.columns:
            coll_rows = trajectory_df[trajectory_df['bot_collision_step'] == 1]
            if not coll_rows.empty:
                ax.scatter(coll_rows['x_position'], coll_rows['y_position'],
                           marker='X', s=250, color='red', edgecolor='darkred',
                           linewidths=2.0, zorder=9,
                           label=f"Bot collision ({bot_collisions} events)")
                seen = set(); cnt = 0
                for _, row in trajectory_df.iterrows():
                    if row['bot_collision_step'] == 1:
                        key = (round(row['x_position'],0), round(row['y_position'],0))
                        if key not in seen:
                            seen.add(key); cnt += 1
                            ax.annotate(f"#{cnt}", (row['x_position'], row['y_position']),
                                        textcoords="offset points", xytext=(6,4),
                                        fontsize=8, color='darkred', fontweight='bold', zorder=10)

        dist_final = float(trajectory_df['distance_to_waypoint'].iloc[-1]) if len(trajectory_df) > 0 else 999.0
        result_str = f"✓ GOAL ({dist_final:.1f}m)" if (dist_final<=8.0 or (len(real_trajectory)>0 and real_trajectory[-1][0]>=97.0)) else f"✗ FAILED ({dist_final:.1f}m)"
        ax.set_xlabel("X [m]", fontsize=11); ax.set_ylabel("Y [m]", fontsize=11)
        ax.set_title(
            f"HR-C ({csv_tag}) with Dynamic Bots — Paper 1 Scenario\n"
            f"steps={duration}  bot_collisions={bot_collisions}  {result_str}  wind={wind_speed_knots} kn",
            fontsize=11)
        ax.legend(fontsize=9, loc='upper left')
        ax.grid(True, alpha=0.3); ax.set_aspect('equal', adjustable='datalim')

        merge_plot_filename = os.path.join(
            taas_dir, f"trajectory_plot_HRC_bots_{int(ws)}knots_{csv_tag}.pdf")
        plt.savefig(merge_plot_filename, bbox_inches='tight', dpi=150)
        plt.close()
        print(f"[HRC-v4] Plot salvo: {merge_plot_filename}")
        print(f"[HRC-v4] steps={duration} | bot_coll={bot_collisions} | {result_str}")

        if _bot_proc:
            _bot_proc.terminate()
        return df

    def plot_and_save_results(self, df, astar_path, temporary_waypoints, obstacle_positions, wind_speeds, wind_directions_at_waypoints, ws):
        distances = np.sqrt(np.diff(df['X'])**2 + np.diff(df['Y'])**2)
        avg_speed = np.mean(distances) if len(distances) > 0 else 0

       # Plotar a trajetória, caminho A* e waypoints temporários
        fig, ax = plt.subplots(figsize=(10, 8))
        ax.plot(df['X'], df['Y'], color="red", label="Boat Trajectory")

        # Ajustar os limites dos eixos para aumentar a área de plotagem
        ax.set_xlim(0, 120)  # Ajustar os limites do eixo X
        ax.set_ylim(-100, 100)  # Ajustar os limites do eixo Y

        # Plotar o caminho gerado pelo A*
        # if astar_path:
        #    astar_path = np.array(astar_path)
        #    ax.plot(astar_path[:, 0], astar_path[:, 1], color="blue", linestyle="--", label="A* Path")

        """  # Plotar os waypoints temporários
        if temporary_waypoints:
            temp_wp = np.array(temporary_waypoints)
            ax.plot(temp_wp[:, 0], temp_wp[:, 1], linestyle="--", color="green", label="Temporary Waypoints")
            ax.scatter(temp_wp[:, 0], temp_wp[:, 1], color="green", marker="x", s=100, label="Temporary WP", zorder=5)

            wind_table = []
            for i, (wp, speed, angle) in enumerate(zip(temp_wp, wind_speeds, wind_directions_at_waypoints)):
                if isinstance(angle, tuple):
                    angle = angle[0]  # Pegue o primeiro valor se for uma tupla

                angle_rad = np.deg2rad(float(angle))  # Garantir que o ângulo é convertido corretamente
                wind_x = speed * np.cos(angle_rad)
                wind_y = speed * np.sin(angle_rad)

                ax.quiver(wp[0], wp[1], wind_x, wind_y, angles='xy', scale_units='xy', scale=3, width=0.003, color='green', label='Wind Direction' if i == 0 else "")
                wind_table.append([i + 1, wp[0], wp[1], speed, angle]) """

        # Plotar o waypoint principal
        ax.scatter(df['X'][0], df['Y'][0], color="cyan",
                   marker="o", s=200, label="Waypoint 0", zorder=6)

        # Plotar os obstáculos
        for i, obs_pos in enumerate(obstacle_positions):
            ax.add_patch(plt.Rectangle((obs_pos[0] - 0.5, obs_pos[1] - 0.5), 1.5,
                         1.5, color='blue', label="Obstacle" if i == 0 else "", zorder=4))

        # PLotar os waypoints
        for i, wp in enumerate(self.waypoints):
            ax.scatter(wp[0], wp[1], color="green",
                       marker="o", s=200, label=f"Waypoint {i + 1}", zorder=6)

        ax.legend(loc='lower right')
        ax.grid(True)
        ax.set_xlabel("X Position")
        ax.set_ylabel("Y Position")
        ax.set_title(
            f"Boat Trajectory with A* and APF Global Path, Local Path PPO  ({ws} knots), and Obstacles {avg_speed:.2f} m")

        # Save trajectory plot to TAAS directory
        _taas = os.path.join(os.path.dirname(os.path.abspath(__file__)), "TAAS")
        os.makedirs(_taas, exist_ok=True)
        with PdfPages(os.path.join(_taas, f"trajectory_plot_astar_apf_{ws}_knots.pdf")) as pdf:
            pdf.savefig(fig)
        plt.close()

        # Criar a tabela de direção do vento e waypoints em PDF
        wind_df = pd.DataFrame(columns=[
                               "Waypoint", "X Position", "Y Position", "Wind Speed", "Wind Direction (deg)"])

        # Usar FPDF para salvar a tabela no PDF
        pdf = FPDF()
        pdf.add_page()
        pdf.set_font("Arial", size=12)
        pdf.cell(
            200, 10, txt=f"Wind Direction and Waypoints Table ({ws} nós)", ln=True, align='C')

        # Adicionar cada linha da tabela no PDF
        for i in range(len(wind_df)):
            row = wind_df.iloc[i]
            pdf.cell(
                200, 10, txt=f"Waypoint {row['Waypoint']}: X={row['X Position']:.2f}, Y={row['Y Position']:.2f}, Wind Speed={row['Wind Speed']}, Wind Direction={row['Wind Direction (deg)']}", ln=True)

        # Salvar o PDF
        pdf.output(f"wind_directions_table_{ws}_knots.pdf")

    def humanPolicy(self, envid="Eboat92-v0", numofsteps=120):
        if self._roslaunch is None:
            print(
                "Gazebo simulation was not started by the user.\nStarting simulation with empty ocean world.")
            self.launchGazeboSimulation(
                os.path.expanduser("~/yara_ws/src/eboat_gazebo/launch/empty_ocean.launch"))

        env = gym.make(envid)

        obs, _ = env.reset()
        robs = self.rescaleObs2(obs, env.DMAX)
        print("Distance to the waypoint: {:6.3f}".format(robs[0]))
        print("Trajectory angle        : {:6.3f}".format(robs[1]))
        print("Surge velocity          : {:6.3f}".format(robs[2]))
        print("Apparent wind speed     : {:6.3f}".format(robs[3]))
        print("Apparent wind angle     : {:6.3f}".format(robs[4]))
        print("Boom angle              : {:6.3f}".format(robs[5]))
        print("Rudder angle            : {:6.3f}".format(robs[6]))
        print("Electric propulsion power: {:6.3f}".format(robs[7]))
        print("Roll angle              : {:6.3f}".format(robs[8]))
        print("Attack angle            : {:6.3f}".format(
            180 - robs[5] - abs(robs[4])))
        print("============================================")

        step = 0
        cumu = 0
        action = np.zeros(2, dtype=np.float32)
        while True:
            input_action = input(
                "\nChoose an action in the format [boom angle rudder angle]:").split(" ")
            if len(input_action) > 1:
                action[0] = (np.float32(input_action[0]) / 45.0) - 1
                action[1] = np.float32(input_action[1]) / 60.0

            obs, reward, done, trunc, _ = env.step(action)
            robs = self.rescaleObs2(obs, env.DMAX)
            cumu += reward
            print("Action                  : [{:6.3f}, {:6.3f}]".format(
                (action[0]+1.0)*45.0, action[1]*60.0))
            print("Distance to the waypoint: {:6.3f}".format(robs[0]))
            print("Trajectory angle        : {:6.3f}".format(robs[1]))
            print("Surge velocity          : {:6.3f}".format(robs[2]))
            print("Apparent wind speed     : {:6.3f}".format(robs[3]))
            print("Apparent wind angle     : {:6.3f}".format(robs[4]))
            print("Boom angle              : {:6.3f}".format(robs[5]))
            print("Rudder angle            : {:6.3f}".format(robs[6]))
            print("Electric propulsion power: {:6.3f}".format(robs[7]))
            print("Roll angle              : {:6.3f}".format(robs[8]))
            print("Attack angle            : {:6.3f}".format(
                180 - robs[5] - abs(robs[4])))
            print("-----------------------------------")
            print("Step return             : {:6.3f}".format(reward))
            print("Cumulated return        : {:6.3f}".format(cumu))
            print("Number of steps         : {:d}".format(step+1))
            print("============================================")

            if done | trunc | (step >= numofsteps):
                break
            else:
                step += 1

    def close(self):
        if self._roslaunch.pid is not None:
            ppid = self._roslaunch.pid
            print(
                f"\n\n===================\nProcess id: {ppid}\n===================\n")
            os.system(f'ps -au eduardo | grep {self._roslaunch.pid}')
            os.killpg(os.getpgid(self._roslaunch.pid), signal.SIGTERM)

            print("\n\n\nCLOSE FUNCTION\n\n")


def main(argv):
    if len(argv) < 1:
        rlagent = 'PPO'
    else:
        rlagent = argv[0]
    print("RL agent :", rlagent)

    # ── Teste do modelo HR-C v4 (PPO 2D + Fuzzy Logic na vela) ───────────
    model_path = (
        os.path.expanduser("~/yara_ws/src/esailor/OFICIAL/models/PPO") +
        "/esailor_v4_fuzzy_hrc_A6464_C6464_11042026_02_09_52/best/best_model.zip"
    )
    refmodel = PPO.load(model_path)
    print(f"Model loaded: {model_path}")

    agent = esailor()
    agent.testModel2(
        refmodel,
        baseDistance=100.0,
        rlagent=rlagent,
        wind_speed_knots=5,
        obstacles=True,
        csv_tag="PPO_APF_Fuzzy_bots",
    )
    agent.close()


if __name__ == "__main__":
    main(sys.argv[1:])
