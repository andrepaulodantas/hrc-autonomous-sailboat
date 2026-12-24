import gymnasium as gym
import gym
import rospy
import numpy as np
import sys
import os
import signal
import subprocess
import time
import glob

from scipy import interpolate
from datetime import datetime
from gym import spaces
from std_srvs.srv import Empty
from std_msgs.msg import Float32, Int16, Float32MultiArray
from sensor_msgs.msg import LaserScan
from geometry_msgs.msg import Point
from gymnasium.utils import seeding
from tf.transformations import quaternion_from_euler
from gazebo_msgs.srv import SetModelState, GetModelState
from gazebo_msgs.msg import ModelStates
import random
from rosgraph_msgs.msg import Clock
from std_srvs.srv import Empty
from std_msgs.msg import Float32, Int16, Float32MultiArray
from geometry_msgs.msg import Point, Pose
from tf.transformations import quaternion_from_euler
from gazebo_msgs.srv import SetModelState, SpawnModel, DeleteModel
from gazebo_msgs.msg import ModelState
from stable_baselines3 import PPO


class EboatBase(gym.Env):
    def __init__(self):
        # -->DEFINE A UNIQUE MODEL NAME FOR OUR BOAT
        modelname = "eboat4trOD"

        # -->SEARCH FOR THE URDF FILE DESCRIBING THE BOAT
        urdffilepath = os.path.expanduser("~/yara_ws/src/eboat_description/urdf/eboat4trOD.urdf.xacro")
        print(f"Looking for URDF file at: {urdffilepath}")
        if not os.path.exists(urdffilepath):
            raise IOError(f"File {urdffilepath} does not exist")
        print(f"File {urdffilepath} found.")

        # -->TRANSFORM THE XACRO FILE TO URDF
        urdf_output_path = os.path.expanduser(f"~/yara_ws/src/eboat_description/urdf/{modelname}.urdf")
        command = f"xacro {urdffilepath} -o {urdf_output_path}"
        print(f"Running command: {command}")
        os.system(command)

        # Verificar se o arquivo URDF foi criado
        if not os.path.exists(urdf_output_path):
            raise IOError(f"File {urdf_output_path} was not created")
        print(f"File {urdf_output_path} created successfully.")

        # -->SPAWN THE MODEL IN THE GAZEBO SIMULATION
        rospy.wait_for_service("/gazebo/spawn_urdf_model")
        self.spawn_urdf = rospy.ServiceProxy(
            "/gazebo/spawn_urdf_model", SpawnModel)
        ipose = Pose()
        ipose.position.x = 0.0
        ipose.position.y = 0.0
        ipose.position.z = 0.0
        self.model_namespace = f"eboat_{1}"
        count = 0
        spawnflag = "Fail"
        while (spawnflag == "Fail") & (count < 18):
            with open(urdf_output_path, "r") as f:
                urdffile = f.read()
                try:
                    result = self.spawn_urdf(model_name=self.model_namespace,
                                             model_xml=urdffile,
                                             robot_namespace=self.model_namespace,
                                             initial_pose=ipose,
                                             reference_frame="world")
                    spawnflag = "Success"
                except rospy.ServiceException:
                    result = "/gazebo/SpawnModel service call failed"
                    count += 1
                    time.sleep(5)
        print(
            f"\n\n===========================\n{result}\n===========================\n")

        # -->SEARCH FOR THE SDF FILE DESCRIBING THE WAYPOINT
        sdffilepath = os.path.expanduser("~/yara_ws/src/eboat_description/models/wayPointMarker/model.sdf")
        print(f"Checking for SDF file at: {sdffilepath}")
        if not os.path.isfile(sdffilepath):
            raise IOError(
                f"File wayPointMarker/model.sdf does not exist at {sdffilepath}")
        print(f"File {sdffilepath} found.")

        # -->SPAWN THE WAYPOINT MARKER IN THE GAZEBO SIMULATION
        self.spawn_sdf = rospy.ServiceProxy(
            "/gazebo/spawn_sdf_model", SpawnModel)
        ipose.position.x = 100.0
        ipose.position.y = 0.0
        ipose.position.z = 0.0
        self.waypoint_namespace = f"wayPointMarker"
        with open(sdffilepath, "r") as f:
            sdffile = f.read()
            try:
                result = self.spawn_sdf(model_name=self.waypoint_namespace,
                                        model_xml=sdffile,
                                        robot_namespace=self.waypoint_namespace,
                                        initial_pose=ipose,
                                        reference_frame="world")
            except rospy.ServiceException:
                result = "/gazebo/SpawnModel service call failed"
            print(
                f"\n\n===========================\n{result}\n===========================\n")

        # -->DEFINE THE NECESSARY ROS TOPICS AND SERVICES
        self.boomAng_pub = rospy.Publisher(
            f"/{self.model_namespace}/control_interface/sail", Float32, queue_size=1)
        self.rudderAng_pub = rospy.Publisher(f"/{self.model_namespace}/control_interface/rudder", Float32,
                                             queue_size=1)
        self.enginePower_pub = rospy.Publisher(f"/{self.model_namespace}/control_interface/propulsion", Int16,
                                               queue_size=1)
        self.wind_pub = rospy.Publisher(
            f"/eboat/atmosferic_control/wind", Point, queue_size=1)
        self.unpause = rospy.ServiceProxy('/gazebo/unpause_physics', Empty)
        self.pause = rospy.ServiceProxy('/gazebo/pause_physics', Empty)
        self.reset_proxy = rospy.ServiceProxy(
            '/gazebo/reset_simulation', Empty)
        self.set_state = rospy.ServiceProxy(
            '/gazebo/set_model_state', SetModelState)
        self.get_state = rospy.ServiceProxy(
            '/gazebo/get_model_state', GetModelState)

    def rot(self, modulus, theta):
        rot = np.array([[np.cos(theta), -np.sin(theta)],
                       [np.sin(theta), np.cos(theta)]], dtype=np.float32)
        return np.dot(np.array([1, 0], dtype=np.float32) * modulus, rot)

    def getObservations(self):
        obsData = None
        while obsData is None:
            try:
                obsData = rospy.wait_for_message(f'/{self.model_namespace}/mission_control/observations', Float32MultiArray,
                                                 timeout=20).data
            except:
                pass

        return np.array(obsData, dtype=float)

    def rescaleObs(self, observations):
        lobs = len(observations)
        if lobs > 9:
            lobs -= 2
        robs = np.zeros(lobs, dtype=np.float32)
        robs[0] = 2 * (observations[0] / self.DMAX) - 1
        robs[1] = observations[1] / 180.0
        robs[2] = observations[2] / 10
        robs[3] = observations[3] / 15 - 1
        robs[4] = observations[4] / 180.0
        robs[5] = (observations[5] / 45.0) - 1
        robs[6] = observations[6] / 60.0
        robs[7] = observations[7] / 5.0
        robs[8] = observations[8] / 180.0

        return robs

    def setState(self, model_name, pose, theta):
        state = ModelState()
        state.model_name = model_name
        state.reference_frame = "world"
        state.pose.position.x = pose[0]
        state.pose.position.y = pose[1]
        state.pose.position.z = pose[2]
        quaternion = quaternion_from_euler(0, 0, theta)
        state.pose.orientation.x = quaternion[0]
        state.pose.orientation.y = quaternion[1]
        state.pose.orientation.z = quaternion[2]
        state.pose.orientation.w = quaternion[3]
        state.twist.linear.x = 0
        state.twist.linear.y = 0
        state.twist.linear.z = 0
        state.twist.angular.x = 0
        state.twist.angular.y = 0
        state.twist.angular.z = 0

        rospy.wait_for_service('/gazebo/set_model_state')
        try:
            set_state = self.set_state
            result = set_state(state)
            assert result.success is True
        except rospy.ServiceException:
            print("/gazebo/get_model_state service call failed")


class HighLevelAgent:
    def __init__(self, waypoints):
        self.waypoints = waypoints
        self.current_index = 0

    @property
    def current_waypoint(self):
        return self.waypoints[self.current_index]

    def step(self, observation):
        current_position = np.array([observation[0], observation[1]])
        if np.linalg.norm(current_position - self.current_waypoint) < 5.0:
            self.current_index = (self.current_index + 1) % len(self.waypoints)
        return self.current_waypoint


class LowLevelAgent:
    def __init__(self, env_id):
        self.env = gym.make(env_id)
        self.model = PPO('MlpPolicy', self.env, verbose=1)

    def train(self, num_timesteps):
        self.model.learn(total_timesteps=num_timesteps)

    def step(self, observation, goal):
        action, _ = self.model.predict(
            np.append(observation, goal), deterministic=True)
        return action


class CuriosityModule:
    def __init__(self):
        self.visited_states = []

    def calculate_intrinsic_reward(self, state):
        novelty = min(np.linalg.norm(state - np.array(vs))
                      for vs in self.visited_states) if self.visited_states else 1.0
        self.visited_states.append(state)
        return novelty


class HierarchicalAgent:
    def __init__(self, high_level_agent, low_level_agent, curiosity_module):
        self.high_level_agent = high_level_agent
        self.low_level_agent = low_level_agent
        self.curiosity_module = curiosity_module

    def step(self, observation):
        goal = self.high_level_agent.step(observation)
        action = self.low_level_agent.step(observation, goal)
        return action


class Eboat103_v0(EboatBase):
    def __init__(self, hierarchical_agent=None):
        super().__init__()

        self.hierarchical_agent = hierarchical_agent
        self.position_history = []

        self.boomAng_pub = rospy.Publisher(
            f"/{self.model_namespace}/control_interface/sail", Float32, queue_size=1)
        self.rudderAng_pub = rospy.Publisher(
            f"/{self.model_namespace}/control_interface/rudder", Float32, queue_size=1)
        self.enginePower_pub = rospy.Publisher(
            f"/{self.model_namespace}/control_interface/propulsion", Int16, queue_size=1)
        self.wind_pub = rospy.Publisher(
            f"/eboat/atmosferic_control/wind", Point, queue_size=1)

        self.unpause = rospy.ServiceProxy('/gazebo/unpause_physics', Empty)
        self.pause = rospy.ServiceProxy('/gazebo/pause_physics', Empty)
        self.reset_proxy = rospy.ServiceProxy(
            '/gazebo/reset_simulation', Empty)
        self.set_state = rospy.ServiceProxy(
            '/gazebo/set_model_state', SetModelState)
        self.get_state = rospy.ServiceProxy(
            '/gazebo/get_model_state', GetModelState)
        self.delmodel = rospy.ServiceProxy("/gazebo/delete_model", DeleteModel)

        self.action_space = spaces.Box(low=np.array(
            [-1, -1, 0]), high=np.array([1, 1, 1]), shape=(3,), dtype=np.float32)
        self.observation_space = spaces.Box(
            low=-1, high=1, shape=(10,), dtype=np.float32)

        self.windVec = np.array([0, 0, 0], dtype=np.float32)
        self.wind_speedVec = np.array([9]) * 0.51444
        self.wind_directions = np.array(
            [-150, -135, -90, -45, -5, 5, 45, 90, 135, 150])

        time.sleep(5)

        rospy.wait_for_service("/gazebo/unpause_physics")
        try:
            self.unpause()
        except (rospy.ServiceException) as e:
            print(("/gazebo/unpause_physics service call failed!"))

        print("\n\n===========================\nGetting observations on the initial state (t=0)\n===========================\n")
        self.PREVOBS = None
        while (self.PREVOBS is None):
            try:
                self.PREVOBS = rospy.wait_for_message(
                    f"/{self.model_namespace}/mission_control/observations", Float32MultiArray, timeout=20).data
            except:
                pass

        rospy.wait_for_service("/gazebo/pause_physics")
        try:
            self.pause()
        except (rospy.ServiceException) as e:
            print(("/gazebo/pause_physics service call failed!"))

        self.DTOL = 25
        self.D0 = self.PREVOBS[0]
        self.DMAX = self.PREVOBS[0] + self.DTOL
        self.DLim = self.PREVOBS[0] + self.DTOL
        self.S = 0.0
        self.preD = 0.0
        self.d2r = np.pi / 180.0
        self.step_count = 0
        self.lateral_limit = 0.3 * 100.0
        self.dS = 0

        self.obsidx = [i for i in range(5)] + [i for i in range(9, 14)]

        self._opose = Pose()
        self._opose.position.x = 50.0
        self._opose.position.y = 50.0
        self._opose.position.z = 0.0
        self._ostate = ModelState()
        self._ostate.model_name = "obstacle"
        self._ostate.reference_frame = "world"
        self._ostate.pose = self._opose
        self._ostate.twist.linear.x = 0
        self._ostate.twist.linear.y = 0
        self._ostate.twist.linear.z = 0
        self._ostate.twist.angular.x = 0
        self._ostate.twist.angular.y = 0
        self._ostate.twist.angular.z = 0

        self.path2models = os.path.expanduser("~/yara_ws/src/eboat_description/models/box2/model.sdf")
        if not os.path.isfile(self.path2models):
            raise IOError(
                f"File {modelname}/model.sdf does not exist at {self.path2models}")

        self.num_obstacles = 10
        self.obstacle_positions = []
        for i in range(self.num_obstacles):
            x_pos = np.random.randint(low=20, high=60)
            y_pos = np.random.randint(low=-40, high=60)
            self.obstacle_positions.append((x_pos, y_pos))
            ipose = Pose()
            ipose.position.x = x_pos
            ipose.position.y = y_pos
            ipose.position.z = 0.0
            self.delete_model(f"obstacle_{i}")
            self.spawnSDFModel(f"obstacle_{i}", self.path2models, ipose)

        rospy.Subscriber("/eboat/laser/scan", LaserScan,
                         self._laser_scan_callback)
        self.laser_scan = np.zeros(5, dtype=int)
        rospy.logdebug("Waiting for /scan to be READY...")
        while ((self.laser_scan is None) and (not rospy.is_shutdown())):
            try:
                self.laser_scan = rospy.wait_for_message(
                    "/eboat/laser/scan", LaserScan, timeout=1.0)
                rospy.logdebug("Current /eboat/laser/scan READY=>")
            except:
                rospy.logerr(
                    "Current /eboat/laser/scan not ready yet, retrying for getting laser_scan")

    def delete_model(self, model_name):
        rospy.wait_for_service("/gazebo/delete_model")
        try:
            del_model = rospy.ServiceProxy("/gazebo/delete_model", DeleteModel)
            del_model(model_name)
        except rospy.ServiceException as e:
            print(f"DeleteModel service call failed: {e}")

    def spawnSDFModel(self, model_namespace, descriptor_file_path, ipose=None):
        rospy.wait_for_service("gazebo/spawn_sdf_model")
        spawn_sdf = rospy.ServiceProxy("/gazebo/spawn_sdf_model", SpawnModel)
        if ipose == None:
            ipose = Pose()
            ipose.position.x = 60.0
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
                f"\n\n----------------------------------------\n{descriptor_file_path}\n{result}\n{result.success}\n----------------------------------------\n")

    def rescaleObs(self, observations, dzones):
        lobs = len(observations)
        llas = len(dzones)
        if lobs > 9:
            lobs -= 2
        robs = np.zeros(10, dtype=np.float32)  # Ajustado para 10 elementos
        robs[0] = 2 * (observations[0] / self.DMAX) - 1
        robs[1] = observations[1] / 180.0
        robs[2] = observations[2] / 10
        robs[3] = observations[3] / 15 - 1
        robs[4] = observations[4] / 180.0
        robs[5] = (observations[5] / 45.0) - 1
        robs[6] = observations[6] / 60.0
        robs[7] = observations[7] / 5.0
        robs[8] = observations[8] / 180.0
        # Supondo que dzones seja uma lista de distâncias de obstáculos, ajuste conforme necessário
        robs[9] = dzones[0] / 20.0 - 1

        return robs

    def _laser_scan_callback(self, data):
        laser_ranges = np.asarray(data.ranges)
        laser_ranges[laser_ranges == np.inf] = data.range_max

        self.laser_scan[4] = np.min(laser_ranges[0:72])
        self.laser_scan[3] = np.min(laser_ranges[72:144])
        self.laser_scan[2] = np.min(laser_ranges[144:216])
        self.laser_scan[1] = np.min(laser_ranges[216:288])
        self.laser_scan[0] = np.min(laser_ranges[288:360])

    def compute_attractive_force(self, goal, position):
        K_att = 15.0
        d_goal = np.linalg.norm(goal - position)
        theta_goal = np.arctan2(goal[1] - position[1], goal[0] - position[0])
        F_att = K_att * np.tanh(d_goal)
        Fx_att = F_att * np.cos(theta_goal)
        Fy_att = F_att * np.sin(theta_goal)
        return np.array([Fx_att, Fy_att])

    def compute_repulsive_force(self, position, obstacles):
        K_rep = 5.0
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

    def compute_total_force(self, goal, position, obstacles):
        F_att = self.compute_attractive_force(goal, position)
        F_rep = self.compute_repulsive_force(position, obstacles)
        F_total = F_att + 0.1 * F_rep
        norm = np.linalg.norm(F_total)
        if norm > 0:
            F_total = F_total / norm
        return F_total

    def gradient_potential(self, x, y, goal, obstacles):
        U_att_max = 100.0
        U_rep_max = 100.0
        d0 = 1.0

        grad_U_att_x = (goal[0] - x)
        grad_U_att_y = (goal[1] - y)

        grad_U_rep_x = 0
        grad_U_rep_y = 0
        for obs in obstacles:
            d = np.sqrt((x - obs[0])**2 + (y - obs[1])**2)
            if d <= d0:
                grad_U_rep_x += U_rep_max * \
                    ((1 / d) - (1 / d0)) * (-1 / (d**3)) * (x - obs[0])
                grad_U_rep_y += U_rep_max * \
                    ((1 / d) - (1 / d0)) * (-1 / (d**3)) * (y - obs[1])

        grad_U_x = grad_U_att_x + grad_U_rep_x
        grad_U_y = grad_U_att_y + grad_U_rep_y

        return np.array([grad_U_x, grad_U_y])

    def step(self, action):
        rospy.wait_for_service("/gazebo/unpause_physics")
        try:
            self.unpause()
        except rospy.ServiceException as e:
            rospy.logerr("/gazebo/unpause_physics service call failed!")

        try:
            obs = self.getObservations()
            dfo = self.laser_scan.copy()

            goal = self.hierarchical_agent.high_level_agent.current_waypoint
            # Ajustado para usar elementos corretos da observação
            position = np.array([obs[9], obs[10]])

            obstacles = [np.array([obs[i], obs[i+1]])
                         for i in range(11, len(obs), 2)]
            F_total = self.compute_total_force(goal, position, obstacles)

            x = position[0] + 0.1 * F_total[0]
            y = position[1] + 0.1 * F_total[1]
            self.position_history.append((x, y))

            act = np.array([((action[0] + 1) * 45.0),
                           (action[1] * 60.0), (action[2] * 5)])

            if any(np.isnan(act)) or any(np.isinf(act)):
                rospy.logerr(f"Invalid action values: {act}")
                raise ValueError(
                    "Invalid action values: NaNs or Infs detected.")

            self.boomAng_pub.publish(act[0])
            self.rudderAng_pub.publish(act[1])
            self.enginePower_pub.publish(int(act[2]))

            obs = self.getObservations()
            dfo = self.laser_scan.copy()

            rospy.wait_for_service("/gazebo/pause_physics")
            try:
                self.pause()
            except rospy.ServiceException as e:
                rospy.logerr("/gazebo/pause_physics service call failed!")

            # Ajustado para garantir que a observação tenha 10 elementos
            robs = self.rescaleObs(obs, dfo)
            reward = self.rewardFunction(obs, dfo, position, goal)

            done = bool((obs[0] < 5.1) or
                        (obs[0] > self.DMAX) or
                        (np.min(dfo[[0, 4]]) < 2) or
                        (np.min(dfo[[1, 2, 3]]) < 5) or
                        (np.isnan(obs).any()))
            trunc = bool(self.step_count > 1000)

            self.PREVOBS = obs
            self.step_count += 1

            if obs[0] < 5.1:
                print(f"Waypoint reached at position: [{obs[9]}, {obs[10]}]")
                self.hierarchical_agent.high_level_agent.current_index = (
                    self.hierarchical_agent.high_level_agent.current_index + 1) % len(self.hierarchical_agent.high_level_agent.waypoints)

            return robs, reward, done, trunc, {}

        except ValueError as e:
            rospy.logerr(f"Step failed: {e}")
            return np.zeros(self.observation_space.shape), 0, True, True, {}

    def rewardFunction(self, obs, dfo, position, goal):
        dS0 = self.PREVOBS[0] - obs[0]
        dS0_normalized = np.clip(dS0 / self.DMAX, -1, 1)

        obstacle_penalty = 0
        min_dfo = np.min(dfo)
        if min_dfo < 2:
            obstacle_penalty = -1.0
        elif min_dfo < 5:
            obstacle_penalty = -0.5

        epwr = np.min([abs(obs[7]), 5.0])
        energy_penalty = -0.01 * epwr / 5.0

        if obs[4] >= 0 and obs[4] <= 90:
            reward = 1.0
        else:
            reward = 0.0

        if obs[0] < 5.1:
            reward = 1.0
            print(f"Waypoint reached at position: [{obs[9]}, {obs[10]}]")
        elif obs[0] > self.DMAX:
            reward = -1.0
        else:
            reward = dS0_normalized + energy_penalty + obstacle_penalty

        return np.clip(reward, -1, 1)

    def reset(self, seed=None, options=None):
        rospy.wait_for_service('/gazebo/reset_simulation')
        try:
            self.reset_proxy()
        except (rospy.ServiceException) as e:
            rospy.logerr("/gazebo/reset_simulation service call failed!")

        self.boomAng_pub.publish(0.0)
        self.rudderAng_pub.publish(0.0)
        self.enginePower_pub.publish(0)

        if len(self.wind_directions) > 1:
            theta_wind = np.random.choice(self.wind_directions)
        else:
            theta_wind = self.wind_directions[0]
        if len(self.wind_speedVec) > 1:
            self.wind_speed = np.random.choice(self.wind_speedVec)
        else:
            self.wind_speed = self.wind_speedVec[0]
        self.windVec[:2] = self.rot(self.wind_speed, (theta_wind * self.d2r))
        self.wind_pub.publish(
            Point(self.windVec[0], self.windVec[1], self.windVec[2]))

        rospy.wait_for_service('/gazebo/set_model_state')
        set_state = rospy.ServiceProxy(
            '/gazebo/set_model_state', SetModelState)

        for i in range(self.num_obstacles):
            # Range ampliado: evita overfitting em posições fixas de obstáculos
            x_pos = np.random.randint(low=15, high=90)
            y_pos = np.random.randint(low=-40, high=40)
            valid_position = False
            while not valid_position:
                valid_position = True
                for pos in self.obstacle_positions:
                    if np.sqrt((x_pos - pos[0])**2 + (y_pos - pos[1])**2) < 1.0:
                        valid_position = False
                        x_pos = np.random.randint(low=15, high=90)
                        y_pos = np.random.randint(low=-40, high=40)
                        break
            self.obstacle_positions[i] = (x_pos, y_pos)
            self._opose.position.x = x_pos
            self._opose.position.y = y_pos
            self._ostate.model_name = f"obstacle_{i}"
            self._ostate.pose = self._opose

            # Garantir que o obstáculo existe antes de tentar atualizá-lo
            try:
                result = set_state(self._ostate)
                if not result.success:
                    self.delete_model(f"obstacle_{i}")
                    self.spawnSDFModel(
                        f"obstacle_{i}", self.path2models, self._opose)
                    result = set_state(self._ostate)
                    assert result.success is True
            except rospy.ServiceException:
                rospy.logerr("/gazebo/set_model_state service call failed")

        rospy.wait_for_service('/gazebo/unpause_physics')
        try:
            self.unpause()
        except (rospy.ServiceException) as e:
            rospy.logerr("/gazebo/unpause_physics service call failed!")

        obs = self.getObservations()
        dfo = self.laser_scan.copy()

        rospy.wait_for_service("/gazebo/pause_physics")
        try:
            self.pause()
        except (rospy.ServiceException) as e:
            rospy.logerr("/gazebo/pause_physics service call failed!")

        robs = self.rescaleObs(obs, dfo)
        self.PREVOBS = obs
        self.step_count = 0
        self.DLim = self.D0 + self.DTOL
        return robs, {}


# ===========================================================================
# EboatV2_v0 – ambiente melhorado para tese (HR-C)
# Melhorias:  currículo de vento + correntes marítimas + reward corrigido
# Obs space: 12D  (10 originais + current_x + current_y normalizados)
# ===========================================================================
class EboatV2_v0(Eboat103_v0):
    """
    Extensão de Eboat103_v0 com:
      - Currículo de vento (3 → 9 nós conforme episódios acumulam)
      - Correntes marítimas modeladas matematicamente (até 1 nó)
      - Espaço de observação expandido para 12D
      - Reward function corrigida (wind bonus fora do clip principal)
    """

    def __init__(self, hierarchical_agent=None):
        super().__init__(hierarchical_agent=hierarchical_agent)

        # Currículo: 4 velocidades de vento em m/s (3, 5, 7, 9 nós)
        self.wind_speedVec = np.array([3, 5, 7, 9]) * 0.51444
        self.episode_count = 0

        # Correntes marítimas
        self.current_speed = 0.0   # m/s
        self.current_angle = 0.0   # graus
        self._cx = 0.0             # componente x da corrente (m/s)
        self._cy = 0.0             # componente y da corrente (m/s)
        self.current_pub = rospy.Publisher(
            "/eboat/ocean_current", Point, queue_size=1)

        # Expandir espaço de observação de 10D → 12D
        self.observation_space = spaces.Box(
            low=-1, high=1, shape=(12,), dtype=np.float32)

    # ------------------------------------------------------------------
    # rescaleObs sobrescrito: 10 obs base + 2 de corrente = 12D
    # ------------------------------------------------------------------
    def rescaleObs(self, observations, dzones):
        lobs = len(observations)
        if lobs > 9:
            lobs -= 2
        robs = np.zeros(12, dtype=np.float32)
        robs[0] = 2 * (observations[0] / self.DMAX) - 1
        robs[1] = observations[1] / 180.0
        robs[2] = observations[2] / 10
        robs[3] = observations[3] / 15 - 1
        robs[4] = observations[4] / 180.0
        robs[5] = (observations[5] / 45.0) - 1
        robs[6] = observations[6] / 60.0
        robs[7] = observations[7] / 5.0
        robs[8] = observations[8] / 180.0
        robs[9] = dzones[0] / 20.0 - 1
        # Correntes normalizadas para [-1, 1] (máx ~1 nó = 0.514 m/s)
        robs[10] = np.clip(self._cx / 0.514, -1.0, 1.0)
        robs[11] = np.clip(self._cy / 0.514, -1.0, 1.0)
        return robs

    # ------------------------------------------------------------------
    # rewardFunction corrigida: wind bonus separado do clip principal
    # ------------------------------------------------------------------
    def rewardFunction(self, obs, dfo, position, goal):
        # Terminal conditions first
        if obs[0] < 5.1:
            return 1.0
        elif obs[0] > self.DMAX:
            return -1.0

        # Progress reward: scaled up so each step matters
        dS0 = self.PREVOBS[0] - obs[0]
        dS0_normalized = np.clip(5.0 * dS0 / self.DMAX, -1, 1)

        # Obstacle penalty
        min_dfo = np.min(dfo)
        if min_dfo < 2:
            obstacle_penalty = -1.0
        elif min_dfo < 5:
            obstacle_penalty = -0.5
        else:
            obstacle_penalty = 0.0

        # Energy penalty removed: sail and engine must be used to navigate
        # Wind bonus: incentivo para vento aparente favorável (0–90°)
        wind_bonus = 0.05 if (0 <= obs[4] <= 90) else 0.0

        return np.clip(dS0_normalized + obstacle_penalty + wind_bonus, -1.0, 1.0)

    # ------------------------------------------------------------------
    # reset sobrescrito: currículo de vento + correntes aleatórias
    # ------------------------------------------------------------------
    def reset(self, seed=None, options=None):
        self.episode_count += 1

        # --- Currículo de vento ---
        if self.episode_count < 200:
            # Fase 1: vento suave (3 nós) para o agente aprender a navegar
            wind_speed = self.wind_speedVec[0]
        elif self.episode_count < 600:
            # Fase 2: 3–5 nós
            wind_speed = np.random.choice(self.wind_speedVec[:2])
        elif self.episode_count < 1200:
            # Fase 3: 3–7 nós
            wind_speed = np.random.choice(self.wind_speedVec[:3])
        else:
            # Fase 4: variação completa 3–9 nós
            wind_speed = np.random.choice(self.wind_speedVec)

        # Sobrescrever wind_speedVec temporariamente para que o reset da
        # superclasse use o valor do currículo
        original_speedVec = self.wind_speedVec
        self.wind_speedVec = np.array([wind_speed])

        # --- Correntes marítimas aleatórias ---
        self.current_speed = np.random.uniform(0.0, 0.514)   # 0–1 nó
        self.current_angle = float(np.random.choice(
            [-150, -90, -45, 0, 45, 90, 150]))
        self._cx = self.current_speed * np.cos(
            np.deg2rad(self.current_angle))
        self._cy = self.current_speed * np.sin(
            np.deg2rad(self.current_angle))
        self.current_pub.publish(Point(self._cx, self._cy, 0.0))

        # Chamar reset da superclasse (cuida de Gazebo, obstáculos, vento)
        robs_base, info = super().reset(seed=seed, options=options)

        # Restaurar wind_speedVec completo para o próximo sorteio
        self.wind_speedVec = original_speedVec

        # Recontruir obs com 12D (obs base já foi coletada pelo super().reset)
        obs = self.PREVOBS
        dfo = self.laser_scan.copy()
        robs = self.rescaleObs(obs, dfo)
        return robs, info


# ===========================================================================
# EboatV3_v0 – arquitetura híbrida PPO + Fuzzy Logic para segundo artigo
#
# Diferenças em relação ao EboatV2_v0:
#   - Fuzzy Logic controla a vela (boom) baseado no Ângulo do Vento Aparente
#   - PPO controla apenas leme (rudder) e motor — action space 2D
#   - obs[5] (boom angle) removido da observação do PPO (controlado deterministicamente)
#   - Espaço de observação: 11D  (12D do V2 menos o índice do boom)
#   - Wind bonus retirado da reward — Fuzzy já garante trim ótimo
# ===========================================================================
class EboatV3_v0(EboatV2_v0):
    """
    Arquitetura híbrida PPO (leme + motor) + Fuzzy Logic (vela).
    O controlador Fuzzy mapeia o Ângulo do Vento Aparente (AWA) para o
    ângulo ideal da retranca, liberando o PPO para focar exclusivamente
    em navegação tática e desvio de obstáculos.
    """

    def __init__(self, hierarchical_agent=None):
        super().__init__(hierarchical_agent=hierarchical_agent)

        # PPO controla apenas rudder [-1,1] e motor [0,1]
        self.action_space = spaces.Box(
            low=np.array([-1.0, 0.0]),
            high=np.array([1.0, 1.0]),
            shape=(2,),
            dtype=np.float32,
        )

        # Observação 11D: remove obs[5] (boom angle) do vetor do PPO
        # Índices mantidos: 0,1,2,3,4, 6,7,8,9,10,11  (boom era índice 5)
        self.observation_space = spaces.Box(
            low=-1, high=1, shape=(11,), dtype=np.float32
        )

    # ------------------------------------------------------------------
    # Controlador Fuzzy para a vela (Mamdani simplificado)
    # Entrada : AWA em graus (valor bruto de obs[4], escala 0-180)
    # Saída   : boom angle em graus (0 = caçado, 45 = folgado)
    # ------------------------------------------------------------------
    @staticmethod
    def fuzzy_sail_control(apparent_wind_angle_deg: float) -> float:
        # Remapeamento da convenção do sensor para convenção aeronáutica:
        #   Sensor: 0° = vento pela popa (tailwind), ±180° = vento pela proa (headwind)
        #   Aero:   0° = vento pela proa (no-go),    180°  = vento pela popa (running)
        # Fórmula: awa_aero = 180 - |awa_sensor|
        awa = 180.0 - abs(float(apparent_wind_angle_deg))
        awa = max(0.0, min(180.0, awa))  # clamp para [0, 180]

        # No-go zone / close-hauled  (0–45° aero = proa ao vento)
        if awa <= 45.0:
            return 0.0

        # Close-reach → beam reach  (45–90°): linear 0→20°
        if awa <= 90.0:
            return (awa - 45.0) * (20.0 / 45.0)

        # Broad reach  (90–135°): linear 20→40°
        if awa <= 135.0:
            return 20.0 + (awa - 90.0) * (20.0 / 45.0)

        # Running (tailwind)  (135–180°): 40→45°
        return 40.0 + (awa - 135.0) * (5.0 / 45.0)

    # ------------------------------------------------------------------
    # rescaleObs: 11D — remove índice 5 (boom) da observação do PPO
    # ------------------------------------------------------------------
    def rescaleObs(self, observations, dzones):
        robs = np.zeros(11, dtype=np.float32)
        robs[0]  = 2 * (observations[0] / self.DMAX) - 1   # dist waypoint
        robs[1]  = observations[1] / 180.0                  # bearing waypoint
        robs[2]  = observations[2] / 10.0                   # wind speed
        robs[3]  = observations[3] / 15.0 - 1               # surge velocity
        robs[4]  = observations[4] / 180.0                  # AWA
        # obs[5] (boom angle) omitido — controlado pelo Fuzzy
        robs[5]  = observations[6] / 60.0                   # rudder angle
        robs[6]  = observations[7] / 5.0                    # motor power
        robs[7]  = observations[8] / 180.0                  # previous bearing
        robs[8]  = np.clip(dzones[0] / 20.0 - 1, -1, 1)    # laser proximity
        robs[9]  = np.clip(self._cx / 0.514, -1.0, 1.0)    # current x
        robs[10] = np.clip(self._cy / 0.514, -1.0, 1.0)    # current y
        return robs

    # ------------------------------------------------------------------
    # step: Fuzzy → boom | PPO → rudder + motor
    # ------------------------------------------------------------------
    def step(self, action):
        rospy.wait_for_service("/gazebo/unpause_physics")
        try:
            self.unpause()
        except rospy.ServiceException:
            rospy.logerr("/gazebo/unpause_physics service call failed!")

        try:
            obs  = self.getObservations()
            dfo  = self.laser_scan.copy()

            # --- Fuzzy: AWA bruto está em obs[4] (graus, 0-180) ---
            boom_cmd = self.fuzzy_sail_control(obs[4])

            # --- PPO: action[0]=rudder, action[1]=motor ---
            rudder_cmd = float(action[0]) * 60.0
            engine_cmd = float(action[1]) * 5.0

            act = np.array([boom_cmd, rudder_cmd, engine_cmd])
            if np.any(np.isnan(act)) or np.any(np.isinf(act)):
                raise ValueError(f"Invalid actuator commands: {act}")

            self.boomAng_pub.publish(float(boom_cmd))
            self.rudderAng_pub.publish(float(rudder_cmd))
            self.enginePower_pub.publish(int(engine_cmd))

            obs  = self.getObservations()
            dfo  = self.laser_scan.copy()

            rospy.wait_for_service("/gazebo/pause_physics")
            try:
                self.pause()
            except rospy.ServiceException:
                rospy.logerr("/gazebo/pause_physics service call failed!")

            robs   = self.rescaleObs(obs, dfo)
            goal   = self.hierarchical_agent.high_level_agent.current_waypoint
            pos    = np.array([obs[9], obs[10]])
            reward = self.rewardFunction(obs, dfo, pos, goal)

            done  = bool(
                (obs[0] < 5.1) or
                (obs[0] > self.DMAX) or
                (np.min(dfo[[0, 4]]) < 2) or
                (np.min(dfo[[1, 2, 3]]) < 5) or
                (np.isnan(obs).any())
            )
            trunc = bool(self.step_count > 1000)

            self.PREVOBS     = obs
            self.step_count += 1

            if obs[0] < 5.1:
                hl = self.hierarchical_agent.high_level_agent
                hl.current_index = (hl.current_index + 1) % len(hl.waypoints)

            return robs, reward, done, trunc, {}

        except (ValueError, Exception) as e:
            rospy.logerr(f"Step failed: {e}")
            return np.zeros(self.observation_space.shape), 0.0, True, True, {}

    # ------------------------------------------------------------------
    # rewardFunction: sem wind_bonus (Fuzzy já cuida do trim)
    # ------------------------------------------------------------------
    def rewardFunction(self, obs, dfo, position, goal):
        if obs[0] < 5.1:
            return 1.0
        if obs[0] > self.DMAX:
            return -1.0

        dS0 = self.PREVOBS[0] - obs[0]
        progress = np.clip(5.0 * dS0 / self.DMAX, -1.0, 1.0)

        min_dfo = np.min(dfo)
        if min_dfo < 2:
            obstacle_penalty = -1.0
        elif min_dfo < 5:
            obstacle_penalty = -0.5
        else:
            obstacle_penalty = 0.0

        return float(np.clip(progress + obstacle_penalty, -1.0, 1.0))


# =============================================================================
# EboatV4_v0 — PPO (rudder + motor) + Polynomial CL/CD sail control
# Sail controller derived from polynomial fit of Bermuda rig CL(α)/CD(α)
# curves (Claughton & Campbell 1994), following ecrew team's recommendation
# (Eduardo Charles) to fit polynomial aerodynamic coefficients from data.
#
# For each AWA the optimal boom angle maximises the driving force:
#   F_drive ∝ CL(α)·sin(AWA) - CD(α)·cos(AWA)  where α = AWA - boom
# The resulting optimal_boom(AWA) curve is stored as a degree-3 polynomial.
# =============================================================================
class EboatV4_v0(EboatV3_v0):
    """
    Same architecture as EboatV3_v0 (2D PPO action, 11D obs) but replaces
    the piecewise-linear Fuzzy controller with a physics-based polynomial
    sail model derived from CL/CD aerodynamic coefficients.
    """

    # Degree-3 polynomial coefficients for optimal_boom = p(AWA/180)
    # Fitted from Bermuda rig CL/CD data — generated by fit_poly_sail.py
    _BOOM_POLY = np.array([459.40877388, -688.7410437, 283.82241528, -1.69965775],
                          dtype=np.float64)

    @staticmethod
    def poly_sail_control(apparent_wind_angle_deg: float) -> float:
        """
        Compute optimal boom angle from raw sensor AWA using polynomial CL/CD model.

        Sensor convention: 0° = tailwind (wind from stern), ±180° = headwind.
        Aeronautical convention: 0° = headwind (no-go), 180° = tailwind (running).

        Returns boom angle in degrees in [0, 45].
        """
        # Remap sensor → aeronautical convention
        awa_aero = 180.0 - abs(float(apparent_wind_angle_deg))
        awa_aero = max(0.0, min(180.0, awa_aero))
        boom = float(np.polyval(EboatV4_v0._BOOM_POLY, awa_aero / 180.0))
        return float(np.clip(boom, 0.0, 45.0))

    def step(self, action):
        """
        Poly CL/CD → boom  |  PPO → rudder + motor
        Same logic as EboatV3_v0.step but uses poly_sail_control instead of fuzzy.
        """
        rospy.wait_for_service("/gazebo/unpause_physics")
        try:
            self.unpause()
        except rospy.ServiceException:
            rospy.logerr("/gazebo/unpause_physics service call failed!")

        try:
            obs  = self.getObservations()
            dfo  = self.laser_scan.copy()

            # Polynomial CL/CD controller for boom
            boom_cmd   = self.poly_sail_control(obs[4])
            rudder_cmd = float(action[0]) * 60.0
            engine_cmd = float(action[1]) * 5.0

            act = np.array([boom_cmd, rudder_cmd, engine_cmd])
            if np.any(np.isnan(act)) or np.any(np.isinf(act)):
                raise ValueError(f"Invalid actuator commands: {act}")

            self.boomAng_pub.publish(float(boom_cmd))
            self.rudderAng_pub.publish(float(rudder_cmd))
            self.enginePower_pub.publish(int(engine_cmd))

            obs  = self.getObservations()
            dfo  = self.laser_scan.copy()

            rospy.wait_for_service("/gazebo/pause_physics")
            try:
                self.pause()
            except rospy.ServiceException:
                rospy.logerr("/gazebo/pause_physics service call failed!")

            robs   = self.rescaleObs(obs, dfo)
            goal   = self.hierarchical_agent.high_level_agent.current_waypoint
            pos    = np.array([obs[9], obs[10]])
            reward = self.rewardFunction(obs, dfo, pos, goal)

            done  = bool(
                (obs[0] < 5.1) or
                (obs[0] > self.DMAX) or
                (np.min(dfo[[0, 4]]) < 2) or
                (np.min(dfo[[1, 2, 3]]) < 5) or
                (np.isnan(obs).any())
            )
            trunc = bool(self.step_count > 1000)

            self.PREVOBS     = obs
            self.step_count += 1

            if obs[0] < 5.1:
                hl = self.hierarchical_agent.high_level_agent
                hl.current_index = (hl.current_index + 1) % len(hl.waypoints)

            return robs, reward, done, trunc, {}

        except (ValueError, Exception) as e:
            rospy.logerr(f"EboatV4_v0.step error: {e}")
            return np.zeros(self.observation_space.shape), 0.0, True, True, {}
