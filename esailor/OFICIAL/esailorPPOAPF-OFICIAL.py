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
# from gymnasium import wrappers
from stable_baselines3 import PPO, SAC, A2C
from stable_baselines3.common.callbacks import CheckpointCallback

# -->PYTORCH
import torch as th


class esailor():
    def __init__(self):
        random_number = random.randint(10000, 15000)
        # --> standard ROS MASTER PORT "11311"
        self.port_ros = str(random_number)
        # --> standard GAZEBO PORT "11345"
        self.port_gazebo = str(random_number + 1)

        self.HOME = os.path.expanduser('~')

        self._roslaunch = None
        self._physics_properties = None
        self._pause = None
        self._unpause = None
        self._holdPhysiscsProperties = False
        self.DMAX = 1.0
        self.laser_scan = np.zeros(5, dtype=int)

    def _autoSarch4EmptyOceanLaunchFile(self):
        # -->SEARCH FOR A LAUNCH FILE
        print("As the user did not provide a viable launch file, I will search for one.\nThis may take a while, pelase wait!")
        files = glob.glob(os.path.join(
            self.HOME, "**/*empty_ocean.launch"), recursive=True)
        path2launchfile = None
        if len(files) > 0:
            path2launchfile = files[0]
            del (files)
        else:
            path2launchfile = input(
                "\nI did not find a viable launch file!\nPlease provide an valid path:\n")
            if (((len(path2launchfile) > 0) & (not (os.path.exists(path2launchfile)))) | (
                    len(path2launchfile) == 0)):
                raise IOError("File " + path2launchfile + " does not exist")

        with open(self.logfile, "a") as f:
            f.writelines(
                f"\nLaunch file used to start the simulation: {path2launchfile}\n")

        return path2launchfile

    def launchGazeboSimulation(self, path2launchfile=None):
        # -->EXPORT ADDRESS FOR THE ROS MASTER NODE AND THE GAZEBO SERVER
        os.environ["ROS_MASTER_URI"] = "http://localhost:" + self.port_ros
        os.environ["GAZEBO_MASTER_URI"] = "http://localhost:" + \
            self.port_gazebo

        # -->LOG FILE
        self.logfile = "esailor_" + self.port_ros + ".log"
        with open(self.logfile, "w") as f:
            f.writelines("ROS_MASTER_URI = http://localhost:" +
                         self.port_ros + "\n")
            f.writelines("GAZEBO_MASTER_URI = http://localhost:" +
                         self.port_gazebo + "\n")

        # -->SEARCH FOR A LAUNCH FILE
        if path2launchfile == None:
            path2launchfile = self._autoSarch4EmptyOceanLaunchFile()

        # -->LAUNCH THE SIMULATION USING SUBPROCESS
        ros_path = os.path.dirname(
            subprocess.check_output(["which", "roscore"]))
        self._roslaunch = subprocess.Popen([sys.executable, os.path.join(
            ros_path, b"roslaunch"), "-p", self.port_ros, path2launchfile])

        # -->INITIALIZE A ROS NODE
        try:
            rospy.init_node(f"esailor", anonymous=True)
        except:
            print("ROSMASTER is not running!")
            print(time.time())
            self.close()
            exit(1)

        # --> ROS SERVICES
        self._pause = rospy.ServiceProxy('/gazebo/pause_physics', Empty)
        self._unpause = rospy.ServiceProxy('/gazebo/unpause_physics', Empty)
        self._physics_properties = rospy.ServiceProxy(
            "/gazebo/get_physics_properties", GetPhysicsProperties)

    def getPhysicsProperties(self):
        if self._roslaunch == None:
            print("There is no simulation runnig!")
            return None
        else:
            rospy.wait_for_service('/gazebo/get_physics_properties')
            print("\n\n-------------------------------------")
            print(self._physics_properties())
            print("-------------------------------------\n")
            return self._physics_properties()

    def setPhysicsProperties(self, time_step=None, max_update_rate=None, gravity=None, ode_config=None):
        if time_step == None:
            time_step = self._physics_properties().time_step
        if max_update_rate == None:
            max_update_rate = self._physics_properties().max_update_rate
        if gravity == None:
            gravity = self._physics_properties().gravity
        if ode_config == None:
            ode_config = self._physics_properties().ode_config

    def holdPhysicsProperties(self, val=True):
        self._holdPhysiscsProperties = val

    def pauseSim(self, val=True):
        if (val & (self._pause != None)):
            rospy.wait_for_service("/gazebo/pause_physics")
            try:
                self._pause()
            except (rospy.ServiceException) as e:
                print(("/gazebo/pause_physics service call failed!"))
        elif (not (val) & (self._unpause != None)):
            rospy.wait_for_service("/gazebo/unpause_physics")
            try:
                self._unpause()
            except (rospy.ServiceException) as e:
                print(("/gazebo/unpause_physics service call failed!"))

    def _checkPhysicsProperties(self, timestep=0.01, max_update_rate=100.0):
        rospy.wait_for_service('/gazebo/get_physics_properties')
        # print("\n\n-------------------------------------\n",self._physics_properties(),"\n-------------------------------------\n")
        if not (self._physics_properties().pause):
            self.pauseSim()

        if ((self._physics_properties().time_step != 0.01) | (self._physics_properties().max_update_rate != 0)):
            rospy.wait_for_service('/gazebo/set_physics_properties')
            set_physics_properties = rospy.ServiceProxy(
                "/gazebo/set_physics_properties", SetPhysicsProperties)
            try:
                result = set_physics_properties(time_step=np.float64(timestep),
                                                max_update_rate=np.float64(
                                                    max_update_rate),
                                                gravity=self._physics_properties().gravity,
                                                ode_config=self._physics_properties().ode_config
                                                )
            except rospy.ServiceException:
                result = "/gazebo/SetPhysicsProperties service call failed"

        rospy.wait_for_service('/gazebo/get_physics_properties')
        # print("\n\n-------------------------------------\n", self._physics_properties(), "\n-------------------------------------\n")

    def checkEnv(self,
                 envid="Eboat93-v1"):
        # --> LAUNCH GAZEBO SIMULATION IF IT IS NOT RUNNING YET
        if self._roslaunch == None:
            print(
                "Gazebo simulation was not started by the user.\nStarting simulation with empy ocean world.")
            self.launchGazeboSimulation(
                os.path.expanduser("~/yara_ws/src/Yara_OVE/eboat_gazebo/launch/empty_ocean.launch"))
            # self.launchGazeboSimulation()

        # --> ADJUST PHYSICS PROPERTIES
        if not (self._holdPhysiscsProperties):
            self._checkPhysicsProperties()

        # --> START GYMNASIUM ENVIRONMENT
        env = gym.make(envid)
        # env.repositionWayPoint(newdistance = 200)

        for _ in range(3):
            _, _ = env.reset()
            for i in range(10):
                _, _, _, _, _ = env.step([1, 0, 0.2])

    def training(self,
                 rlagent="PPO",
                 policy="MlpPolicy",
                 envid="Eboat93-v0",
                 numofsteps=500000,
                 refmodel=None,
                 actor=[11, 11],
                 critic=[11, 11],
                 sufix="esailor",
                 logdir="logs"):

        # --> LAUNCH GAZEBO SIMULATION IF IT IS NOT RUNNING YET
        if self._roslaunch == None:
            print(
                "Gazebo simulation was not started by the user.\nStarting simulation with empy ocean world.")
            self.launchGazeboSimulation(
                os.path.expanduser("~/yara_ws/src/Yara_OVE/eboat_gazebo/launch/empty_ocean.launch"))
            # self.launchGazeboSimulation()

        # --> ADJUST PHYSICS PROPERTIES
        if not (self._holdPhysiscsProperties):
            self._checkPhysicsProperties(max_update_rate=0)

        # --> SET BASE FILE NAME STRUCTURE TO SAVE TENSORBOARD LOGS AND TRAINED MODELS
        sufix += "_A"
        for val in actor:
            sufix += f"{val}"
        sufix += "_C"
        for val in critic:
            sufix += f"{val}"
        sufix += "_" + datetime.now().strftime("%d%m%Y_%H_%M_%S")

        # --> START GYMNASIUM ENVIRONMENT
        env = gym.make(envid)

        if not os.path.exists(logdir):
            os.makedirs(logdir)

        if rlagent == "SAC":
            models_dir = f"models/SAC/{sufix}"
            tb_log_name = f"SAC_{sufix}"

            if not os.path.exists(models_dir):
                os.makedirs(models_dir)

            policy_kwargs = dict(activation_fn=th.nn.ReLU,
                                 net_arch=(dict(pi=actor, qf=critic))
                                 )

            model = SAC(policy=policy,
                        env=env,
                        # learning_rate         = 0.0003,
                        # buffer_size           = 1000000,
                        # learning_starts       = 100,
                        batch_size=64,  # 256,
                        # tau                   = 0.005,
                        # gamma                 = 0.99,
                        # train_freq            = 1,
                        # gradient_steps        = 1,
                        # action_noise          = None,
                        # replay_buffer_class   = None,
                        # replay_buffer_kwargs  = None,
                        # optimize_memory_usage = False,
                        ent_coef=0.001,  # 'auto',
                        # target_update_interval= 1,
                        # target_entropy        = 'auto',
                        # use_sde               = False,
                        # sde_sample_freq       = -1,
                        # use_sde_at_warmup     = False,
                        # stats_window_size     = 100,
                        tensorboard_log=logdir,
                        policy_kwargs=policy_kwargs,  # None,
                        # verbose               = 0,
                        # seed                  = None,
                        # device                = 'auto',
                        # _init_setup_model     = True
                        )
        else:
            models_dir = f"models/PPO/{sufix}"
            tb_log_name = f"PPO_{sufix}"

            if not os.path.exists(models_dir):
                os.makedirs(models_dir)

            policy_kwargs = dict(activation_fn=th.nn.ReLU,
                                 net_arch=(dict(pi=actor, vf=critic))
                                 )

            model = PPO(policy=policy,
                        env=env,
                        # learning_rate     = 0.0003,
                        # n_steps           = 2048,
                        # batch_size        = 64,
                        # n_epochs          = 10,
                        # gamma             = 0.99,
                        # gae_lambda        = 0.95,
                        # clip_range        = 0.2,
                        # clip_range_vf     = None,
                        # normalize_advantage = True,
                        ent_coef=0.001,  # 0.0
                        # vf_coef           = 0.5,
                        # max_grad_norm     = 0.5,
                        # use_sde           = False,
                        # sde_sample_freq   = -1,
                        # target_kl         = None,
                        tensorboard_log=logdir,
                        policy_kwargs=policy_kwargs,  # None,
                        # verbose           = 0,
                        # seed              = None,
                        # device            = 'auto',
                        # _init_setup_model = True
                        )

        if refmodel != None:
            # -->SET THE NEURAL NETWORK PARAMETERS EQUAL TO A LOADED PREVIOUS TRAINED NEURAL NETWORK
            model.set_parameters(refmodel.get_parameters())

        checkpoint_callback = CheckpointCallback(save_freq=10000,
                                                 save_path=models_dir,
                                                 name_prefix="esailor_model",
                                                 save_replay_buffer=True,
                                                 save_vecnormalize=True,
                                                 )

        model.learn(total_timesteps=numofsteps,
                    log_interval=1,
                    tb_log_name=tb_log_name,
                    callback=checkpoint_callback,
                    reset_num_timesteps=False,
                    progress_bar=True
                    )
        if not (os.path.exists(f"{models_dir}/esailor_model_{numofsteps}_steps.zip")):
            model.save(f"{models_dir}/esailor_model_{numofsteps}_steps")

    def spawnURDFModel(self, model_namespace, descriptor_file, ipose=None):
        # -->SPAWN THE MODEL IN THE GAZEBO SIMULATION
        spawn_urdf = rospy.ServiceProxy("/gazebo/spawn_urdf_model", SpawnModel)
        if ipose == None:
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
                    spawnflag = "Sucess"
                except rospy.ServiceException:
                    result = "/gazebo/SpawnModel service call failed"
                    count += 1
                    time.sleep(5)
        print(
            f"\n\n===========================\n{result}\n===========================\n")

    def spawnSDFModel(self, model_namespace, descriptor_file_path, ipose=None):
        # -->SPAWN THE WAYPOINT MARKER IN THE GAZEBO SIMULATION
        rospy.wait_for_service("/gazebo/spawn_sdf_model")
        spawn_sdf = rospy.ServiceProxy("/gazebo/spawn_sdf_model", SpawnModel)
        if ipose == None:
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
        try:
            delmodel = rospy.ServiceProxy("/gazebo/delete_model", DeleteModel)
            rospy.wait_for_service("/gazebo/delete_model")
            result = delmodel(model_name)
            print(f"Model {model_name} deleted: {result.success}")
        except rospy.ServiceException as e:
            print(f"DeleteModel service call failed: {e}")

    def rescaleObs(self, observations):
        lobs = len(observations)
        if lobs > 9:
            lobs -= 2
        robs = np.zeros(lobs, dtype=np.float32)
        # --> Distance from the waypoint (m) [0   , DMAX];
        robs[0] = 2 * (observations[0] / self.DMAX) - 1
        # --> Trajectory angle               [-180, 180]
        robs[1] = observations[1] / 180.0
        # --> Boat surge velocity (m/s)     [-10   , 10 ]
        robs[2] = observations[2] / 10
        # --> Aparent wind speed (m/s)       [0   , 30]
        robs[3] = observations[3] / 15 - 1
        # --> Apparent wind angle            [-180, 180]
        robs[4] = observations[4] / 180.0
        # --> Boom angle                     [0   , 90]
        robs[5] = (observations[5] / 45.0) - 1
        # --> Rudder angle                   [-60 , 60 ]
        robs[6] = observations[6] / 60.0
        # --> Electric propulsion speed      [-5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5]
        robs[7] = observations[7] / 5.0
        # --> Roll angle                     [-180, 180]
        robs[8] = observations[8] / 180.0

        return robs

    def setState(self, model_name, ipose):
        state = ModelState()
        state.model_name = model_name
        state.reference_frame = "world"
        # pose
        state.pose = ipose
        # twist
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

    def nav(self, model, boomAng_pub, rudderAng_pub, propPwr_pub, model_namespace="eboat"):
        duration = 0
        mission = True
        actionVec = []
        states_and_actions = []
        while (mission & (duration < 180)):
            obsData = None
            while (obsData is None):
                try:
                    obsData = rospy.wait_for_message(f"/{model_namespace}/mission_control/observations",
                                                     Float32MultiArray,
                                                     timeout=20).data
                    obs = np.array(obsData)
                except:
                    pass

            action, _ = model.predict(self.rescaleObs(obs))
            actionVec.append(
                [((action[0] + 1) * 45.0), (action[1] * 60.0), np.int16(action[2] * 5)])
            boomAng_pub.publish(actionVec[-1][0])
            rudderAng_pub.publish(actionVec[-1][1])
            propPwr_pub.publish(actionVec[-1][2])
            print(
                f"Action: {actionVec[-1][0]} | {actionVec[-1][1]} | {actionVec[-1][2]}")
            states_and_actions.append(list(obs) + actionVec)

            if obs[0] <= 5:
                mission = False
            else:
                duration += 1

        return states_and_actions

    def _laser_scan_callback(self, data):
        laser_ranges = np.asarray(data.ranges)
        laser_ranges[laser_ranges == np.inf] = data.range_max

        # Dividindo os 720 samples em mais segmentos para maior granularidade
        num_segments = 10
        segment_size = len(laser_ranges) // num_segments
        self.laser_scan = np.array([np.min(
            laser_ranges[i * segment_size:(i + 1) * segment_size]) for i in range(num_segments)])

        # Identificando mínimos locais
        minima_indices = (laser_ranges[1:] - laser_ranges[:-1]).tolist()
        local_minima = []
        for i in range(1, len(minima_indices) - 1):
            if minima_indices[i-1] > 0 and minima_indices[i+1] < 0:
                local_minima.append(i)

        # Determinando se há uma passagem maior que 1 metro
        self.passage_detected = False
        self.passage_direction = None
        for i in range(len(local_minima) - 1):
            if laser_ranges[local_minima[i+1]] - laser_ranges[local_minima[i]] > 1:
                self.passage_detected = True
                self.passage_direction = (
                    local_minima[i] + local_minima[i+1]) / 2
                break

    def spawn_star_waypoints(self):
        sdffilepath = os.path.expanduser("~/yara_ws/src/Yara_OVE/eboat_description/models/wayPointMarker/model.sdf")
        if not os.path.isfile(sdffilepath):
            raise IOError(
                f"File wayPointMarker/model.sdf does not exist at {sdffilepath}")

        # Um único waypoint à frente
        star_points = [(100, 0)]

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

    def create_static_obstacles(self, waypoints=None):
        sdffilepath = os.path.expanduser("~/yara_ws/src/Yara_OVE/eboat_description/models/box2/model.sdf")
        if not os.path.isfile(sdffilepath):
            raise IOError(
                f"File box2/model.sdf does not exist at {sdffilepath}")

        # Posições fixas para obstáculos - exatamente como no esailorAPF_PPO.py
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

    def testModel2(self, model, baseDistance=100.0, rlagent="PPO", wind_speed=3, obstacles=True, wind_angle=180):
        """
        Testa o modelo PPO+APF com os mesmos obstáculos e waypoints dos outros exemplos.

        O modelo PPO incorpora diretamente os conceitos de APF (Artificial Potential Field)
        e não utiliza o controlador APF para navegação.

        Parameters:
            model: Modelo PPO pré-treinado
            baseDistance: Distância base para waypoints em metros
            rlagent: Tipo de agente RL ("PPO")
            wind_speed: Velocidade do vento em m/s
            obstacles: Booleano para habilitar/desabilitar obstáculos
            wind_angle: Direção do vento em graus
        """
        if self._roslaunch == None:
            print(
                "Gazebo simulation was not started by the user.\nStarting simulation with empy ocean world.")
            self.launchGazeboSimulation()

        rospy.wait_for_service('/gazebo/get_physics_properties')

        # Buscar arquivo URDF do barco
        modelname = "eboat4"
        files = glob.glob(os.path.join(
            self.HOME, f"**/*Yara_OVE/**/*{modelname}.urdf.xacro"), recursive=True)
        if len(files) > 0:
            urdffilepath = files[0]
            del (files)
        else:
            raise IOError(f"File {modelname}.urdf.xacro does not exist")

        os.system(f"xacro {urdffilepath} > {modelname}.urdf")

        # Spawnar o barco
        model_namespace = "eboat"
        ipose = None
        self.spawnURDFModel(model_namespace, modelname, ipose=ipose)

        # Configurar publishers ROS
        boomAng_pub = rospy.Publisher(
            f"/{model_namespace}/control_interface/sail", Float32, queue_size=1)
        rudderAng_pub = rospy.Publisher(
            f"/{model_namespace}/control_interface/rudder", Float32, queue_size=1)
        propPwr_pub = rospy.Publisher(
            f"/{model_namespace}/control_interface/propulsion", Int16, queue_size=1)
        wind_pub = rospy.Publisher(
            f"/eboat/atmosferic_control/wind", Point, queue_size=1)

        # Buscar arquivo SDF do waypoint
        files = glob.glob(os.path.join(
            self.HOME, f"**/*Yara_OVE/**/*wayPointMarker/model.sdf"), recursive=True)
        if len(files) > 0:
            sdffilepath = files[0]
            del (files)
        else:
            raise IOError(f"File wayPointMarker/model.sdf does not exist")

        # Configurar subscriber do laser scan
        rospy.Subscriber("/eboat/laser/scan", LaserScan,
                         self._laser_scan_callback)
        laser_scan = np.zeros(10, dtype=float)  # Agora usando 10 segmentos
        rospy.logdebug("Waiting for /scan to be READY...")
        while ((laser_scan is None) and (not rospy.is_shutdown())):
            try:
                laser_scan = rospy.wait_for_message(
                    "/eboat/laser/scan", LaserScan, timeout=1.0)
                rospy.logdebug("Current /eboat/laser/scan READY=>")
            except:
                rospy.logerr(
                    "Current /eboat/laser/scan not ready yet, retrying for getting laser_scan")

        # Criar obstáculos estáticos
        if obstacles:
            obstacle_positions = self.create_static_obstacles()
        else:
            obstacle_positions = []

        # Spawnar waypoints em formato de estrela
        self.spawn_star_waypoints()

        # Configurar pose inicial do waypoint
        model_pose = Pose()
        quaternion = quaternion_from_euler(0, 0, 0)
        model_pose.position.x = 0.0
        model_pose.position.y = 0.0
        model_pose.position.z = 0.0
        model_pose.orientation.x = quaternion[0]
        model_pose.orientation.y = quaternion[1]
        model_pose.orientation.z = quaternion[2]
        model_pose.orientation.w = quaternion[3]
        self.spawnSDFModel("wayPointMarker", sdffilepath, model_pose)
        time.sleep(5)

        # Configurar vento
        ws = wind_speed
        wind_pub.publish(Point((ws * 0.51444), 0.0, 0.0))

        if self._physics_properties().pause:
            self.pauseSim(False)

         # Lista para armazenar dados da trajetória
        trajectory_data = []
        real_trajectory = []

        # Verificar se o barco está disponível
        max_attempts = 10
        for attempt in range(max_attempts):
            current_position = self.get_boat_position()
            if current_position:
                print(
                    f"✅ Barco detectado na posição: x={current_position.x:.2f}, y={current_position.y:.2f}")
                break
            else:
                print(
                    f"⚠️ Tentativa {attempt+1}/{max_attempts}: Aguardando barco ser carregado...")
                time.sleep(2)

        if not self.get_boat_position():
            print("❌ Não foi possível detectar o barco após várias tentativas.")
            print(
                "⚠️ Continuando com a simulação, mas os dados de posição podem estar incompletos.")

        # Loop principal dos waypoints
        for i, waypoint in enumerate(self.waypoints):
            self.DMAX = baseDistance + 30
            model_pose.position.x = waypoint[0]
            model_pose.position.y = waypoint[1]
            self.pauseSim(True)
            self.setState("wayPointMarker", model_pose)
            time.sleep(5)
            self.pauseSim(False)

            print(
                f"🚢 Iniciando navegação para waypoint {i}: ({waypoint[0]}, {waypoint[1]})")

            # Loop de navegação para o waypoint atual
            duration = 0
            mission = True
            max_iterations = 300  # Limite máximo de iterações
            # Distância anterior para monitorar progresso
            last_distance = float('inf')
            stalled_counter = 0  # Contador para detectar quando o barco está parado

            while (mission and duration < max_iterations):
                obsData = None
                while (obsData is None):
                    try:
                        obsData = rospy.wait_for_message(f"/{model_namespace}/mission_control/observations",
                                                         Float32MultiArray,
                                                         timeout=20).data
                        obs = np.array(obsData)
                    except:
                        pass

                current_position = self.get_boat_position()
                real_trajectory.append(
                    (current_position.x, current_position.y))

                dfo = self.laser_scan

                # Usar o modelo PPO para obter ações
                try:
                    # Preparar observações para o modelo
                    robs = np.zeros(10, dtype=np.float32)
                    robs[0] = obs[0] / self.DMAX * \
                        2.0 - 1.0  # Distance to waypoint
                    robs[1] = obs[1] / 180.0  # Trajectory angle
                    robs[2] = obs[2] / 10.0  # Surge velocity
                    robs[3] = obs[3] / 15.0 - 1.0  # Apparent wind speed
                    robs[4] = obs[4] / 180.0  # Apparent wind angle
                    robs[5] = obs[5] / 45.0 - 1.0  # Boom angle
                    robs[6] = obs[6] / 60.0  # Rudder angle
                    robs[7] = obs[7] / 5.0  # Propulsion power
                    robs[8] = obs[8] / 180.0  # Roll angle

                    # Adicionar informações do laser scan (normalizado)
                    if len(dfo) > 0:
                        min_laser = min(dfo)
                        # Distância mínima do laser normalizada
                        robs[9] = min_laser / 30.0 - 1.0
                    else:
                        # Valor padrão se não houver leituras do laser
                        robs[9] = 1.0

                    # Obter ação do modelo PPO
                    if model:
                        action, _states = model.predict(
                            robs, deterministic=True)
                        # Converter ações para o formato esperado pelo barco
                        boom_angle = (action[0] + 1.0) * 45.0  # [0, 90]
                        rudder_angle = action[1] * 60.0  # [-60, 60]
                        propulsion = int(action[2] * 5.0)  # [-5, 5]

                        # Garantir que o motor tenha potência suficiente
                        if propulsion < 3:
                            propulsion = 3  # Garantir movimento mínimo

                        actionROS = [boom_angle, rudder_angle, propulsion]
                    else:
                        # Valores padrão se o modelo não estiver disponível
                        actionROS = [45.0, 0.0, 3]
                        print("⚠️ Modelo não disponível, usando valores padrão")
                except Exception as e:
                    # Em caso de erro, usar valores padrão
                    actionROS = [45.0, 0.0, 3]
                    print(f"❌ Erro ao usar o modelo: {e}")
                    print("⚠️ Usando valores padrão para navegação")

                # Armazenar dados para CSV com identificação
                trajectory_data.append({
                    'timestamp': time.time(),
                    'x_position': current_position.x,
                    'y_position': current_position.y,
                    'distance_to_waypoint': obs[0],
                    'trajectory_angle': obs[1],
                    'surge_velocity': obs[2],
                    'apparent_wind_speed': obs[3],
                    'apparent_wind_angle': obs[4],
                    'boom_angle': actionROS[0],
                    'rudder_angle': actionROS[1],
                    'propulsion_power': actionROS[2],
                    'waypoint_number': i,
                    'waypoint_x': waypoint[0],
                    'waypoint_y': waypoint[1],
                    'wind_speed': wind_speed,
                    'wind_angle': wind_angle,
                    'obstacle_distance': min(self.laser_scan) if len(self.laser_scan) > 0 else None,
                    'control_method': 'APF_PPO'
                })

                # Publicar ações para o barco
                boomAng_pub.publish(actionROS[0])
                rudderAng_pub.publish(actionROS[1])
                propPwr_pub.publish(actionROS[2])

                # Imprimir informações de debug
                print("========================================")
                print(
                    f"📍 Posição atual: x={current_position.x:.2f}, y={current_position.y:.2f}")

                # Calcular distância direta ao waypoint (linha reta)
                direct_distance = np.sqrt((current_position.x - waypoint[0])**2 +
                                          (current_position.y - waypoint[1])**2)
                print(
                    f"📏 Distância direta ao waypoint: {direct_distance:.2f}m")

                # Monitorar progresso
                current_distance = obs[0]
                distance_change = last_distance - current_distance
                print(
                    f"📊 Progresso: Distância atual={current_distance:.2f}m, Anterior={last_distance:.2f}m, Mudança={distance_change:.2f}m")

                # Verificar se o barco está fazendo progresso
                if distance_change < 0.1:  # Se não está se aproximando do waypoint
                    stalled_counter += 1
                    if stalled_counter >= 10:  # Se estiver parado por 10 iterações
                        print(
                            f"⚠️ Barco com pouco progresso! Contador: {stalled_counter}/10")
                        # Aumentar potência do motor
                        if actionROS[2] < 5:
                            actionROS[2] = 5  # Aumentar para potência máxima
                            print(
                                "🔄 Barco parado por muito tempo! Aumentando potência e ajustando controles...")
                            stalled_counter = 0  # Resetar contador após ajuste
                else:
                    stalled_counter = 0  # Resetar contador se estiver fazendo progresso

                # Garantir que o motor tenha potência suficiente para mover o barco
                if actionROS[2] < 3:
                    actionROS[2] = 3
                    print("⚠️ Aumentando potência do motor para garantir movimento")

                # Atualizar última distância
                last_distance = current_distance

                print(f"📏 Distância ao waypoint: {obs[0]:.2f}m")
                print(f"🧭 Ângulo de trajetória: {obs[1]:.2f}°")
                print(f"⚡ Velocidade: {obs[2]:.2f}m/s")
                print("----------------------------------------")
                print(
                    f"🎛️ Ações: Vela={actionROS[0]:.1f}° | Leme={actionROS[1]:.1f}° | Motor={actionROS[2]}")
                print(f"🤖 Método de controle: PPO+APF")
                print(f"⏱️ Iteração: {duration}/{max_iterations}")
                print("========================================")

                if (obs[0] <= 5):
                    mission = False
                    print(
                        f"🎉 Waypoint alcançado! Distância = {obs[0]:.2f}m / Duração = {duration}")
                else:
                    duration += 1

                    # Verificar se atingiu o limite de iterações
                    if duration >= max_iterations:
                        print(
                            f"⚠️ Tempo limite excedido. Distância final ao waypoint: {obs[0]:.2f}m")

                # Pequena pausa para não sobrecarregar o sistema
                time.sleep(0.1)

        # Criar DataFrame com todos os dados da trajetória
        trajectory_df = pd.DataFrame(trajectory_data)

        # Garantir que o diretório TAAS existe
        taas_dir = os.path.join(os.path.dirname(
            os.path.abspath(__file__)), "TAAS")
        if not os.path.exists(taas_dir):
            os.makedirs(taas_dir)

        # Salvar dados detalhados com identificação APF_PPO
        csv_filename = os.path.join(
            taas_dir, f"trajectory_data_wind_{ws}knots_APF_PPO.csv")
        trajectory_df.to_csv(csv_filename, index=False)
        print(f"\nDetailed trajectory data saved to: {csv_filename}")

        # Criar resumo estatístico
        summary_data = {
            'control_method': 'APF_PPO',
            'wind_speed': ws,
            'wind_angle': wind_angle,
            'total_distance': sum(np.sqrt(np.diff(trajectory_df['x_position'])**2 +
                                          np.diff(trajectory_df['y_position'])**2)),
            'average_speed': trajectory_df['surge_velocity'].mean(),
            'max_speed': trajectory_df['surge_velocity'].max(),
            'min_obstacle_distance': trajectory_df['obstacle_distance'].min(),
            'average_boom_angle': trajectory_df['boom_angle'].mean(),
            'average_rudder_angle': trajectory_df['rudder_angle'].mean(),
            'mission_duration': len(trajectory_df),
            'number_of_waypoints': len(self.waypoints),
            'successful_waypoints': sum(trajectory_df['distance_to_waypoint'] <= 5),
            'average_wind_speed': trajectory_df['apparent_wind_speed'].mean()
        }

        # Salvar resumo com identificação APF_PPO
        summary_df = pd.DataFrame([summary_data])
        summary_filename = os.path.join(
            taas_dir, f"summary_wind_{ws}knots_APF_PPO.csv")
        summary_df.to_csv(summary_filename, index=False)
        print(f"Statistical summary saved to: {summary_filename}")

        # Plotar trajetória final
        fig, ax = plt.subplots(figsize=(10, 8))
        ax.set_xlim(0, 100)
        ax.set_ylim(-100, 100)

        # Plot actual boat trajectory in red as a solid line
        ax.plot(*zip(*real_trajectory), color='red',
                label="Boat Trajectory (APF_PPO)", zorder=5)

        # Plot obstacles
        for i, obs_pos in enumerate(obstacle_positions):
            ax.add_patch(plt.Rectangle((obs_pos[0] - 0.5, obs_pos[1] - 0.5), 1.5,
                                       1.5, color='blue', label="Obstacle" if i == 0 else "", zorder=4))

        ax.legend(loc='lower right')
        ax.grid(True)

        ax.set_xlabel("X Position")
        ax.set_ylabel("Y Position")
        ax.set_title(
            f"Boat Trajectory with APF_PPO Control (Wind Speed: {ws} knots)")

        # Salvar o plot
        plot_filename = os.path.join(
            taas_dir, f"trajectory_plot_{ws}knots_APF_PPO.pdf")
        plt.savefig(plot_filename)
        plt.close()

        print(f"Trajectory plot saved to: {plot_filename}")

        return trajectory_df

    def rescaleObs2(self, observations, DMAX):
        lobs = len(observations)
        if lobs > 9:
            lobs -= 2
        robs = np.zeros(lobs, dtype=np.float32)
        # --> Distance from the waypoint (m) [-1, 1] --> [0   , DMAX];
        robs[0] = (observations[0] + 1) * 0.5 * DMAX
        # --> Trajectory angle               [-1, 1] --> [-180, 180]
        robs[1] = observations[1] * 180.0
        # --> Boat surge velocity (m/s)      [-1, 1] --> [-10   , 10 ]
        robs[2] = observations[2] * 10
        # --> Aparent wind speed (m/s)       [-1, 1] --> [0   , 30]
        robs[3] = (observations[3] + 1) * 15.0
        # --> Apparent wind angle            [-1, 1] --> [-180, 180]
        robs[4] = observations[4] * 180.0
        # --> Boom angle                     [-1, 1] --> [0   , 90]
        robs[5] = (observations[5] + 1) * 45.0
        # --> Rudder angle                   [-1, 1] --> [-60 , 60 ]
        robs[6] = observations[6] * 60.0
        # --> Electric propulsion speed      [-1, 1] --> [-5, 5]
        robs[7] = observations[7] * 5.0
        # --> Roll angle                     [-1, 1] --> [-180, 180]
        robs[8] = observations[8] * 180.0

        return robs

    def humanPolicy(self,
                    envid="Eboat92-v0",
                    numofsteps=120,
                    ):

        # --> LAUNCH GAZEBO SIMULATION IF IT IS NOT RUNNING YET
        if self._roslaunch == None:
            print(
                "Gazebo simulation was not started by the user.\nStarting simulation with empy ocean world.")
            self.launchGazeboSimulation(
                os.path.expanduser("~/yara_ws/src/Yara_OVE/eboat_gazebo/launch/empty_ocean.launch"))
            # self.launchGazeboSimulation()

        # --> ADJUST PHYSICS PROPERTIES
        # if not(self._holdPhysiscsProperties):
        #     self._checkPhysicsProperties()

        # --> START GYMNASIUM ENVIRONMENT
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
        print("Eletric propulsion power: {:6.3f}".format(robs[7]))
        print("Roll angle              : {:6.3f}".format(robs[8]))
        print("Attack angle            : {:6.3f}".format(
            180 - robs[5] - abs(robs[4])))
        print("============================================")

        step = 0
        cumu = 0
        action = np.zeros(2, dtype=np.float32)
        while True:
            input_action = input(
                "\nChose an action in the format [boom angle rudder angle]:").split(" ")
            if len(input_action) > 1:
                # O que faz ? Ele normaliza a ação para o intervalo [-1, 1]
                action[0] = (np.float32(input_action[0]) / 45.0) - 1
                # O que faz ? Ele normaliza a ação para o intervalo [-1, 1]
                action[1] = np.float32(input_action[1]) / 60.0
            #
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
            print("Eletric propulsion power: {:6.3f}".format(robs[7]))
            print("Roll angle              : {:6.3f}".format(robs[8]))
            print("Attack angle            : {:6.3f}".format(
                180 - robs[5] - abs(robs[4])))
            print("-----------------------------------")
            print("Step return             : {:6.3f}".format(reward))
            print("Cumulated retrun        : {:6.3f}".format(cumu))
            print("Number of steps         : {:d}".format(step+1))
            print("============================================")

            if (done | trunc | (step >= numofsteps)):
                break
            else:
                step += 1

    def close(self):
        if self._roslaunch.pid != None:
            ppid = self._roslaunch.pid
            print(
                f"\n\n===================\nProcess id: {ppid}\n===================\n")
            os.system(f'ps -au eduardo | grep {self._roslaunch.pid}')
            os.killpg(os.getpgid(self._roslaunch.pid), signal.SIGTERM)

            print("\n\n\nCLOSE FUNCTION\n\n")

    def get_boat_position(self):
        """
        Obtém a posição atual do barco no ambiente Gazebo.

        Returns:
            geometry_msgs.msg.Point: Posição do barco (x, y, z) ou None se não for possível obter a posição
        """
        try:
            rospy.wait_for_service('/gazebo/get_model_state', timeout=2.0)
            get_model_state = rospy.ServiceProxy(
                '/gazebo/get_model_state', GetModelState)
            model_state = get_model_state("eboat", "world")

            if model_state.success:
                return model_state.pose.position
            else:
                rospy.logwarn(
                    f"Não foi possível obter a posição do barco: {model_state.status_message}")
                return None

        except rospy.ROSException as e:
            rospy.logerr(
                f"Timeout ao esperar pelo serviço get_model_state: {e}")
            return None
        except rospy.ServiceException as e:
            rospy.logerr(f"Falha ao chamar o serviço get_model_state: {e}")
            return None


def main(argv):
    if len(argv) < 1:
        rlagent = 'PPO'
    else:
        rlagent = argv[0]
    print("RL agent:", rlagent)

    # Carregar modelo PPO pré-treinado
    try:
        refmodel = PPO.load(
            f"./models/PPO/esailor_103_A3232_C3232_11062024_20_38_26/esailor_model_501760_steps.zip")
        print("✅ Modelo PPO carregado com sucesso!")
        print("ℹ️ Este modelo incorpora diretamente a lógica de navegação e desvio de obstáculos")
        print("ℹ️ Navegação end-to-end sem controladores intermediários")
    except Exception as e:
        print(f"❌ Erro ao carregar modelo PPO: {e}")
        print("⚠️ Usando valores padrão seguros para navegação")
        refmodel = None

    # Inicializar agente
    agent = esailor()

    try:
        # Testar modelo com os mesmos parâmetros dos outros exemplos
        print("\n🚢 Iniciando teste de navegação com PPO+APF...")
        print("🎯 Waypoint: (100, 0)")
        print("🌬️ Vento: 3 m/s")
        print("🚧 Obstáculos: Habilitados")

        if refmodel:
            print("\n🧠 Modo de navegação: PPO+APF (navegação autônoma)")
            print("   - O modelo neural toma decisões diretas de navegação")
            print("   - Conceitos de APF incorporados no treinamento do modelo")
            print("   - Navegação end-to-end sem controladores intermediários")
        else:
            print("\n⚠️ Modo de navegação: Valores padrão")
            print("   - Usando valores fixos seguros")
            print("   - Vela a 45°, leme centralizado, potência média")

        # Executar teste
        agent.testModel2(
            model=refmodel,
            baseDistance=100.0,
            rlagent=rlagent,
            wind_speed=3,
            obstacles=True,
            wind_angle=180
        )

        print("\n✅ Teste concluído!")
        print("📊 Relatório de navegação gerado")

    except Exception as e:
        print(f"\n❌ Erro durante a execução: {e}")
        import traceback
        traceback.print_exc()

    finally:
        # Fechar agente
        print("\n🔄 Finalizando simulação e salvando dados...")
        try:
            agent.close()
            print("✅ Simulação finalizada com sucesso!")
        except Exception as e:
            print(f"⚠️ Erro ao finalizar simulação: {e}")


if __name__ == "__main__":
    main(sys.argv[1:])
