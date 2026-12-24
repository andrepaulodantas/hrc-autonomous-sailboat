#!/usr/bin/env python3

# -->PYTHON UTIL
import sys, os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")))
from controllers.baselines.aco_core import (
    LocalOccupancyGridMap, DistanceCache, MAX_ITERATIONS, NUM_ANTS,
    get_neighbors, calculate_probabilities, ant_colony_optimization, GRID_SIZE, GRID_RESOLUTION, OBSTACLE_BUFFER, find_safe_point
)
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

from fpdf import FPDF
from matplotlib.backends.backend_pdf import PdfPages
import math as _math


# ── Dynamic bots (same setup as astar_replan_moving_vessels and hrc_fuzzy_moving_vessels) ────────────────────────
_BOTS_CFG_ACO = [
    dict(name="bot_1", x0=85.0, y0= 20.0),
    dict(name="bot_2", x0=60.0, y0=-45.0),
    dict(name="bot_3", x0=80.0, y0= 35.0),
    dict(name="bot_4", x0=40.0, y0=  0.0),
    dict(name="bot_5", x0=55.0, y0= 15.0),
    dict(name="bot_6", x0=70.0, y0=-12.0),
]
BOT_COLL_DIST_ACO = 3.5   # caixa bot 4×1.8m + eboat ~4×1.5m → contato a ~3.5m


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
        self.waypoints = []
        self.passage_detected = False  # ✅ Avoid attribute not found error
        self.passage_direction = None  # ✅To indicate the direction of passage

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
        if path2launchfile is None:
            path2launchfile = self._autoSarch4EmptyOceanLaunchFile()

        # -->LAUNCH THE SIMULATION USING SUBPROCESS
        ros_path = os.path.dirname(
            subprocess.check_output(["which", "roscore"]))
        self._roslaunch = subprocess.Popen([sys.executable, os.path.join(
            ros_path, b"roslaunch"), "-p", self.port_ros, path2launchfile])

        time.sleep(15)  # wait for rosmaster to be ready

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
        if self._roslaunch is None:
            print("There is no simulation runnig!")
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
        if (val & (self._pause is not None)):
            rospy.wait_for_service("/gazebo/pause_physics")
            try:
                self._pause()
            except (rospy.ServiceException) as e:
                print(("/gazebo/pause_physics service call failed!"))
        elif (not (val) & (self._unpause is not None)):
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
        if self._roslaunch is None:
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
        # env.repositionWayPoint(newdistance=200)

        for _ in range(3):
            _, _ = env.reset()
            for i in range(10):
                _, _, _, _, _ = env.step([1, 0, 0.2])

    def spawnURDFModel(self, model_namespace, descriptor_file, ipose=None):
        # -->SPAWN THE MODEL IN THE GAZEBO SIMULATION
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
                    spawnflag = "Sucess"
                except rospy.ServiceException:
                    result = "/gazebo/SpawnModel service call failed"
                    count += 1
                    time.sleep(5)
        print(
            f"\n\n===========================\n{result}\n===========================\n")

    def spawnSDFModel(self, model_name, descriptor_file_path, ipose):
        # -->SPAWN THE WAYPOINT MARKER IN THE GAZEBO SIMULATION
        rospy.wait_for_service("/gazebo/spawn_sdf_model")
        spawn_sdf = rospy.ServiceProxy("/gazebo/spawn_sdf_model", SpawnModel)

        with open(descriptor_file_path, "r") as f:
            sdffile = f.read()
            try:
                result = spawn_sdf(model_name=model_name,
                                   model_xml=sdffile,
                                   robot_namespace=model_name,
                                   initial_pose=ipose,
                                   reference_frame="world")
                if result.success:
                    print(f"Model {model_name} spawned successfully.")
                else:
                    print(
                        f"Failed to spawn model {model_name}. {result.status_message}")
            except rospy.ServiceException as e:
                print(f"/gazebo/spawn_sdf_model service call failed: {e}")

    def delete_model(self, model_name):
        try:
            rospy.wait_for_service('/gazebo/get_model_state', timeout=5)
            get_state = rospy.ServiceProxy(
                '/gazebo/get_model_state', GetModelState)
            model_state = get_state(model_name, "world")

            if not model_state.success:
                rospy.logwarn(
                    f"⚠️ Model {model_name} does not exist. Skipping deletion.")
                return

            rospy.wait_for_service('/gazebo/delete_model', timeout=5)
            delete_model_service = rospy.ServiceProxy(
                '/gazebo/delete_model', DeleteModel)
            result = delete_model_service(model_name)

            if result.success:
                rospy.loginfo(f"✅ Model {model_name} deleted successfully.")
            else:
                rospy.logwarn(
                    f"⚠️ Failed to delete model {model_name}. Status: {result.status_message}")

        except rospy.ROSException:
            rospy.logerr("⏳ Timeout while waiting for Gazebo services.")
        except rospy.ServiceException as e:
            rospy.logerr(
                f"❌ Service call failed while deleting {model_name}. Error: {e}")
        except Exception as e:
            rospy.logerr(
                f"🚨 Unexpected error in delete_model({model_name}): {e}")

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
        rospy.wait_for_service('/gazebo/get_model_state')
        get_state = rospy.ServiceProxy(
            '/gazebo/get_model_state', GetModelState)

        model_state = get_state(model_name, "world")
        if not model_state.success:
            print(f"Warning: Model {model_name} does not exist in Gazebo.")
            return  # Avoid calling set_model_state on a non-existent model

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
            print(
                f"/gazebo/set_model_state service call failed for {model_name}")

    def spawn_star_waypoints(self):
        sdffilepath = os.path.expanduser("~/yara_ws/src/eboat_description/models/wayPointMarker/model.sdf")
        if not os.path.isfile(sdffilepath):
            raise IOError(
                f"File wayPointMarker/model.sdf does not exist at {sdffilepath}")

        # A single waypoint ahead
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

    def create_static_obstacles(self):
        sdffilepath = os.path.expanduser("~/yara_ws/src/eboat_description/models/box2/model.sdf")
        if not os.path.isfile(sdffilepath):
            raise IOError(
                f"File box2/model.sdf does not exist at {sdffilepath}")

        # Fixed obstacle positions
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

    def get_boat_position(self):
        try:
            rospy.wait_for_service('/gazebo/get_model_state')
            get_model_state = rospy.ServiceProxy(
                '/gazebo/get_model_state', GetModelState)
            model_state = get_model_state("eboat", "")
            return model_state.pose.position
        except rospy.ServiceException as e:
            print(f"Failed to get boat position. Error: {e}")
            return None

    def create_grid_map(self, width, height, obstacles):
        grid_map = np.zeros((width, height))
        for obstacle in obstacles:
            x, y = obstacle
            grid_map[x, y] = 1  # Mark obstacle
        return grid_map

    def testModel2(self, baseDistance=100.0, wind_speed=4, obstacles=True, wind_angle=180):
        """
        Parameters:
            wind_speed: Wind speed in m/s (recommended range: 2.5 - 6 m/s)
            baseDistance: Base distance for waypoints in meters
            obstacles: Boolean to enable/disable obstacles
            wind_angle: Wind direction in degrees
        """
        # --> CHECK IF THE GAZEBO HAS BEEN STARTED
        if self._roslaunch is None:
            print(
                "Gazebo simulation was not started by the user. Starting simulation with empty ocean world.")
            self.launchGazeboSimulation()

        rospy.wait_for_service('/gazebo/get_physics_properties')

        # --> SEARCH THE BOAT'S URDF FILE
        modelname = "eboat4"
        files = glob.glob(os.path.join(
            self.HOME, f"**/*{modelname}.urdf.xacro"), recursive=True)
        if files:
            urdffilepath = files[0]
        else:
            raise IOError(f"File {modelname}.urdf.xacro does not exist")

        os.system(f"xacro {urdffilepath} > {modelname}.urdf")

        # --> BOAT SPAWN AT GAZEBO
        model_namespace = "eboat"
        self.spawnURDFModel(model_namespace, modelname)

        # --> ROS PUBLISHERS CONFIGURATION
        boomAng_pub = rospy.Publisher(
            f"/{model_namespace}/control_interface/sail", Float32, queue_size=1)
        rudderAng_pub = rospy.Publisher(
            f"/{model_namespace}/control_interface/rudder", Float32, queue_size=1)
        propPwr_pub = rospy.Publisher(
            f"/{model_namespace}/control_interface/propulsion", Int16, queue_size=1)
        wind_pub = rospy.Publisher(
            f"/eboat/atmosferic_control/wind", Point, queue_size=1)

        # --> DATA MATRIX CONFIGURATION
        columns = ["X", "Y", "distance", "dirang", "surge", "apwindSpd", "apwindAng", "boomAng",
                   "rudderAng", "propPwr", "roll", "boomAct", "rudderAct", "propPwrAct"]
        df = pd.DataFrame(columns=columns)

        # --> SEARCH FOR WAYPOINT SDF FILE
        files = glob.glob(os.path.join(
            self.HOME, f"**/*wayPointMarker/model.sdf"), recursive=True)
        if files:
            sdffilepath = files[0]
        else:
            raise IOError(f"File wayPointMarker/model.sdf does not exist")

        rospy.Subscriber("/eboat/laser/scan", LaserScan,
                         self._laser_scan_callback)
        laser_scan = np.zeros(5, dtype=int)
        rospy.logdebug("Waiting for /scan to be READY...")
        while ((laser_scan is None) and (not rospy.is_shutdown())):
            try:
                laser_scan = rospy.wait_for_message(
                    "/eboat/laser/scan", LaserScan, timeout=1.0)
                rospy.logdebug("Current /eboat/laser/scan READY=>")
            except:
                rospy.logerr(
                    "Current /eboat/laser/scan not ready yet, retrying for getting laser_scan")

        if obstacles:
            obstacle_positions = self.create_static_obstacles()
            if obstacle_positions is None:
                obstacle_positions = []
        else:
            obstacle_positions = []

        self.spawn_star_waypoints()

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

        # ── Spawn dynamic bots (SDF static=true — detected by the laser) ───
        _bot_script = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "gazebo", "spawn_bots.py")
        _bot_proc = None
        if os.path.exists(_bot_script):
            _bot_proc = subprocess.Popen([sys.executable, _bot_script],
                                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            print(f"[ACO-v3] Dynamic bots started ({len(_BOTS_CFG_ACO)} bots — SDF static).")
            time.sleep(4.0)
        else:
            print(f"[ACO-v3] WARNING: spawn_bots.py not found.")

        # --> CONFIGURE WIND PARAMETERS
        # Wind matching HR-C training conditions: theta=180 → Point(-ws, 0, 0)
        # All 3 methods use the same physical wind vector for a fair comparison
        theta_wind = 180
        ws = wind_speed  # Wind speed in m/s
        wind_vector = Point()
        wind_vector.x = ws   # Tailwind +X: wind force pushes boat toward waypoint (same as A* no-motor test)
        wind_vector.y = 0.0
        wind_vector.z = 0.0
        wind_pub.publish(wind_vector)

        # --> CREATE LOCAL MAP
        local_map = LocalOccupancyGridMap(GRID_RESOLUTION, GRID_SIZE)

        # --> DEFINE STARTING POSITIONS ON THE GRID
        start_position = (GRID_SIZE // 2, GRID_SIZE // 2)
        goal_position = (
            self.waypoints[0][0] // GRID_RESOLUTION, self.waypoints[0][1] // GRID_RESOLUTION)

        # --> ADJUSTS IF START OR GOAL ARE OCCUPIED
        if local_map.occupancy_grid[start_position] != 0:
            start_position = find_safe_point(
                start_position, local_map.occupancy_grid)
        if local_map.occupancy_grid[goal_position] != 0:
            goal_position = find_safe_point(
                goal_position, local_map.occupancy_grid)

        # --> ADDS OBSTACLE BUFFER FOR SAFETY
        local_map.add_obstacle_buffer(
            OBSTACLE_BUFFER * GRID_RESOLUTION, start_position, goal_position)

        # --> PAUSE SIM DURING PLANNING (boat stays still while ACO computes)
        self.pauseSim(True)
        print("Simulation paused — computing ACO path...")

        # --> STEEL WHEEL FOR ROUTE PLANNING
        temporary_waypoints = ant_colony_optimization(
            start=start_position, goal=goal_position, local_map=local_map)
        if not temporary_waypoints:
            print(
                "❌ ERROR: ACO did not return a valid path! Creating a straight path as fallback.")
            temporary_waypoints = [start_position, goal_position]

        print("ACO path ready — resuming simulation.")
        self.pauseSim(False)

        # --> CREATE THE GRID WITH OBSTACLES
        grid_map = self.create_grid_map(
            width=600, height=600, obstacles=obstacle_positions)

        # --> SIMULATES NAVIGATION
        fig, ax = plt.subplots(figsize=(10, 8))
        ax.set_xlim(-10, 120)
        ax.set_ylim(-100, 100)

        # --> PLOT OBSTACLES
        for obs in obstacle_positions:
            ax.add_patch(plt.Rectangle(
                (obs[0] - 0.5, obs[1] - 0.5), 1.5, 1.5, color='blue', label="Obstacle", zorder=4))

          # --> CONFIGURE THE WIND DIRECTION
        fig, ax = plt.subplots(figsize=(10, 8))
        self.plot_wind_compass(ax, ws, theta_wind)
        plt.title(
            f"Wind Direction: {theta_wind} degrees, Wind Speed: {ws} m/s")

        # --> START THE MISSION

        if self._physics_properties().pause:
            self.pauseSim(False)

        states_and_actions = []
        navigation_path = []

        # Initialize the DataFrame at the beginning of the function
        columns = ["distance", "dirang", "surge", "apwindSpd", "apwindAng", "boomAng",
                   "rudderAng", "propPwr", "roll", "X", "Y", "boomAct", "rudderAct",
                   "propPwrAct"]
        df = pd.DataFrame(columns=columns)

        # List storing the trajectory data
        trajectory_data = []

        # Main waypoint loop
        real_trajectory = []
        for i, waypoint in enumerate(self.waypoints):
            model_pose.position.x = waypoint[0]
            model_pose.position.y = waypoint[1]
            self.setState("wayPointMarker", model_pose)

            print(f"Going to waypoint {i}/{len(self.waypoints)}: {waypoint}")

            if not temporary_waypoints:
                print("❌ ERROR: ACO did not return a valid path!")
                temporary_waypoints = [start_position, waypoint]

            # --> ADD TO CHART
            if temporary_waypoints:
                ax.plot(*zip(*temporary_waypoints), color="orange",
                        linestyle="dashed", label="ACO Path" if i == 0 else "")

             # Add current waypoint to DataFrame
            df = pd.concat([df, pd.DataFrame([[None, None, None, None, None,
                                               None, None, None, None,
                                               waypoint[0], waypoint[1], None, None, None]],
                                             columns=columns)], ignore_index=True)

            states_and_actions.append(
                [None, None, None, None, None, waypoint[0], waypoint[1], None, None, None])

            # ── Initialise collision tracking ──────────────────────────
            bot_collisions = 0; prev_bot_coll = False
            rospy.wait_for_service('/gazebo/get_model_state')
            _get_state_aco = rospy.ServiceProxy('/gazebo/get_model_state', GetModelState)

            # --> Navigation loop to the waypoint
            duration = 0
            mission = True
            while (mission & (duration < 90000)):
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
                actionROS = self.pidController(obs)

                # Store data for the CSV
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
                    'control_method': 'ACO_PID',
                    'bot_collision_step': 0,
                    'bot_collisions':     0,
                })

                boomAng_pub.publish(actionROS[0])
                rudderAng_pub.publish(actionROS[1])
                propPwr_pub.publish(actionROS[2])
                print(f"Observations: {obs[:5]}")
                print(f"              {dfo}")
                print(f"              {(dfo / 30.0) - 1}")
                print("----------------------------------------")
                print(
                    f"Action      : {actionROS[0]} | {actionROS[1]} | {actionROS[2]}")
                print("========================================")
                print(
                    f"Boom: {actionROS[0]} | Rudder: {actionROS[1]} | Propulsion: {actionROS[2]}")
                states_and_actions.append(list(obs) + actionROS)

                navigation_path.append((obs[0], obs[1]))

                # ── Bot collision — real Gazebo positions ───────────────
                bot_coll = False
                for cfg in _BOTS_CFG_ACO:
                    try:
                        gs_b = _get_state_aco(cfg['name'], "world")
                        bx_b, by_b = gs_b.pose.position.x, gs_b.pose.position.y
                        if abs(bx_b) < 1e-3 and abs(by_b) < 1e-3:
                            bx_b, by_b = cfg['x0'], cfg['y0']
                    except Exception:
                        bx_b, by_b = cfg['x0'], cfg['y0']
                    if _math.sqrt((current_position.x-bx_b)**2 +
                                  (current_position.y-by_b)**2) < BOT_COLL_DIST_ACO:
                        bot_coll = True; break
                if bot_coll and not prev_bot_coll:
                    bot_collisions += 1
                    print(f"  [ACO-v3] ✗✗✗ BOT COLLISION #{bot_collisions} step={duration} "
                          f"pos=({current_position.x:.1f},{current_position.y:.1f})")
                prev_bot_coll = bot_coll
                if trajectory_data:
                    trajectory_data[-1]['bot_collision_step'] = int(bot_coll)
                    trajectory_data[-1]['bot_collisions']     = bot_collisions

                # Termination: within 8 m of the goal OR crossed the finish line x≥97
                goal_reached = (obs[0] <= 8.0 or
                                (current_position.x >= 97.0 and
                                 abs(current_position.y - waypoint[1]) <= 12.0))
                if goal_reached:
                    mission = False
                    print(f"[ACO-v3] ✓ GOAL! dist={obs[0]:.2f}m steps={duration} "
                          f"bot_coll={bot_collisions}")
                else:
                    duration += 1

            df['X'] = pd.to_numeric(df['X'], errors='coerce')
            df['Y'] = pd.to_numeric(df['Y'], errors='coerce')

        # Remove null values ​​before calculating distances
        df = df.dropna(subset=['X', 'Y'])

        distances = np.sqrt(np.diff(df['X']) ** 2 + np.diff(df['Y']) ** 2)
        avg_speed = np.mean(distances) if len(distances) > 0 else 0

        # Ensure the results directory exists
        results_dir = os.path.join(os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")), "results", "aco_moving_vessels")
        if not os.path.exists(results_dir):
            os.makedirs(results_dir)

        if _bot_proc:
            _bot_proc.terminate()

        # ── Plot with bot collisions highlighted ──────────────────────────────
        trajectory_df_plot = pd.DataFrame(trajectory_data)
        fig, ax = plt.subplots(figsize=(14, 9))

        if real_trajectory:
            xs_r, ys_r = zip(*real_trajectory)
            ax.plot(xs_r, ys_r, color='#C62828', lw=2.0, zorder=4,
                    label="ACO+PID trajectory")
            ax.plot(xs_r[0],  ys_r[0],  'o', color='#C62828', ms=10, zorder=7, label="Start")
            ax.plot(xs_r[-1], ys_r[-1], 's', color='#C62828', ms=10, zorder=7, label="End")

        for i, obs_pos in enumerate(obstacle_positions):
            ax.add_patch(plt.Circle((obs_pos[0], obs_pos[1]), 0.8,
                                    color='#424242', alpha=0.9, zorder=5))
            ax.add_patch(plt.Circle((obs_pos[0], obs_pos[1]), 3.0,
                                    color='#424242', alpha=0.07, zorder=4))
        ax.scatter([], [], marker='o', s=80, color='#424242',
                   label=f"Static obstacle ({len(obstacle_positions)})")

        for i, wp in enumerate(self.waypoints):
            ax.scatter(wp[0], wp[1], s=400, color='gold', marker='*',
                       edgecolor='black', zorder=8,
                       label="Goal WP (100,0)" if i == 0 else "")

        if 'bot_collision_step' in trajectory_df_plot.columns:
            coll_rows = trajectory_df_plot[trajectory_df_plot['bot_collision_step'] == 1]
            if not coll_rows.empty:
                ax.scatter(coll_rows['x_position'], coll_rows['y_position'],
                           marker='X', s=250, color='red', edgecolor='darkred',
                           linewidths=2.0, zorder=9,
                           label=f"Bot collision ({bot_collisions} events)")
                seen = set(); cnt = 0
                for _, row in trajectory_df_plot.iterrows():
                    if row['bot_collision_step'] == 1:
                        key = (round(row['x_position'],0), round(row['y_position'],0))
                        if key not in seen:
                            seen.add(key); cnt += 1
                            ax.annotate(f"#{cnt}", (row['x_position'], row['y_position']),
                                        textcoords="offset points", xytext=(6,4),
                                        fontsize=8, color='darkred', fontweight='bold', zorder=10)

        dist_final = float(trajectory_df_plot['distance_to_waypoint'].iloc[-1]) if len(trajectory_df_plot) > 0 else 999.0
        result_str = (f"✓ GOAL ({dist_final:.1f}m)" if (dist_final<=8.0 or
                      (real_trajectory and real_trajectory[-1][0]>=97.0))
                      else f"✗ FAILED ({dist_final:.1f}m)")
        ax.set_xlabel("X [m]", fontsize=11); ax.set_ylabel("Y [m]", fontsize=11)
        ax.set_title(
            f"ACO+PID with Dynamic Bots — moving-vessel scenario\n"
            f"steps={duration}  bot_collisions={bot_collisions}  {result_str}  wind={wind_speed} kn",
            fontsize=11)
        ax.legend(fontsize=9, loc='upper left')
        ax.grid(True, alpha=0.3); ax.set_aspect('equal', adjustable='datalim')

        plot_filename = os.path.join(
            results_dir, f"trajectory_plot_ACO_bots_{wind_speed}knots.pdf")
        plt.savefig(plot_filename, bbox_inches='tight', dpi=150)
        plt.close()
        print(f"[ACO-v3] Plot saved: {plot_filename}")
        print(f"[ACO-v3] steps={duration} | bot_coll={bot_collisions} | {result_str}")

        wind_table = []

        # Assuming a constant wind speed for all waypoints
        wind_speeds = [3] * len(self.waypoints)
        # Assuming a constant wind direction for all waypoints
        wind_directions_at_waypoints = [180] * len(self.waypoints)
        for i, (wp, speed, angle) in enumerate(zip(self.waypoints, wind_speeds, wind_directions_at_waypoints)):
            if isinstance(angle, tuple):
                angle = angle[0]
            angle_rad = np.deg2rad(float(angle))
            wind_x = speed * np.cos(angle_rad)
            wind_y = speed * np.sin(angle_rad)
            ax.quiver(wp[0], wp[1], wind_x, wind_y, angles='xy', scale_units='xy', scale=3,
                      width=0.003, color='green', label='Wind Direction' if i == 0 else "")
            wind_table.append([i + 1, wp[0], wp[1], speed, angle])

        wind_df = pd.DataFrame(wind_table, columns=[
                               "Waypoint", "X Position", "Y Position", "Wind Speed", "Wind Direction (deg)"])

        pdf = FPDF()

        pdf.add_page()
        pdf.set_font("Arial", size=12)
        pdf.cell(
            200, 10, txt=f"Wind Direction and Waypoints Table ({ws} m/s)", ln=True, align='C')

        for i in range(len(wind_df)):
            row = wind_df.iloc[i]
            pdf.cell(
                200, 10, txt=f"Waypoint {row['Waypoint']}: X={row['X Position']:.2f}, Y={row['Y Position']:.2f}, Wind Speed={row['Wind Speed']}, Wind Direction={row['Wind Direction (deg)']}", ln=True)

        wind_table_filename = os.path.join(results_dir, f"wind_directions_table_{wind_speed}knots_ACO_PID.pdf")
        pdf.output(wind_table_filename)

        # Create a DataFrame with all trajectory data
        trajectory_df = pd.DataFrame(trajectory_data)

        # Save detailed data labelled ACO_PID
        csv_filename = os.path.join(
            results_dir, f"trajectory_data_wind_{wind_speed}knots_ang180_ACO_PID_obstacles.csv")
        trajectory_df.to_csv(csv_filename, index=False)
        print(f"\nDetailed trajectory data saved to: {csv_filename}")

        # Create the statistical summary
        summary_data = {
            'control_method': 'ACO_PID',  # Specific identifier
            'wind_speed': wind_speed,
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

        # Save the summary labelled ACO_PID
        summary_filename = os.path.join(
            results_dir, f"summary_wind_{wind_speed}knots_ang180_ACO_PID.csv")
        summary_df = pd.DataFrame([summary_data])
        summary_df.to_csv(summary_filename, index=False)
        print(f"Statistical summary saved to: {summary_filename}")

        # Generate additional plots
        plt.figure(figsize=(15, 10))
        plt.subplot(2, 2, 1)
        plt.plot(trajectory_df['timestamp'] - trajectory_df['timestamp'].iloc[0],
                 trajectory_df['surge_velocity'])
        plt.title('Velocity vs Time')
        plt.xlabel('Time (s)')
        plt.ylabel('Velocity (m/s)')

        plt.subplot(2, 2, 2)
        plt.plot(trajectory_df['timestamp'] - trajectory_df['timestamp'].iloc[0],
                 trajectory_df['obstacle_distance'])
        plt.title('Obstacle Distance vs Time')
        plt.xlabel('Time (s)')
        plt.ylabel('Distance (m)')

        plt.subplot(2, 2, 3)
        plt.plot(trajectory_df['timestamp'] - trajectory_df['timestamp'].iloc[0],
                 trajectory_df['boom_angle'], label='Boom')
        plt.plot(trajectory_df['timestamp'] - trajectory_df['timestamp'].iloc[0],
                 trajectory_df['rudder_angle'], label='Rudder')
        plt.title('Control Angles vs Time')
        plt.xlabel('Time (s)')
        plt.ylabel('Angle (degrees)')
        plt.legend()

        plt.subplot(2, 2, 4)
        plt.plot(trajectory_df['x_position'], trajectory_df['y_position'])
        plt.scatter(trajectory_df['waypoint_x'], trajectory_df['waypoint_y'],
                    color='red', label='Waypoints')
        plt.title('Complete Trajectory')
        plt.xlabel('X (m)')
        plt.ylabel('Y (m)')
        plt.legend()

        plt.tight_layout()
        analysis_plot_filename = os.path.join(results_dir, f"analysis_plots_{wind_speed}knots_ACO_PID.pdf")
        plt.savefig(analysis_plot_filename)
        plt.close()

        print(f"Analysis plots saved to: {analysis_plot_filename}")

        return trajectory_df

    def humanPolicy(self,
                    envid="Eboat92-v0",
                    numofsteps=120,
                    ):
        if self._roslaunch is None:
            print(
                "Gazebo simulation was not started by the user.\nStarting simulation with empy ocean world.")
            self.launchGazeboSimulation(
                os.path.expanduser("~/yara_ws/src/Yara_OVE/eboat_gazebo/launch/empty_ocean.launch"))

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
                action[0] = (np.float32(input_action[0]) / 45.0) - 1
                action[1] = np.float32(input_action[1]) / 60.0
            obs, reward, done, trunc, _ = env.step(action)
            robs = self.rescaleObs2(obs, env.DMAX)
            cumu += reward
            print("Action                  : [{:6.3f}, {:6.3f}]".format(
                (action[0] + 1.0) * 45.0, action[1] * 60.0))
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
            print("Number of steps         : {:d}".format(step + 1))
            print("============================================")

            if (done | trunc | (step >= numofsteps)):
                break
            else:
                step += 1

    def pidController(self, obs):
        abs_wind = abs(obs[4])

        # Adjust the motor power based on the wind direction
        if (abs_wind > 150 and abs_wind < 180):
            epwr = 5  # Motor forward at maximum power against the wind
        else:
            epwr = 0

        # PID configuration for the rudder
        pid_rudder = PID(0.7, -0.02, 0.1)  # Tuned for greater stability
        pid_rudder.output_limits = (-60, 60)

        bang = abs((abs_wind / 2) - 90.0)
        rang = pid_rudder(obs[1])

        # Collision-avoidance logic
        min_distance = np.min(self.laser_scan)

        if min_distance < 15.5:  # Increased limit to detect obstacles earlier
            epwr = 1  # Stronger reverse motor
            rang = 60 if min_distance < 1 else 30  # More aggressive turning angle
            bang = 0  # Sheet the sail in to reduce the wind impact
        elif min_distance < 12:
            epwr = -2  # Motor reverso moderado
            rang = 45  # Virada acentuada
            bang = 30  # Smaller sail adjustment to keep control

        # If a passage is detected
        if self.passage_detected:
            if np.min(self.laser_scan) < 1.5:
                epwr = -1  # Motor reverso leve
            else:
                epwr = 2  # Motor forward to cross the passage

        # When approaching the waypoint, ensure forward motion
        if obs[0] < 10 and epwr < 0:
            epwr = 1  # Force the motor forward

        return [bang, rang, epwr]

    def _laser_scan_callback(self, data):
        laser_ranges = np.asarray(data.ranges)
        laser_ranges[laser_ranges == np.inf] = data.range_max

        # Split the 720 samples into more segments for finer granularity
        num_segments = 10
        segment_size = len(laser_ranges) // num_segments
        self.laser_scan = np.array([np.min(
            laser_ranges[i * segment_size:(i + 1) * segment_size]) for i in range(num_segments)])

        # Identify local minima
        minima_indices = (laser_ranges[1:] - laser_ranges[:-1]).tolist()
        local_minima = []
        for i in range(1, len(minima_indices) - 1):
            if minima_indices[i-1] > 0 and minima_indices[i+1] < 0:
                local_minima.append(i)

        # Determine whether there is a passage wider than 1 metre
        self.passage_detected = False
        for i in range(len(local_minima) - 1):
            if laser_ranges[local_minima[i+1]] - laser_ranges[local_minima[i]] > 1:
                self.passage_detected = True
                self.passage_direction = (
                    local_minima[i] + local_minima[i+1]) / 2
                break

    def ant_colony_optimization(self, start, goal, local_map):
        """Implementation of the Ant Colony Optimization (ACO) algorithm."""
        distance_cache = DistanceCache(local_map.grid_size)
        best_path = None
        best_length = float('inf')

        for iteration in range(MAX_ITERATIONS):
            paths = []
            for ant in range(NUM_ANTS):
                current = start
                path = [current]
                visited = set([current])

                while current != goal:
                    neighbors = get_neighbors(
                        current, local_map.occupancy_grid, safety=True)
                    if not neighbors:
                        neighbors = get_neighbors(
                            current, local_map.occupancy_grid, safety=False)
                    if not neighbors:
                        break

                    probabilities = calculate_probabilities(
                        current, neighbors, local_map.pheromones, goal, local_map.occupancy_grid, distance_cache)
                    current = random.choices(
                        neighbors, weights=probabilities)[0]
                    path.append(current)
                    visited.add(current)

                if path[-1] == goal:
                    paths.append(path)

            # Update pheromones
            self.update_pheromones(paths, local_map.pheromones)

            # Update the best path
            for path in paths:
                if path[-1] == goal and len(path) < best_length:
                    best_length = len(path)
                    best_path = path
                    print(
                        f"New best path found at iteration {iteration + 1} with length {best_length}")

        # If none is found, return a straight line
        return best_path if best_path else [start, goal]

    def avoid_obstacles(self, start, goal, obstacles):
        path = self.A_star(start, goal, obstacles)
        if not path:
            print("No path found by A* algorithm.")
            return

        for waypoint in path:
            self.pauseSim(True)
            model_pose = Pose()
            model_pose.position.x = waypoint[0]
            model_pose.position.y = waypoint[1]
            self.setState("wayPointMarker", model_pose)
            time.sleep(2)
            self.pauseSim(False)
            duration = 0
            mission = True
            while mission and duration < 90000:
                obsData = None
                while obsData is None:
                    try:
                        obsData = rospy.wait_for_message(
                            f"/eboat/mission_control/observations", Float32MultiArray, timeout=20).data
                        obs = np.array(obsData)
                    except:
                        pass
                dfo = self.laser_scan

                actionROS = self.pidController(obs)

                self.boomAng_pub.publish(actionROS[0])
                self.rudderAng_pub.publish(actionROS[1])
                self.propPwr_pub.publish(actionROS[2])
                print(f"Observations: {obs[:5]}")
                print(f"              {dfo}")
                print(f"              {(dfo / 30.0) - 1}")
                print("----------------------------------------")
                print(
                    f"Action      : {actionROS[0]} | {actionROS[1]} | {actionROS[2]}")
                print("========================================")
                print(
                    f"Boom: {actionROS[0]} | Rudder: {actionROS[1]} | Propulsion: {actionROS[2]}")
                self.states_and_actions.append(list(obs) + actionROS)

                if obs[0] <= 5:
                    mission = False
                    print(f"D = {obs[0]} / {duration}")
                else:
                    duration += 1
                    time.sleep(0.5)

                if min(dfo) < 1:
                    path = self.A_star((obs[0], obs[1]), goal, obstacles)
                    if not path:
                        break

            return path

    def close(self):
        if self._roslaunch and self._roslaunch.pid:
            ppid = self._roslaunch.pid
            print(
                f"\n\n===================\nProcess id: {ppid}\n===================\n")
            try:
                os.killpg(os.getpgid(ppid), signal.SIGTERM)
            except ProcessLookupError:
                print("Process already terminated.")
            except Exception as e:
                print(f"Error while terminating process: {e}")
            print("\n\n\nCLOSE FUNCTION\n\n")


def main(argv):
    agent = esailor()
    agent.testModel2(baseDistance=100.0, wind_speed=4.63, wind_angle=180, obstacles=True)
    print("[ACO-v3] Finished.")
    agent.close()


if __name__ == "__main__":
    main(sys.argv[1:])
