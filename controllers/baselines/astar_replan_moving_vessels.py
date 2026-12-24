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

# Add parent dir so esailor_gym is found when running from the repository root
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")))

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
import math

# ── Dynamic bots — same configuration as race.py ───────────────────────────
# 'name' must match the names in spawn_bots.py (bot_1 .. bot_6)
_BOTS_CFG = [
    dict(name="bot_1", x0=85.0, y0= 20.0, vx= 0.0,   vy=-0.6),
    dict(name="bot_2", x0=60.0, y0=-45.0, vx= 0.0,   vy= 0.6),
    dict(name="bot_3", x0=80.0, y0= 35.0, vx= 0.144, vy=-0.479),
    dict(name="bot_4", x0=40.0, y0=  0.0, vx= 0.5,   vy= 0.0,  amp=0.6, period=8.0),
    dict(name="bot_5", x0=55.0, y0= 15.0, vx= 0.479, vy=-0.144, amp=0.5, period=7.0),
    dict(name="bot_6", x0=70.0, y0=-12.0, vx= 0.490, vy= 0.098, amp=0.6, period=8.0),
]
# Collision threshold: the bot is a 4×1.8 m box, the eboat ~4×1.5 m.
# Centre-to-centre contact can occur at ~3.5 m (2 m bot half + 1.5 m eboat half).
BOT_COLL_DIST = 3.5

def _bot_pos(cfg, t):
    vx, vy = cfg['vx'], cfg['vy']
    px = cfg['x0'] + vx * t
    py = cfg['y0'] + vy * t
    if 'amp' in cfg:
        speed = math.sqrt(vx**2 + vy**2) or 1e-6
        pvx = -vy / speed; pvy = vx / speed
        osc = cfg['amp'] * cfg['period'] / (2*math.pi) * \
              (1 - math.cos(2*math.pi*t/cfg['period']))
        px += pvx * osc; py += pvy * osc
    if not (-20 < px < 120 and -60 < py < 60):
        px, py = cfg['x0'], cfg['y0']
    return px, py

def _inject_bot_laser(laser_10, bx, by, yaw_deg, t_now):
    """Inject bot positions into the 10 laser segments for reactive evasion."""
    ls = laser_10.copy()
    for cfg in _BOTS_CFG:
        bot_x, bot_y = _bot_pos(cfg, t_now)
        dist = math.sqrt((bot_x-bx)**2 + (bot_y-by)**2)
        if dist < 40.0:
            world_ang = math.degrees(math.atan2(bot_y-by, bot_x-bx))
            rel_ang   = ((world_ang - yaw_deg) + 180) % 360 - 180
            if -90.0 <= rel_ang <= 90.0:
                seg = max(0, min(9, int((rel_ang + 90.0) / 18.0)))
                ls[seg] = min(ls[seg], dist)
    return ls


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
        self.laser_scan = np.zeros(10, dtype=float)
        self.states_and_actions = []
        self.passage_detected = False   # used in pidController(reactive=True)
        self._laser_raw = np.full(720, 40.0)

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
                os.path.expanduser("~/yara_ws/src/eboat_gazebo/launch/empty_ocean.launch"))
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
            rospy.wait_for_service('/gazebo/delete_model')
            delete_model_service = rospy.ServiceProxy(
                '/gazebo/delete_model', DeleteModel)
            delete_model_service(model_name)
            print(f"Model {model_name} deleted successfully.")
        except rospy.ServiceException as e:
            print(f"Failed to delete model {model_name}. Error: {e}")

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
        self.boomAng_pub = rospy.Publisher(
            f"/{model_namespace}/control_interface/sail", Float32, queue_size=1)
        self.rudderAng_pub = rospy.Publisher(
            f"/{model_namespace}/control_interface/rudder", Float32, queue_size=1)
        self.propPwr_pub = rospy.Publisher(
            f"/{model_namespace}/control_interface/propulsion", Int16, queue_size=1)
        self.wind_pub = rospy.Publisher(
            f"/eboat/atmosferic_control/wind", Point, queue_size=1)

        # List storing the trajectory data
        trajectory_data = []
        real_trajectory = []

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

        # --> CONFIGURE WIND PARAMETERS
        # Wind matching HR-C training conditions: theta=180 → Point(-ws, 0, 0)
        # All 3 methods use the same physical wind vector for a fair comparison
        theta_wind = 180
        ws = wind_speed  # Wind speed in m/s
        wind_vector = Point()
        wind_vector.x = ws   # Tailwind no-motor: wind force in +X pushes boat toward waypoint
        wind_vector.y = 0.0
        wind_vector.z = 0.0
        self.wind_pub.publish(wind_vector)

        if self._physics_properties().pause:
            self.pauseSim(False)

        # **PROACTIVE A* PATH PLANNING** - Plan the entire route before starting navigation
        print("Planning A* path from start (0,0) to goal (100,0)...")
        start_pos = (0, 0)
        goal_pos = (100, 0)
        
        # Convert obstacles to integer grid points for A* with safety buffer
        grid_obstacles = set()
        for ox, oy in obstacle_positions:
            # Add buffer zone (radius 3m) around obstacle to account for boat size
            for dx in range(-3, 4):
                for dy in range(-3, 4):
                    grid_obstacles.add((int(ox) + dx, int(oy) + dy))
        
        # Initialize trajectory data collection
        trajectory_data = []
        
        # Call A* to navigate to the goal
        real_trajectory, trajectory_data = self.avoid_obstacles(start_pos, goal_pos, grid_obstacles, wind_speed=wind_speed, wind_angle=theta_wind)
        
        print("A* navigation completed. Simulation finished.")
        
        # Convert trajectory data to DataFrame
        trajectory_df = pd.DataFrame(trajectory_data)
        
        # Generate plot and save data
        if len(trajectory_df) > 0:
            # Ensure the results directory exists
            results_dir = os.path.join(os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")), "results", "astar_replan_moving_vessels")
            if not os.path.exists(results_dir):
                os.makedirs(results_dir)

            # Save detailed data
            csv_filename = os.path.join(results_dir, f"trajectory_data_wind_{wind_speed}knots_ang180_Astar_PID.csv")
            trajectory_df.to_csv(csv_filename, index=False)
            print(f"\nDetailed trajectory data saved to: {csv_filename}")

            # Plot the final trajectory (matching the reference code style)
            fig, ax = plt.subplots(figsize=(10, 8))
            ax.set_xlim(0, 100)
            ax.set_ylim(-100, 100)

            # Plot actual boat trajectory in red as a solid line
            ax.plot(*zip(*real_trajectory), color='red',
                    label="Boat Trajectory (A* + PID)", zorder=5)

            # Plot obstacles (using rectangles like official code)
            for i, obs_pos in enumerate(obstacle_positions):
                ax.add_patch(plt.Rectangle((obs_pos[0] - 0.5, obs_pos[1] - 0.5), 1.5,
                                           1.5, color='blue', label="Obstacle" if i == 0 else "", zorder=4))

            ax.legend(loc='lower right')
            ax.grid(True)

            ax.set_xlabel("X Position")
            ax.set_ylabel("Y Position")
            ax.set_title(
                f"Boat Trajectory with A* + PID Control (Wind Speed: {wind_speed} knots)")

            # Save the plot
            plot_filename = os.path.join(
                results_dir, f"trajectory_plot_{wind_speed}knots_Astar_PID.pdf")
            plt.savefig(plot_filename)
            plt.close()

            print(f"Trajectory plot saved to: {plot_filename}")
        
        return trajectory_df

        # OLD CODE BELOW (unreachable now - A* handles everything)
        # Main waypoint loop
        for i, waypoint in enumerate(self.waypoints):
            model_pose.position.x = waypoint[0]
            model_pose.position.y = waypoint[1]
            self.pauseSim(True)
            self.setState("wayPointMarker", model_pose)
            time.sleep(5)
            self.pauseSim(False)

            print(f"Going to waypoint {i}/{len(self.waypoints)}: {waypoint}")

            # Navigation loop to the waypoint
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
                
                # Check for obstacles and switch to A* if needed
                if np.min(dfo) < 15.5:  # Using same threshold as pidController
                    print(f"Obstacle detected at {np.min(dfo)}m. Switching to A*...")
                    start_pos = (int(current_position.x), int(current_position.y))
                    goal_pos = (int(waypoint[0]), int(waypoint[1]))
                    
                    # Convert obstacles to integer grid points for A* with safety buffer
                    grid_obstacles = set()
                    for ox, oy in obstacle_positions:
                        # Add buffer zone (radius 3m) around obstacle to account for boat size
                        for dx in range(-3, 4):
                            for dy in range(-3, 4):
                                grid_obstacles.add((int(ox) + dx, int(oy) + dy))
                        
                    self.avoid_obstacles(start_pos, goal_pos, grid_obstacles)
                    # After avoiding, we might be at the goal or close to it
                    # Continue the loop to verify or move to next waypoint
                
                actionROS = self.pidController(obs)

                # Store data for the CSV, labelled A* + PID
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
                    'control_method': 'A*_PID'
                })

                self.boomAng_pub.publish(actionROS[0])
                self.rudderAng_pub.publish(actionROS[1])
                self.propPwr_pub.publish(Int16(0))  # NO MOTOR + OPEN SAIL + OBSTACLES

                print(f"Observations: {obs[:5]}")
                print(f"              {dfo}")
                print(f"              {(dfo / 30.0) - 1}")
                print("----------------------------------------")
                print(
                    f"Action      : {actionROS[0]} | {actionROS[1]} | {actionROS[2]}")
                print("========================================")
                print(
                    f"Boom: {actionROS[0]} | Rudder: {actionROS[1]} | Propulsion: {actionROS[2]}")

                if (obs[0] <= 5):
                    mission = False
                    print(f"D = {obs[0]} / {duration}")
                else:
                    duration += 1

        # Create a DataFrame with all trajectory data
        trajectory_df = pd.DataFrame(trajectory_data)

        # Ensure the results directory exists
        results_dir = os.path.join(os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")), "results", "astar_replan_moving_vessels")
        if not os.path.exists(results_dir):
            os.makedirs(results_dir)

        # Save detailed data labelled A* + PID
        csv_filename = os.path.join(
            results_dir, f"trajectory_data_wind_{ws}knots_ang180_Astar_PID_nomotor_obstacles.csv")
        trajectory_df.to_csv(csv_filename, index=False)
        print(f"\nDetailed trajectory data saved to: {csv_filename}")

        # Create the statistical summary
        summary_data = {
            'control_method': 'A*_PID',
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

        # Save the summary labelled A* + PID
        summary_df = pd.DataFrame([summary_data])
        summary_filename = os.path.join(
            results_dir, f"summary_wind_{ws}knots_ang180_Astar_PID.csv")
        summary_df.to_csv(summary_filename, index=False)
        print(f"Statistical summary saved to: {summary_filename}")

        # Plot the final trajectory
        fig, ax = plt.subplots(figsize=(10, 8))
        ax.set_xlim(0, 100)
        ax.set_ylim(-100, 100)

        # Plot actual boat trajectory in red as a solid line
        ax.plot(*zip(*real_trajectory), color='red',
                label="Boat Trajectory (A* + PID)", zorder=5)

        # Plot obstacles
        for i, obs_pos in enumerate(obstacle_positions):
            ax.add_patch(plt.Rectangle((obs_pos[0] - 0.5, obs_pos[1] - 0.5), 1.5,
                                       1.5, color='blue', label="Obstacle" if i == 0 else "", zorder=4))

        ax.legend(loc='lower right')
        ax.grid(True)

        ax.set_xlabel("X Position")
        ax.set_ylabel("Y Position")
        ax.set_title(
            f"Boat Trajectory with A* + PID Control (Wind Speed: {ws} knots)")

        # Save the plot
        plot_filename = os.path.join(
            results_dir, f"trajectory_plot_{ws}knots_ang180_Astar_PID.pdf")
        plt.savefig(plot_filename)
        plt.close()

        print(f"Trajectory plot saved to: {plot_filename}")

        return trajectory_df

    def rescaleObs2(self, observations, DMAX):
        lobs = len(observations)
        if lobs > 9:
            lobs -= 2
        robs = np.zeros(lobs, dtype=np.float32)
        robs[0] = (observations[0] + 1) * 0.5 * DMAX
        robs[1] = observations[1] * 180.0
        robs[2] = observations[2] * 10
        robs[3] = (observations[3] + 1) * 15.0
        robs[4] = observations[4] * 180.0
        robs[5] = (observations[5] + 1) * 45.0
        robs[6] = observations[6] * 60.0
        robs[7] = observations[7] * 5.0
        robs[8] = observations[8] * 180.0

        return robs

    def humanPolicy(self,
                    envid="Eboat92-v0",
                    numofsteps=120,
                    ):
        if self._roslaunch is None:
            print(
                "Gazebo simulation was not started by the user.\nStarting simulation with empy ocean world.")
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

    def pidController(self, obs, reactive=True):
        abs_wind = abs(obs[4])

        # Adjust the motor power based on the wind direction
        if (abs_wind > 150 and abs_wind < 180):
            epwr = 5  # Motor forward at maximum power against the wind
        else:
            epwr = 0

        # PID configuration for the rudder
        pid_rudder = PID(0.7, -0.02, 0.1)  # Tuned for greater stability
        pid_rudder.output_limits = (-60, 60)

        bang = 90.0  # NO MOTOR: boom fully open for downwind sailing
        rang = pid_rudder(obs[1])

        if reactive:
            # Collision-avoidance logic (reactive mode only)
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
        else:
            # A* mode: constant propulsion to follow the planned path
            epwr = 3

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

    def A_star(self, start, goal, obstacles):
        def heuristic(a, b):
            return np.linalg.norm(np.array(a) - np.array(b))

        def is_obstacle_or_out_of_bounds(cell):
            x, y = cell
            return cell in obstacles or x < -300 or x > 300 or y < -300 or y > 300

        obstacle_cost = 20  # Increased cost to avoid obstacles

        open_set = []
        open_set.append(tuple(start))
        came_from = {}
        g_score = {tuple(start): 0}
        f_score = {tuple(start): heuristic(start, goal)}

        while open_set:
            current = min(open_set, key=lambda x: f_score[x])
            if current == tuple(goal):
                path = []
                while current in came_from:
                    path.append(current)
                    current = came_from[current]
                return path[::-1]

            open_set.remove(current)
            for dx, dy in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
                neighbor = (current[0] + dx, current[1] + dy)
                if is_obstacle_or_out_of_bounds(neighbor):
                    continue

                extra_cost = 0
                for ox, oy in obstacles:
                    if abs(neighbor[0] - ox) <= 1 and abs(neighbor[1] - oy) <= 1:
                        extra_cost = obstacle_cost
                        break

                tentative_g_score = g_score[current] + \
                    heuristic(current, neighbor) + extra_cost
                if neighbor not in g_score or tentative_g_score < g_score[neighbor]:
                    came_from[neighbor] = current
                    g_score[neighbor] = tentative_g_score
                    f_score[neighbor] = g_score[neighbor] + \
                        heuristic(neighbor, goal)
                    if neighbor not in open_set:
                        open_set.append(neighbor)

        return []

    def avoid_obstacles(self, start, goal, obstacles, wind_speed=3, wind_angle=180):
        path = self.A_star(start, goal, obstacles)
        if not path:
            print("No path found by A* algorithm.")
            return [], []

        print(f"A* Path: {len(path)} waypoints")
        print(f"Path: {path[:10]}...")  # Show first 10 waypoints
        
        # **LINE-OF-SIGHT (LOS) GUIDANCE** - Literature-based approach
        # Instead of targeting discrete waypoints, use a lookahead point on the path
        lookahead_distance = 15.0  # meters - recommended by literature for smooth following
        
        path_index = 0
        mission = True
        duration = 0
        max_duration = 90000
        
        # Collect trajectory data
        real_trajectory = []
        trajectory_data = []
        
        while mission and duration < max_duration and path_index < len(path):
            # Get current boat position
            try:
                obsData = rospy.wait_for_message(
                    f"/eboat/mission_control/observations", Float32MultiArray, timeout=20).data
                obs = np.array(obsData)
            except:
                continue
                
            current_position = self.get_boat_position()
            boat_x, boat_y = current_position.x, current_position.y
            real_trajectory.append((boat_x, boat_y))
            
            # Find lookahead point on path
            lookahead_point = None
            for i in range(path_index, len(path)):
                px, py = path[i]
                dist_to_point = np.sqrt((px - boat_x)**2 + (py - boat_y)**2)
                
                if dist_to_point >= lookahead_distance:
                    lookahead_point = (px, py)
                    path_index = i
                    break
            
            # If no lookahead point found, target the goal
            if lookahead_point is None:
                lookahead_point = path[-1]
                path_index = len(path) - 1
            
            # Update waypoint marker to lookahead point (for visualization)
            model_pose = Pose()
            model_pose.position.x = lookahead_point[0]
            model_pose.position.y = lookahead_point[1]
            self.setState("wayPointMarker", model_pose)
            
            # Use PID to navigate towards lookahead point (non-reactive mode)
            actionROS = self.pidController(obs, reactive=False)
            
            self.boomAng_pub.publish(actionROS[0])
            self.rudderAng_pub.publish(actionROS[1])
            self.propPwr_pub.publish(Int16(0))  # NO MOTOR + OPEN SAIL + OBSTACLES

            # Collect trajectory data
            trajectory_data.append({
                'timestamp': time.time(),
                'x_position': boat_x,
                'y_position': boat_y,
                'distance_to_waypoint': obs[0],
                'trajectory_angle': obs[1],
                'surge_velocity': obs[2],
                'apparent_wind_speed': obs[3],
                'apparent_wind_angle': obs[4],
                'boom_angle': actionROS[0],
                'rudder_angle': actionROS[1],
                'propulsion_power': actionROS[2],
                'waypoint_x': lookahead_point[0],
                'waypoint_y': lookahead_point[1],
                'wind_speed': wind_speed,
                'wind_angle': wind_angle,
                'obstacle_distance': min(self.laser_scan) if len(self.laser_scan) > 0 else None,
                'control_method': 'A*_PID'
            })
            
            # Check if we've reached the goal
            dist_to_goal = np.sqrt((path[-1][0] - boat_x)**2 + (path[-1][1] - boat_y)**2)
            if dist_to_goal <= 5.0:
                mission = False
                print(f"Goal reached! Distance: {dist_to_goal:.2f}m")
            
            duration += 1
            
            if duration % 10 == 0:  # Print every 10 iterations
                print(f"LOS: boat=({boat_x:.1f},{boat_y:.1f}), lookahead=({lookahead_point[0]},{lookahead_point[1]}), dist_to_goal={dist_to_goal:.1f}m")
        
        print(f"A* navigation completed. Duration: {duration}")
        return real_trajectory, trajectory_data

    def testModel2_rp(self, baseDistance=100.0, wind_speed=4.63, obstacles=True, wind_angle=180):
        """A* with Replanning (A*(RP)+PID) — baseline test.

        Difference vs testModel2 (A*+PID):
          - Keeps a 'dynamic map' that grows during navigation.
          - At each step, the laser is converted into obstacle positions.
          - If an obstacle is detected that was NOT in the original map,
            it is added to the dynamic map and a REPLAN is triggered
            immediately, generating a new path via A*.
          - Reactive evasion (pidController reactive=True) serves as fallback
            for imminent collisions (<15 m).
        """
        if self._roslaunch is None:
            self.launchGazeboSimulation()

        rospy.wait_for_service('/gazebo/get_physics_properties')

        modelname = "eboat4"
        files = glob.glob(os.path.join(self.HOME, f"**/*{modelname}.urdf.xacro"), recursive=True)
        if files:
            urdffilepath = files[0]
        else:
            raise IOError(f"File {modelname}.urdf.xacro does not exist")

        os.system(f"xacro {urdffilepath} > {modelname}.urdf")

        model_namespace = "eboat"
        self.spawnURDFModel(model_namespace, modelname)

        self.boomAng_pub  = rospy.Publisher(f"/{model_namespace}/control_interface/sail",       Float32, queue_size=1)
        self.rudderAng_pub = rospy.Publisher(f"/{model_namespace}/control_interface/rudder",     Float32, queue_size=1)
        self.propPwr_pub   = rospy.Publisher(f"/{model_namespace}/control_interface/propulsion", Int16,   queue_size=1)
        self.wind_pub      = rospy.Publisher(f"/eboat/atmosferic_control/wind", Point, queue_size=1)

        rospy.Subscriber("/eboat/laser/scan", LaserScan, self._laser_scan_callback)
        laser_scan = np.zeros(5, dtype=int)
        while laser_scan is None and not rospy.is_shutdown():
            try:
                laser_scan = rospy.wait_for_message("/eboat/laser/scan", LaserScan, timeout=1.0)
            except:
                pass

        if obstacles:
            obstacle_positions = self.create_static_obstacles()
        else:
            obstacle_positions = []

        self.spawn_star_waypoints()

        # Wind same as testModel2
        wind_vector = Point()
        wind_vector.x = wind_speed
        wind_vector.y = 0.0
        wind_vector.z = 0.0
        self.wind_pub.publish(wind_vector)

        if self._physics_properties().pause:
            self.pauseSim(False)

        # ── Set up the initial map (same as testModel2) ──────────────────────────
        start_pos = (0, 0)
        goal_pos  = (100, 0)

        known_obstacles = set()
        for ox, oy in obstacle_positions:
            for dx in range(-3, 4):
                for dy in range(-3, 4):
                    known_obstacles.add((int(ox) + dx, int(oy) + dy))

        # Dynamic map: accumulates obstacles discovered at runtime
        dynamic_obstacles = set()

        REPLAN_DIST    = 18.0   # detect a new obstacle at this distance
        REPLAN_COOLDOWN = 5     # minimum steps between replans
        LASER_RAYS     = 720    # eboat laser rays
        FRONT_SLICE    = slice(LASER_RAYS // 4, 3 * LASER_RAYS // 4)  # ±90° frontal

        # ── Spawn the movable lookahead marker (same as testModel2) ─────────────
        files = glob.glob(os.path.join(self.HOME, "**/*wayPointMarker/model.sdf"), recursive=True)
        if not files:
            raise IOError("File wayPointMarker/model.sdf does not exist")
        sdffilepath = files[0]
        lh_pose = Pose()
        lh_pose.position.x = 0.0
        lh_pose.position.y = 0.0
        self.spawnSDFModel("wayPointMarker", sdffilepath, lh_pose)
        time.sleep(3)

        # Plano inicial
        all_obs = known_obstacles | dynamic_obstacles
        grid_obstacles = {(int(ox), int(oy)) for ox, oy in all_obs}
        path = self.A_star(start_pos, goal_pos, grid_obstacles)
        print(f"[A*(RP)] Plano inicial: {len(path)} waypoints")

        real_trajectory = []
        trajectory_data = []
        path_index      = 0
        lookahead_dist  = 15.0
        duration        = 0
        last_replan     = -99
        total_replans   = 0
        mission         = True
        model_pose      = Pose()

        while mission and duration < 90000:
            # ── Observation ────────────────────────────────────────────────────
            try:
                obsData = rospy.wait_for_message(
                    f"/{model_namespace}/mission_control/observations",
                    Float32MultiArray, timeout=20).data
                obs = np.array(obsData)
            except:
                continue

            current_position = self.get_boat_position()
            boat_x, boat_y   = current_position.x, current_position.y
            real_trajectory.append((boat_x, boat_y))
            laser_now = np.array(self.laser_scan, dtype=float)

            # ── Detect new obstacles with the laser (front sector) ──────────
            if len(laser_now) >= LASER_RAYS:
                front = laser_now[FRONT_SLICE]
            else:
                front = laser_now
            new_found = False
            min_front = float(front.min()) if len(front) > 0 else 40.0

            # Only consider laser readings between 4 m (avoids the own hull) and REPLAN_DIST
            MIN_OBS_LASER = 4.0
            if MIN_OBS_LASER < min_front < REPLAN_DIST and (duration - last_replan) >= REPLAN_COOLDOWN:
                rel_idx   = int(np.argmin(front))
                dist_obs  = float(front[rel_idx])
                heading   = np.arctan2(goal_pos[1] - boat_y, goal_pos[0] - boat_x) \
                            - np.deg2rad(float(obs[1]))
                angle_ray = heading + np.deg2rad((rel_idx / max(len(front), 1) - 0.5) * 180.0)
                ox_est = int(round(boat_x + dist_obs * np.cos(angle_ray)))
                oy_est = int(round(boat_y + dist_obs * np.sin(angle_ray)))

                # Ignore if the estimated obstacle is close to the boat (<5 m) — own hull
                dist_self = np.sqrt((ox_est - boat_x)**2 + (oy_est - boat_y)**2)
                is_known  = any(abs(ox_est - kx) <= 3 and abs(oy_est - ky) <= 3
                                for kx, ky in obstacle_positions)
                already   = (ox_est, oy_est) in dynamic_obstacles

                if dist_self > 5.0 and not is_known and not already:
                    for ddx in range(-3, 4):
                        for ddy in range(-3, 4):
                            dynamic_obstacles.add((ox_est + ddx, oy_est + ddy))
                    all_obs_now  = known_obstacles | dynamic_obstacles
                    new_path = self.A_star(
                        (int(boat_x), int(boat_y)), goal_pos,
                        {(int(ox), int(oy)) for ox, oy in all_obs_now}
                    )
                    last_replan = duration
                    if new_path:          # only replace if A* found a path
                        path = new_path
                        path_index = 0
                        total_replans += 1
                        new_found = True
                        print(f"[A*(RP)] New obstacle! Replan #{total_replans} "
                              f"step={duration} @ ({ox_est},{oy_est}) → {len(path)} wps")
                    else:
                        # A* found no path — ignore the suspect obstacle
                        dynamic_obstacles -= {(ox_est+ddx, oy_est+ddy)
                                              for ddx in range(-3,4) for ddy in range(-3,4)}

            # ── Pure-pursuit: lookahead point ─────────────────────────────────
            lookahead_point = None
            for i in range(path_index, len(path)):
                px_path, py_path = path[i]
                if np.sqrt((px_path - boat_x)**2 + (py_path - boat_y)**2) >= lookahead_dist:
                    lookahead_point = (px_path, py_path)
                    path_index = i
                    break
            if lookahead_point is None:
                lookahead_point = path[-1] if path else goal_pos

            # Move the marker to the lookahead (obs[1] points to it on the next step)
            model_pose.position.x = lookahead_point[0]
            model_pose.position.y = lookahead_point[1]
            self.setState("wayPointMarker", model_pose)

            # ── Control: PID on obs[1] (bearing to the lookahead) ─────────────
            actionROS = self.pidController(obs, reactive=False)
            self.boomAng_pub.publish(actionROS[0])
            self.rudderAng_pub.publish(actionROS[1])
            self.propPwr_pub.publish(Int16(0))

            trajectory_data.append({
                'timestamp':           time.time(),
                'x_position':          boat_x,
                'y_position':          boat_y,
                'distance_to_waypoint': obs[0],
                'trajectory_angle':    obs[1],
                'surge_velocity':      obs[2],
                'apparent_wind_speed': obs[3],
                'apparent_wind_angle': obs[4],
                'boom_angle':          actionROS[0],
                'rudder_angle':        actionROS[1],
                'propulsion_power':    actionROS[2],
                'waypoint_x':          lookahead_point[0],
                'waypoint_y':          lookahead_point[1],
                'wind_speed':          wind_speed,
                'wind_angle':          wind_angle,
                'obstacle_distance':   min_front,
                'total_replans':       total_replans,
                'control_method':      'AstarRP_PID',
            })

            # ── Check whether the goal was reached ───────────────────────────────────
            dist_to_goal = np.sqrt((goal_pos[0] - boat_x)**2 + (goal_pos[1] - boat_y)**2)
            if dist_to_goal <= 5.0:
                mission = False
                print(f"[A*(RP)] Goal reached! dist={dist_to_goal:.2f}m steps={duration}")

            if duration % 20 == 0:
                print(f"[A*(RP)] step={duration} pos=({boat_x:.1f},{boat_y:.1f}) "
                      f"dist_goal={dist_to_goal:.1f}m replans={total_replans}")
            duration += 1

        # ── Save results ─────────────────────────────────────────────────
        trajectory_df = pd.DataFrame(trajectory_data)
        results_dir = os.path.join(os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")), "results", "astar_replan_moving_vessels")
        os.makedirs(results_dir, exist_ok=True)

        csv_file = os.path.join(results_dir, f"trajectory_data_wind_{wind_speed}knots_ang180_AstarRP_PID.csv")
        trajectory_df.to_csv(csv_file, index=False)
        print(f"\n[A*(RP)] Data saved: {csv_file}")
        print(f"[A*(RP)] Total steps={duration} | Total replans={total_replans}")
        print(f"[A*(RP)] dist_final_goal={np.sqrt((goal_pos[0]-boat_x)**2+(goal_pos[1]-boat_y)**2):.2f}m")

        # ── Trajectory plot ───────────────────────────────────────────────────
        fig, ax = plt.subplots(figsize=(12, 8))
        if real_trajectory:
            xs, ys = zip(*real_trajectory)
            ax.plot(xs, ys, color='teal', linewidth=1.5, label="A*(RP)+PID")
        for i, (ox, oy) in enumerate(obstacle_positions):
            ax.add_patch(plt.Rectangle((ox - 0.5, oy - 0.5), 1.5, 1.5,
                                       color='gray', label="Obstacle" if i == 0 else ""))
        ax.scatter(*goal_pos, marker='*', s=300, color='gold', edgecolor='black', zorder=5, label="Goal")
        ax.set_xlabel("X [m]"); ax.set_ylabel("Y [m]")
        ax.set_title(f"A*(RP)+PID — {total_replans} replanning(s) — wind {wind_speed} kn")
        ax.legend(); ax.grid(True); ax.set_aspect('equal', adjustable='datalim')
        plot_file = os.path.join(results_dir, f"trajectory_plot_AstarRP_{wind_speed}knots.pdf")
        plt.savefig(plot_file, bbox_inches='tight')
        plt.close()
        print(f"[A*(RP)] Plot saved: {plot_file}")

        return trajectory_df

    def testModel2_bots(self, baseDistance=100.0, wind_speed=4.63, obstacles=True, wind_angle=180):
        """A*(RP)+PID with dynamic bots — v4 version.

        Identical to testModel2_rp (which works), with 3 additions:
          1. spawn_bots.py started as a subprocess after Gazebo is up.
          2. Bot readings injected synthetically into the laser (10 segments)
             so that the reactive evasion of pidController detects them.
          3. Bot collisions recorded in the CSV (distance < 2.5 m).
        """
        if self._roslaunch is None:
            self.launchGazeboSimulation()

        rospy.wait_for_service('/gazebo/get_physics_properties')

        modelname = "eboat4"
        files = glob.glob(os.path.join(self.HOME, f"**/*{modelname}.urdf.xacro"), recursive=True)
        if files:
            urdffilepath = files[0]
        else:
            raise IOError(f"File {modelname}.urdf.xacro does not exist")

        os.system(f"xacro {urdffilepath} > {modelname}.urdf")

        model_namespace = "eboat"
        self.spawnURDFModel(model_namespace, modelname)

        self.boomAng_pub   = rospy.Publisher(f"/{model_namespace}/control_interface/sail",       Float32, queue_size=1)
        self.rudderAng_pub = rospy.Publisher(f"/{model_namespace}/control_interface/rudder",     Float32, queue_size=1)
        self.propPwr_pub   = rospy.Publisher(f"/{model_namespace}/control_interface/propulsion", Int16,   queue_size=1)
        self.wind_pub      = rospy.Publisher(f"/eboat/atmosferic_control/wind",                  Point,   queue_size=1)

        # ── Raw laser (720 rays) for yaw and bot injection ─────────────────
        self._laser_raw = np.full(720, 40.0)
        self._laser_yaw = 0.0  # yaw estimated by the plugin (degrees)

        def _laser_raw_cb(msg):
            d = np.array(msg.ranges, dtype=float)
            d[d == np.inf] = msg.range_max
            self._laser_raw = d
            n = len(d); seg = max(1, n // 10)
            self.laser_scan = np.array([d[i*seg:(i+1)*seg].min() for i in range(10)])

        rospy.Subscriber("/eboat/laser/scan", LaserScan, _laser_raw_cb)

        print("[v4] Waiting for laser...")
        try:
            _msg = rospy.wait_for_message("/eboat/laser/scan", LaserScan, timeout=30)
            _laser_raw_cb(_msg)
        except Exception:
            pass

        if obstacles:
            obstacle_positions = self.create_static_obstacles()
        else:
            obstacle_positions = []

        self.spawn_star_waypoints()

        wind_vector = Point()
        wind_vector.x = wind_speed; wind_vector.y = 0.0; wind_vector.z = 0.0
        self.wind_pub.publish(wind_vector)

        if self._physics_properties().pause:
            self.pauseSim(False)

        # ── Spawn dynamic bots ─────────────────────────────────────────────
        bot_script = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "gazebo", "spawn_bots.py")
        bot_proc = None
        if os.path.exists(bot_script):
            bot_proc = subprocess.Popen([sys.executable, bot_script],
                                        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            print(f"[v4] Dynamic bots started ({len(_BOTS_CFG)} bots).")
            time.sleep(3.0)
        else:
            print(f"[v4] WARNING: spawn_bots.py not found.")

        # ── Set up the map and the A* plan (same as testModel2_rp) ───────────────────
        start_pos = (0, 0)
        goal_pos  = (100, 0)

        known_obstacles = set()
        for ox, oy in obstacle_positions:
            for dx in range(-3, 4):
                for dy in range(-3, 4):
                    known_obstacles.add((int(ox)+dx, int(oy)+dy))

        dynamic_obstacles = set()
        REPLAN_DIST     = 18.0
        REPLAN_COOLDOWN = 5
        LASER_RAYS      = 720
        FRONT_SLICE     = slice(LASER_RAYS // 4, 3 * LASER_RAYS // 4)

        files = glob.glob(os.path.join(self.HOME, "**/*wayPointMarker/model.sdf"), recursive=True)
        if not files:
            raise IOError("File wayPointMarker/model.sdf does not exist")
        lh_pose = Pose()
        lh_pose.position.x = 0.0; lh_pose.position.y = 0.0
        self.spawnSDFModel("wayPointMarker", files[0], lh_pose)
        time.sleep(3)

        all_obs = known_obstacles | dynamic_obstacles
        path = self.A_star(start_pos, goal_pos, {(int(x), int(y)) for x, y in all_obs})
        print(f"[v4] Plano inicial: {len(path)} waypoints")

        real_trajectory = []
        trajectory_data = []
        path_index      = 0
        lookahead_dist  = 15.0
        duration        = 0
        last_replan     = -99
        total_replans   = 0
        bot_collisions  = 0
        prev_bot_coll   = False
        mission         = True
        model_pose      = Pose()
        t_start         = time.time()
        # PID same as astar_replan_unknown_obstacle.py
        pi_pid = pe_pid = 0.0
        # Sticky bot evasion
        evade_n   = 0
        evade_rud = 0.0

        rospy.wait_for_service('/gazebo/get_model_state')
        get_state = rospy.ServiceProxy('/gazebo/get_model_state', GetModelState)

        while mission and duration < 90000:
            try:
                obsData = rospy.wait_for_message(
                    f"/{model_namespace}/mission_control/observations",
                    Float32MultiArray, timeout=20).data
                obs = np.array(obsData)
            except:
                continue

            current_position = self.get_boat_position()
            boat_x, boat_y   = current_position.x, current_position.y
            real_trajectory.append((boat_x, boat_y))
            t_now = time.time() - t_start

            # Yaw used to compute the relative angle of the bots
            try:
                gs  = get_state("eboat", "world")
                q   = gs.pose.orientation
                yaw_deg = math.degrees(
                    math.atan2(2*(q.w*q.z + q.x*q.y), 1 - 2*(q.y**2 + q.z**2)))
            except Exception:
                yaw_deg = 0.0

            # ── Sensor replanning with the PHYSICAL laser (720 rays) ────────────────
            # Same as astar_replan_unknown_obstacle.py: uses the real laser,
            # Do NOT inject bots into sensor replanning (bots are not static obstacles).
            lr_full   = self._laser_raw
            front     = lr_full[FRONT_SLICE] if len(lr_full) >= LASER_RAYS else lr_full
            min_front = float(front.min()) if len(front) > 0 else 40.0
            new_found = False

            MIN_OBS = 4.0
            if MIN_OBS < min_front < REPLAN_DIST and (duration - last_replan) >= REPLAN_COOLDOWN:
                rel_idx   = int(np.argmin(front))
                dist_obs  = float(front[rel_idx])
                heading   = np.arctan2(goal_pos[1]-boat_y, goal_pos[0]-boat_x) \
                            - np.deg2rad(float(obs[1]))
                angle_ray = heading + np.deg2rad((rel_idx/max(len(front),1) - 0.5)*180.0)
                ox_est = int(round(boat_x + dist_obs*np.cos(angle_ray)))
                oy_est = int(round(boat_y + dist_obs*np.sin(angle_ray)))

                dist_self = np.sqrt((ox_est-boat_x)**2 + (oy_est-boat_y)**2)
                is_known  = any(abs(ox_est-kx)<=3 and abs(oy_est-ky)<=3
                                for kx, ky in obstacle_positions)
                is_bot    = any(math.sqrt((ox_est-_bot_pos(c,t_now)[0])**2 +
                                          (oy_est-_bot_pos(c,t_now)[1])**2) < 8.0
                                for c in _BOTS_CFG)
                already   = (ox_est, oy_est) in dynamic_obstacles

                if dist_self > 5.0 and not is_known and not already and not is_bot:
                    for ddx in range(-3, 4):
                        for ddy in range(-3, 4):
                            dynamic_obstacles.add((ox_est+ddx, oy_est+ddy))
                    all_now  = known_obstacles | dynamic_obstacles
                    new_path = self.A_star(
                        (int(boat_x), int(boat_y)), goal_pos,
                        {(int(x), int(y)) for x, y in all_now})
                    last_replan = duration
                    if new_path:
                        path = new_path; path_index = 0
                        total_replans += 1; new_found = True
                        print(f"[v4] Replan #{total_replans} step={duration} "
                              f"@ ({ox_est},{oy_est}) dist={dist_obs:.1f}m → {len(path)} wps")
                    else:
                        dynamic_obstacles -= {(ox_est+ddx, oy_est+ddy)
                                              for ddx in range(-3,4) for ddy in range(-3,4)}

            # ── Lookahead (same as astar_replan_unknown_obstacle.py) ────────────
            lookahead_point = None
            for i in range(path_index, len(path)):
                ppx, ppy = path[i]
                if np.sqrt((ppx-boat_x)**2 + (ppy-boat_y)**2) >= lookahead_dist:
                    lookahead_point = (ppx, ppy); path_index = i; break
            if lookahead_point is None:
                lookahead_point = path[-1] if path else goal_pos

            model_pose.position.x = lookahead_point[0]
            model_pose.position.y = lookahead_point[1]
            self.setState("wayPointMarker", model_pose)

            # ── REAL bot positions via get_model_state ───────────────────
            # _bot_pos() uses the script's t_now, but spawn_bots has its own t0
            # with an internal 1.5 s delay → estimated positions diverge from Gazebo.
            # Use get_state to read the real position; _bot_pos as fallback.
            bot_positions = []
            for cfg in _BOTS_CFG:
                try:
                    gs_b = get_state(cfg['name'], "world")
                    bx_b = gs_b.pose.position.x
                    by_b = gs_b.pose.position.y
                    if abs(bx_b) < 1e-3 and abs(by_b) < 1e-3:
                        # get_state returned (0, 0) — the model does not exist yet, use the estimate
                        bx_b, by_b = _bot_pos(cfg, t_now)
                except Exception:
                    bx_b, by_b = _bot_pos(cfg, t_now)
                bot_positions.append((bx_b, by_b))

            # ── Detection + sticky evasion (±90° from the bow) ──────────────────────
            nearest_bot_dist = 999.0
            nearest_bot_side = 0.0
            for bx_b, by_b in bot_positions:
                dist_b = math.sqrt((boat_x-bx_b)**2 + (boat_y-by_b)**2)
                if dist_b < nearest_bot_dist:
                    nearest_bot_dist = dist_b
                    world_ang_b = math.degrees(math.atan2(by_b-boat_y, bx_b-boat_x))
                    nearest_bot_side = ((world_ang_b - yaw_deg) + 180) % 360 - 180

            # Only evade bots ahead (±90°) — bots behind have already passed
            if evade_n <= 0 and nearest_bot_dist < 12.0 and abs(nearest_bot_side) < 90.0:
                evade_rud = -50.0 if nearest_bot_side > 0 else 50.0
                evade_n   = 8
                print(f"  [v4] ⚠ BOT DETECTADO step={duration} dist={nearest_bot_dist:.1f}m "
                      f"ang={nearest_bot_side:.0f}° → evasion {'stbd' if evade_rud>0 else 'port'}")

            # ── Control: evasion or A*(RP)+PID ────────────────────────────────
            if evade_n > 0:
                evade_n -= 1
                rudder = evade_rud
            else:
                # PID identical to astar_replan_unknown_obstacle.py
                bearing_err = float(obs[1])
                err_pid     = -bearing_err
                pi_pid      = max(-30, min(30, pi_pid + err_pid * 0.5))
                rudder      = 0.7*err_pid - 0.02*pi_pid + 0.1*(err_pid - pe_pid)/0.5
                rudder      = max(-60, min(60, rudder))
                pe_pid      = err_pid

            self.boomAng_pub.publish(Float32(90.0))
            self.rudderAng_pub.publish(Float32(rudder))
            self.propPwr_pub.publish(Int16(3))

            # ── Bot collision — uses REAL Gazebo positions ──────────────
            bot_coll = False
            for bx_b, by_b in bot_positions:
                if math.sqrt((boat_x-bx_b)**2 + (boat_y-by_b)**2) < BOT_COLL_DIST:
                    bot_coll = True; break
            if bot_coll and not prev_bot_coll:
                bot_collisions += 1
                print(f"  [v4] ✗✗✗ BOT COLLISION #{bot_collisions} step={duration} "
                      f"pos=({boat_x:.1f},{boat_y:.1f}) "
                      f"bot_mais_proximo={nearest_bot_dist:.1f}m evade_n={evade_n}")
            prev_bot_coll = bot_coll

            dist_to_goal = np.sqrt((goal_pos[0]-boat_x)**2 + (goal_pos[1]-boat_y)**2)

            trajectory_data.append({
                'timestamp':            time.time(),
                'x_position':           boat_x,
                'y_position':           boat_y,
                'distance_to_waypoint': obs[0],
                'trajectory_angle':     obs[1],
                'surge_velocity':       obs[2],
                'apparent_wind_speed':  obs[3],
                'apparent_wind_angle':  obs[4],
                'boom_angle':           90.0,
                'rudder_angle':         rudder,
                'propulsion_power':     3,
                'waypoint_x':           lookahead_point[0],
                'waypoint_y':           lookahead_point[1],
                'wind_speed':           wind_speed,
                'wind_angle':           wind_angle,
                'obstacle_distance':    min_front,
                'total_replans':        total_replans,
                'bot_collisions':       bot_collisions,
                'bot_collision_step':   int(bot_coll),
                'control_method':       'AstarRP_PID_bots',
            })

            # Arrival criterion: within 8 m of the goal (100, 0)
            # OR crossed the line x≥97 within ±12 m in y (the boat passed the goal)
            goal_reached = (dist_to_goal <= 8.0 or
                            (boat_x >= 97.0 and abs(boat_y - goal_pos[1]) <= 12.0))
            if goal_reached:
                mission = False
                print(f"[v4] ✓ GOAL! dist={dist_to_goal:.2f}m steps={duration} "
                      f"replans={total_replans} bot_coll={bot_collisions}")

            if duration % 20 == 0:
                print(f"[v4] s={duration} pos=({boat_x:.1f},{boat_y:.1f}) "
                      f"dist={dist_to_goal:.1f}m rp={total_replans} "
                      f"bot_coll={bot_collisions} laser={min_front:.1f}m")
            duration += 1

        # ── Save results ─────────────────────────────────────────────────
        if bot_proc:
            bot_proc.terminate()

        trajectory_df = pd.DataFrame(trajectory_data)
        results_dir = os.path.join(os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")), "results", "astar_replan_moving_vessels")
        os.makedirs(results_dir, exist_ok=True)

        csv_file = os.path.join(results_dir, f"trajectory_data_wind_{wind_speed}knots_ang180_AstarRP_PID_bots.csv")
        trajectory_df.to_csv(csv_file, index=False)
        print(f"\n[v4] CSV: {csv_file}")
        print(f"[v4] steps={duration} | replans={total_replans} | bot_coll={bot_collisions}")
        dist_final = np.sqrt((goal_pos[0]-boat_x)**2+(goal_pos[1]-boat_y)**2) if real_trajectory else 999.0
        print(f"[v4] dist_final={dist_final:.2f}m | {'GOAL' if dist_final<=5 else 'FAILED'}")

        fig, ax = plt.subplots(figsize=(14, 9))

        # ── Bot trajectories (approximate, 200 points) ──────────────────────
        import math as _math
        n_pts = min(duration, 300)
        dt_bot = t_start  # time reference (no t_end available, use the duration)
        for b_cfg in _BOTS_CFG:
            bxs, bys = [], []
            for si in range(0, n_pts, 3):
                bx_t, by_t = _bot_pos(b_cfg, si * 0.5)
                bxs.append(bx_t); bys.append(by_t)
            ax.plot(bxs, bys, color='#FF8C00', lw=1.2, alpha=0.5,
                    ls='--', label='Bot trajectory' if b_cfg is _BOTS_CFG[0] else '')
            ax.plot(b_cfg['x0'], b_cfg['y0'], 'o', color='#FF8C00', ms=6,
                    alpha=0.7, zorder=3)

        # ── Boat trajectory ───────────────────────────────────────────────
        if real_trajectory:
            xs, ys = zip(*real_trajectory)
            ax.plot(xs, ys, color='teal', lw=2.0, zorder=4, label="A*(RP)+PID trajectory")
            ax.plot(xs[0],  ys[0],  'o', color='teal', ms=10, zorder=7, label="Start")
            ax.plot(xs[-1], ys[-1], 's', color='teal', ms=10, zorder=7, label="End")

        # ── Static obstacles ──────────────────────────────────────────────
        for i, (ox, oy) in enumerate(obstacle_positions):
            ax.add_patch(plt.Circle((ox, oy), 0.8, color='#424242', alpha=0.9, zorder=5))
            ax.add_patch(plt.Circle((ox, oy), 3.0, color='#424242', alpha=0.07, zorder=4))
        ax.scatter([], [], marker='o', s=80, color='#424242',
                   label=f"Static obstacle ({len(obstacle_positions)})")

        # ── Goal ─────────────────────────────────────────────────────────────
        ax.scatter(*goal_pos, marker='*', s=400, color='gold', edgecolor='black',
                   zorder=8, label="Goal WP (100,0)")

        # ── Bot collisions — highlighted with a large red X ────────────────
        coll_rows = trajectory_df[trajectory_df['bot_collision_step']==1]
        first_coll = True
        if not coll_rows.empty:
            ax.scatter(coll_rows['x_position'], coll_rows['y_position'],
                       marker='X', s=250, color='red', edgecolor='darkred',
                       linewidths=2.0, zorder=9,
                       label=f"Bot collision ({bot_collisions} events)")
            # Number the first distinct collisions
            seen = set()
            cnt  = 0
            for _, row in trajectory_df.iterrows():
                if row['bot_collision_step'] == 1:
                    key = (round(row['x_position'],0), round(row['y_position'],0))
                    if key not in seen:
                        seen.add(key); cnt += 1
                        ax.annotate(f"#{cnt}",
                                    (row['x_position'], row['y_position']),
                                    textcoords="offset points", xytext=(6, 4),
                                    fontsize=8, color='darkred', fontweight='bold',
                                    zorder=10)

        result_str = f"✓ GOAL ({dist_final:.1f}m)" if dist_final <= 5.0 else f"✗ FAILED ({dist_final:.1f}m)"
        ax.set_xlabel("X [m]", fontsize=11)
        ax.set_ylabel("Y [m]", fontsize=11)
        ax.set_title(
            f"A*(RP)+PID with Dynamic Bots — moving-vessel scenario\n"
            f"steps={duration}  replans={total_replans}  bot_collisions={bot_collisions}  {result_str}  wind={wind_speed} kn",
            fontsize=11)
        ax.legend(fontsize=9, loc='upper left')
        ax.grid(True, alpha=0.3)
        ax.set_aspect('equal', adjustable='datalim')
        plot_file = os.path.join(results_dir, f"trajectory_plot_AstarRP_bots_{wind_speed}knots.pdf")
        plt.savefig(plot_file, bbox_inches='tight', dpi=150); plt.close()
        print(f"[v4] Plot: {plot_file}")

        return trajectory_df

    def close(self):
        if self._roslaunch.pid != None:
            ppid = self._roslaunch.pid
            print(
                f"\n\n===================\nProcess id: {ppid}\n===================\n")
            os.system(f'ps -au eduardo | grep {self._roslaunch.pid}')
            os.killpg(os.getpgid(self._roslaunch.pid), signal.SIGTERM)

            print("\n\n\nCLOSE FUNCTION\n\n")


def main(argv):
    agent = esailor()
    agent.launchGazeboSimulation(
        os.path.expanduser("~/yara_ws/src/eboat_gazebo/launch/empty_ocean.launch"))
    agent.testModel2_bots(baseDistance=100.0, wind_speed=4.63, wind_angle=180, obstacles=True)
    agent.close()


if __name__ == "__main__":
    main(sys.argv[1:])