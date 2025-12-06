import pybullet as p
from pybullet_utils import bullet_client
import pybullet_data
import random
import csv
import numpy as np
import os
import json
import math
import time
from scipy import interpolate
from util.camera import Camera
from util.perception import CameraIntrinsic
from util.controller import Controller
import util.manip as manip
import util.movement as mv
import os
import multiprocessing as mp
import matplotlib.pyplot as plt
import rospy
from geometry_msgs.msg import Vector3
from human_ws.msg import EnvironmentData, ModelData
import pandas as pd
import numpy.fft as fft 

GATHER_PC = False  # Gather point cloud data or just give wall data
EXP_NUM = 20  # Number of experiments to run per process
DETECTION_RANGE = None
GUI = True


def pick_random_subdirectory(parent_directory):
    subdirectories = [
        d
        for d in os.listdir(parent_directory)
        if os.path.isdir(os.path.join(parent_directory, d))
    ]
    if subdirectories:
        return os.path.join(parent_directory, random.choice(subdirectories))
    else:
        return None  # No subdirectories found


def int_hook(obj):
    for key, value in obj.items():
        if isinstance(value, str) and value.isdigit():  # Check if the value is a digit
            obj[key] = float(value)  # Convert the value to an integer
    return obj


def calculate_intrinsic_params(camera_width, camera_height, fov_degrees=60):
    # Aspect ratio
    aspect_ratio = camera_width / camera_height

    # Calculate focal length (assuming square pixels)
    focal_length_x = (camera_width / 2) / math.tan(math.radians(fov_degrees / 2))
    focal_length_y = (camera_height / 2) / math.tan(math.radians(fov_degrees / 2))

    # Principal point (assuming it's at the center of the image)
    principal_point_x = camera_width / 2
    principal_point_y = camera_height / 2

    # Construct intrinsic parameters dictionary
    intrinsic_params = {
        "fx": focal_length_x,
        "fy": focal_length_y,
        "cx": principal_point_x,
        "cy": principal_point_y,
        "aspect_ratio": aspect_ratio,
    }

    return intrinsic_params


# Introduce an obstacle somewhere close to the middle of the distance between the start and goal
#### More randomness to be introduced
def add_obstacles(start, goal, valid_points, num=1):
    # Calculate the middle point of the line
    distance = math.sqrt(
        (start[0] - goal[0]) ** 2
        + (start[1] - goal[1]) ** 2
        + (start[2] - goal[2]) ** 2
    )
    if distance < 2:
        return []

    middle_point = [
        (start[0] + goal[0]) / 2,
        (start[1] + goal[1]) / 2,
        (start[2] + goal[2]) / 2,
    ]
    # Initialize variables for the closest point and its distance
    closest_point = None
    closest_distance = float("inf")

    # Iterate through the valid points
    for point in valid_points:
        # Calculate the distance between the middle point and the current valid point
        distance = math.sqrt(
            (middle_point[0] - point[0]) ** 2
            + (middle_point[1] - point[1]) ** 2
            + (middle_point[2] - point[2]) ** 2
        )

        # Check if the distance is smaller than the closest distance
        if distance < closest_distance:
            closest_point = point
            closest_distance = distance

        # Check if the closest distance is smaller than the threshold
        if closest_distance < 0.1:
            break

    # Return the closest point
    return [closest_point]


def b_spline(points, n=100):
    x = points[:, 0]
    y = points[:, 1]
    t = range(len(points))
    ipl_t = np.linspace(0.0, len(points) - 1, n)

    x_tup = interpolate.splrep(t, x, k=3)
    y_tup = interpolate.splrep(t, y, k=3)

    x_list = list(x_tup)
    xl = x.tolist()
    x_list[1] = xl + [0.0, 0.0, 0.0, 0.0]

    y_list = list(y_tup)
    yl = y.tolist()
    y_list[1] = yl + [0.0, 0.0, 0.0, 0.0]

    x_i = interpolate.splev(ipl_t, x_list)
    y_i = interpolate.splev(ipl_t, y_list)

    return np.array([[x_, y_] for x_, y_ in zip(x_i, y_i)])


def interpolate_trajectory(traj, n_points=10):
    interpolated_traj = []
    for i in range(len(traj) - 1):
        start_point = traj[i]
        end_point = traj[i + 1]
        for j in range(n_points):
            t = (j + 1) / (n_points + 1)
            interpolated_point = [
                start_point[0] + t * (end_point[0] - start_point[0]),
                start_point[1] + t * (end_point[1] - start_point[1]),
            ]
            interpolated_traj.append(interpolated_point)
    return np.array(interpolated_traj).reshape(-1, 2)


def average_smoothing(points, window_size):
    smoothed_points = np.zeros_like(points)
    smoothed_points[: window_size // 2, :] = points[: window_size // 2, :]
    smoothed_points[-window_size // 2 :, :] = points[-window_size // 2 :, :]

    for i in range(points.shape[1]):
        smoothed_points[window_size // 2 : (-window_size // 2) + 1, i] = moving_average(
            points[:, i], window_size
        )
    return smoothed_points


def moving_average(a, n=3):
    ret = np.cumsum(a, dtype=float)
    ret[n:] = ret[n:] - ret[:-n]
    return ret[n - 1 :] / n


class NoiseGenerator:
    def __init__(self, sample_rate=100, buffer_size=1024):
        """
        Initialize noise generator for real-time systems

        Args:
            sample_rate (int): System update rate in Hz
            buffer_size (int): Size of the noise buffer to pre-generate
        """
        self.sample_rate = sample_rate
        self.buffer_size = buffer_size

        # Pre-allocate buffers for better performance
        self.white_buffer = np.zeros(buffer_size)
        self.pink_buffer = np.zeros(buffer_size)
        self.brown_buffer = np.zeros(buffer_size)

        # Initialize buffer positions
        self.buffer_pos = 0

        # Generate initial buffers
        self._refill_buffers()

    def _refill_buffers(self):
        """Refill noise buffers when depleted"""
        # White noise - straightforward random generation
        self.white_buffer = np.random.normal(0, 1, self.buffer_size)

        # Pink noise - using FFT method for better frequency characteristics
        frequencies = fft.fftfreq(self.buffer_size)
        f = np.abs(frequencies)
        f[0] = float("inf")  # Avoid divide by zero
        pink_spectrum = 1 / np.sqrt(f)
        pink_spectrum[0] = 0  # Remove DC component

        white = np.random.normal(0, 1, self.buffer_size)
        pink_freq = fft.fft(white) * pink_spectrum
        self.pink_buffer = np.real(fft.ifft(pink_freq))

        # Brownian noise - integrated white noise with drift correction
        white = np.random.normal(0, 1, self.buffer_size)
        self.brown_buffer = np.cumsum(white)
        # Remove linear trend to prevent drift
        self.brown_buffer -= np.linspace(0, self.brown_buffer[-1], self.buffer_size)

        # Normalize all buffers
        self.white_buffer /= np.std(self.white_buffer)
        self.pink_buffer /= np.std(self.pink_buffer)
        self.brown_buffer /= np.std(self.brown_buffer)

        self.buffer_pos = 0

    def get_noise(self, noise_type, noise_factor):
        """
        Get next noise value of specified type

        Args:
            noise_type (str): Type of noise ('white', 'pink', or 'brownian')
            noise_factor (float): Scaling factor for noise amplitude

        Returns:
            float: Next noise value
        """
        # Refill buffers if depleted
        if self.buffer_pos >= self.buffer_size:
            self._refill_buffers()

        # Get next value from appropriate buffer
        if noise_type == "white":
            noise = self.white_buffer[self.buffer_pos]
        elif noise_type == "pink":
            noise = self.pink_buffer[self.buffer_pos]
        elif noise_type == "brownian":
            noise = self.brown_buffer[self.buffer_pos]
        else:
            raise ValueError(f"Unknown noise type: {noise_type}")

        self.buffer_pos += 1
        return noise * noise_factor

    def apply_noise_to_velocity(self, velocity, noise_configs):
        """
        Apply multiple types of noise to velocity

        Args:
            velocity (np.ndarray): Velocity vector to modify
            noise_configs (list): List of (noise_type, factor) tuples

        Returns:
            np.ndarray: Modified velocity with noise
        """
        noisy_velocity = velocity.copy()
        for noise_type, factor in noise_configs:
            noise = self.get_noise(noise_type, factor)
            noisy_velocity += noise
        return noisy_velocity


class Experiment:
    def __init__(self, parent_dir, timeStep=1.0 / 10.0, steps=5, num_data=EXP_NUM, subject="test", useRT=False):
        rospy.init_node("simulation", anonymous=True)

        self.subscriber = rospy.Subscriber(
            "predicted_velocities", ModelData, self.predicted_velocity_callback
        )

        self.pub = rospy.Publisher(
            "environment_dynamics", EnvironmentData, queue_size=1
        )

        self.parent_dir = parent_dir
        self.timeStep = timeStep
        self.steps = steps
        self.num_data = num_data
        self.predicted_velocity = []
        self.send_times = []
        self.receive_times = []
        self.latencies = []
        self.useRT = useRT
        self.extended_input_history = []
        self.start_time = None
        self.exp_logs = []
        self.timeout = 60

        # Logging parameters
        self.subject = subject
        self.date = time.strftime("%Y-%m-%d")
        self.time = time.strftime("%H-%M-%S")
        log_dir = os.path.join(os.getcwd(), "logs")
        self.log_file = os.path.join(log_dir, f"{self.subject}_{self.date}_{self.time}.txt")

        if not os.path.exists(log_dir):
            os.makedirs(log_dir)

        with open(self.log_file, "w") as f:
            f.write("Subject: " + self.subject + "\n")
            f.write("Date: " + self.date + "\n")
            f.write("Time: " + self.time + "\n")
            f.write("Time step: " + str(self.timeStep) + "\n")
            f.write("Number of experiments: " + str(self.num_data) + "\n")

    def record_experiment(self, data):
        with open(self.log_file, "a") as f:
            f.write(data + "\n")

    def calculate_latency(self):
        latencies = self.latencies
        if len(latencies) == 0:
            print("No latencies recorded.")
            return
        print("Latencies: ", latencies)
        print("Average latency: ", np.mean(latencies))
        print("Max latency: ", np.max(latencies))
        print("Min latency: ", np.min(latencies))

    def predicted_velocity_callback(self, msg):
        current_time = time.time()
        self.receive_times.append(current_time)
        latency = current_time - self.send_times[len(self.receive_times) - 1]
        self.latencies.append(latency)

        # Calculate the number of missed timesteps (n) based on latency
        missed_steps = int(np.floor(latency / self.timeStep))

        # Convert the message predictions to a numpy array
        received_msg = np.array(
            [(vector.x, vector.y, vector.z) for vector in msg.predictions],
            dtype=np.float32,
        )

        # If latency exceeds the prediction horizon, discard this message
        if missed_steps >= len(received_msg):
            print("Discarding outdated predictions due to high latency. Latency: ", latency)
            return

        # Remove outdated predictions and keep the remaining relevant ones
        relevant_predictions = received_msg[missed_steps:]

        if len(self.predicted_velocity) == 0:
            # No prior predictions, initialize with relevant ones
            self.predicted_velocity = relevant_predictions.tolist()
        else:
            # Determine overlap: the number of steps in the new prediction that already exist
            last_timestep_index = len(self.predicted_velocity)
            overlap = max(0, last_timestep_index - missed_steps)

            # Append only new predictions beyond the overlap
            self.predicted_velocity.extend(relevant_predictions[overlap:].tolist())

    def decide_velocity(self, ctrl, user_velocity):
        if len(self.predicted_velocity) > 0:
            print("Have calculated the next ", len(self.predicted_velocity), " steps")
            ctrl.apply_velocity(self.predicted_velocity[0])
            self.predicted_velocity.pop(0)
        elif user_velocity is not None:
            ctrl.apply_velocity(user_velocity)

    def publish_environment_data(
        self, walls, goals, obstacles, past_trajectory, past_velocities
    ):
        env_data = EnvironmentData()

        # Convert walls, goals, and obstacles to Vector3 messages
        env_data.walls = [Vector3(x=w, y=y, z=z) for w, y, z in walls]
        env_data.goals = [Vector3(x=g[0], y=g[1], z=g[2]) for g in goals]
        env_data.obstacles = [Vector3(x=o[0], y=o[1], z=o[2]) for o in obstacles]
        env_data.past_trajectory = [
            Vector3(x=p[0], y=p[1], z=p[2]) for p in past_trajectory
        ]

        env_data.user_velocities = [
            Vector3(x=p[0], y=p[1], z=p[2]) for p in past_velocities
        ]

        # print("Environment data: ", env_data)

        # Publish the EnvironmentData message
        self.pub.publish(env_data)

        self.send_times.append(time.time())

    def reset_experiment(self):
        self.subscriber.unregister()  # Unregister the subscriber
        self.predicted_velocity = []
        self.send_times = []
        self.receive_times = []
        self.latencies = []
        self.extended_input_history = []

        # Re-register the subscriber
        self.subscriber = rospy.Subscriber(
            "predicted_velocities", ModelData, self.predicted_velocity_callback
        )

    def run_nav_experiment(self):
        # Choose one of the available maps at random
        curr_dir = os.path.dirname(os.path.abspath(__file__))
        path = pick_random_subdirectory(os.path.join(curr_dir, "maps_small"))
        wheelchair_path = os.path.join(curr_dir, "assets/agent_small.urdf")
        # print(path)

        # Initialize PyBullet
        gui = GUI
        connection_mode = p.GUI if gui else p.DIRECT
        physicsClient = bullet_client.BulletClient(connection_mode)
        physicsClient.setAdditionalSearchPath(pybullet_data.getDataPath())

        physicsClient.setTimeStep(self.timeStep)
        physicsClient.setGravity(0, 0, -9.81)
        physicsClient.setRealTimeSimulation(1)

        if gui:
            camera_distance = 25
            camera_yaw = 0
            camera_pitch = -70
            camera_target_position = (17, 9, 0)

            p.resetDebugVisualizerCamera(
                cameraDistance=camera_distance,
                cameraYaw=camera_yaw,
                cameraPitch=camera_pitch,
                cameraTargetPosition=camera_target_position,
            )

        # Add a floor
        # floor_visual_id = p.createVisualShape(
        #     shapeType=p.GEOM_PLANE, rgbaColor=[0.5, 0.5, 0.5, 1]
        # )
        floor_collision_id = p.createCollisionShape(shapeType=p.GEOM_PLANE)
        floor_body_id = p.createMultiBody(
            baseVisualShapeIndex=-1,
            baseCollisionShapeIndex=floor_collision_id,
            basePosition=[0, 0, 0],
            baseOrientation=[0, 0, 0, 1],
        )
        p.changeDynamics(
            floor_body_id, -1, lateralFriction=1.0
        )  # Try increasing ground friction

        walls_path = path + "/walls.csv"
        cube_body_ids = []
        walls_pos = []

        with open(walls_path, "r") as file:
            reader = csv.reader(file)
            for row in reader:
                x, y = map(float, row)
                walls_pos.append((x, y, 0))

                cube_visual_id = p.createVisualShape(
                    shapeType=p.GEOM_BOX,
                    halfExtents=[0.5, 0.5, 1],
                    rgbaColor=[1, 1, 1, 1],
                )
                cube_collision_id = p.createCollisionShape(
                    shapeType=p.GEOM_BOX, halfExtents=[0.5, 0.5, 1]
                )
                cube_body_id = p.createMultiBody(
                    baseVisualShapeIndex=cube_visual_id,
                    baseCollisionShapeIndex=cube_collision_id,
                    basePosition=[x, y, 1],
                    baseOrientation=[0, 0, 0, 1],
                )
                cube_body_ids.append(cube_body_id)

        rooms_path = path + "/rooms.json"
        with open(rooms_path, "r") as file:
            rooms = json.load(file, object_hook=int_hook)

        exits_path = path + "/exits.json"
        with open(exits_path, "r") as file:
            exits_dict = json.load(file, object_hook=int_hook)

        all_exits = []
        for room in exits_dict:
            all_exits += exits_dict[room]

        # Set initial position and orientation of the ball
        ball_start_orientation = p.getQuaternionFromEuler([0, 0, 0])

        # Create a multi-body (rigid body) for the ball
        ball_mass = 1.0  # Mass of the ball
        ball_radius = 0.25  # Radius of the ball

        wheelchair_id = p.loadURDF(
            wheelchair_path,
            basePosition=[-1, -1, 0],
            baseOrientation=ball_start_orientation,
            globalScaling=10,
            useFixedBase=False,
        )

        for pp in range(self.num_data):
            self.start_time = time.time()
            valid_grid = manip.parse_matrix(path + "/matrix.csv")
            valid_points, _ = manip.aggregate_points(rooms, walls_pos)

            # for pos in positions:
            #     if pos not in valid_spawns:
            #         valid_spawns.append(pos)

            # print(valid_spawns)

            # Randomly spawn a ball
            spawn_room, final_room = random.sample(range(len(rooms)), 2)
            rp = random.choice(rooms[str(spawn_room)])
            random_position = [rp[0], rp[1], ball_radius]
            # random_position = [3,3,0.5]

            # Find the starting position from valid_spawns (assuming the first valid one)
            start_position = rp
            end_position = random.choice(rooms[str(final_room)])

            p.resetBasePositionAndOrientation(
                wheelchair_id, random_position, ball_start_orientation
            )

            # print(start_position)
            # print(end_position)
            obstacles = manip.random_obstacles_from_grid(
                valid_grid,
                valid_points,
                start_position,
                end_position,
                min_num=1,
                max_num=3,
            )

            if gui:
                cube_visual_id = p.createVisualShape(
                    shapeType=p.GEOM_BOX,
                    halfExtents=[0.3, 0.3, 1],
                    rgbaColor=[0.1, 0.9, 0.1, 1],
                )

                goal_id = p.createMultiBody(
                    baseVisualShapeIndex=cube_visual_id,
                    baseCollisionShapeIndex=-1,
                    basePosition=[end_position[0], end_position[1], 0.3],
                    baseOrientation=[0, 0, 0, 1],
                )

            obstacle_ids = []
            for obstacle in obstacles:
                cube_visual_id = p.createVisualShape(
                    shapeType=p.GEOM_BOX,
                    halfExtents=[0.5, 0.5, 0.5],
                    rgbaColor=[0.1, 0.3, 0.9, 1],
                )
                cube_collision_id = p.createCollisionShape(
                    shapeType=p.GEOM_BOX, halfExtents=[0.5, 0.5, 0.5]
                )
                obstacle_ids.append(
                    p.createMultiBody(
                        baseVisualShapeIndex=cube_visual_id,
                        baseCollisionShapeIndex=cube_collision_id,
                        basePosition=[obstacle[0], obstacle[1], 0.5],
                        baseOrientation=[0, 0, 0, 1],
                        flags=p.URDF_ENABLE_CACHED_GRAPHICS_SHAPES,
                    )
                )

            camera_distance = 7
            camera_yaw = 0
            camera_pitch = -70
            collisions = 0
            ctrl = Controller(physicsClient, wheelchair_id)
            curr_pos, _ = physicsClient.getBasePositionAndOrientation(wheelchair_id)
            past_traj = [curr_pos]
            user_past = [np.array([0.0, 0.0, 0.0])]

            # Store the state of keys
            key_states = {
                p.B3G_LEFT_ARROW: False,
                p.B3G_RIGHT_ARROW: False,
                p.B3G_UP_ARROW: False,
                p.B3G_DOWN_ARROW: False,
            }

            # Count only unique collisions, not "scraping" the wall
            is_colliding = False
            # Initialize a timer
            timer = time.time()
            elapsed_dt = 0

            noise_gen = NoiseGenerator(sample_rate=1 / self.timeStep)

            noise_configs = [
                ('white', 0.05),
                ('brownian', 0.05)
            ]

            while True:
                curr_time = time.time()

                if curr_time - self.start_time > self.timeout:
                    self.exp_logs.append(-1)
                    break

                if curr_time - timer > self.timeStep:
                    # Update the timer
                    timer = curr_time
                    elapsed_dt += 1

                    curr_pos, _ = physicsClient.getBasePositionAndOrientation(
                        wheelchair_id
                    )

                    p.resetDebugVisualizerCamera(
                        cameraDistance=camera_distance,
                        cameraYaw=camera_yaw,
                        cameraPitch=camera_pitch,
                        cameraTargetPosition=curr_pos,
                    )

                    # Update key states
                    keys = p.getKeyboardEvents()
                    for k, v in keys.items():
                        if k in key_states:
                            key_states[k] = bool(
                                v & (p.KEY_IS_DOWN | p.KEY_WAS_TRIGGERED)
                            )

                    # Continuously update velocity based on pressed keys
                    user_vel = ctrl.receive_input(key_states)

                    if user_vel[0] == 0 and user_vel[1] == 0:
                        ctrl.apply_velocity(user_vel)
                        continue

                    user_vel = noise_gen.apply_noise_to_velocity(
                        np.array(user_vel), noise_configs
                    ).tolist()

                    past_traj.append(curr_pos)
                    user_past.append(user_vel)

                    # Record robot dynamics only if using RT
                    if self.useRT:

                        if len(past_traj) > 8:
                            past_traj.pop(0)
                            user_past.pop(0)

                        if len(past_traj) == 8 and elapsed_dt % 4 == 0:
                            self.publish_environment_data(
                                walls_pos, all_exits, obstacles, past_traj, user_past
                            )

                    # Decide velocity will give complete control to AI as long as there is a prediction
                    self.decide_velocity(ctrl, user_past[-1])

                    # Check for collision or reaching the endpoint
                    if ctrl.check_distance(goal_id):
                        # print("Reached the endpoint!")
                        self.exp_logs.append(curr_time - self.start_time)
                        break

                    if ctrl.check_collision():
                        if not is_colliding:
                            is_colliding = True
                            collisions += 1
                    else:
                        is_colliding = False
                else:
                    time.sleep(0.001)

            # Reset experiment
            physicsClient.removeAllUserDebugItems()
            if gui:
                physicsClient.removeBody(goal_id)
                for obstacle in obstacle_ids:
                    physicsClient.removeBody(obstacle)

            self.calculate_latency() 

            # Clear previous experiment residuals
            self.reset_experiment()
            time.sleep(1)

        physicsClient.disconnect()


def main():
    current_dir = os.path.dirname(os.path.abspath(__file__))
    parent_dir = os.path.dirname(current_dir)

    timeStep = 1.0 / 10.0
    steps = 5

    start_time = time.perf_counter()  # Record overall start time

    experiment = Experiment(parent_dir, timeStep, steps, useRT=True)
    experiment.run_nav_experiment()

    end_time = time.perf_counter()  # Record overall end time
    print(f"Overall time: {end_time - start_time}")


if __name__ == "__main__":
    main()
