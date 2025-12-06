import numpy as np
import rospy
from geometry_msgs.msg import Vector3
from human_ws.msg import EnvironmentData
import time
class Controller:
    def __init__(self, pybulletClient, sphere_id):
        self.pybulletClient = pybulletClient
        self.robot_id = sphere_id

    def apply_velocity(self, vector):
        self.pybulletClient.resetBaseVelocity(
            self.robot_id, linearVelocity=vector, angularVelocity=[0, 0, 0]
        )

    def receive_input(self, key_states):
        velocity = 2  # Set velocity instead of force

        # Initialize user_velocity to zero
        user_velocity = np.array([0.0, 0.0, 0.0])

        # Calculate the combined velocity vector based on key states
        if key_states[self.pybulletClient.B3G_LEFT_ARROW]:
            user_velocity[0] -= velocity  # Move left
        if key_states[self.pybulletClient.B3G_RIGHT_ARROW]:
            user_velocity[0] += velocity  # Move right
        if key_states[self.pybulletClient.B3G_UP_ARROW]:
            user_velocity[1] += velocity  # Move forward
        if key_states[self.pybulletClient.B3G_DOWN_ARROW]:
            user_velocity[1] -= velocity  # Move backward

        # Publish environment data if past_trajectory length exceeds threshold
        if user_velocity[0] == 0 and user_velocity[1] == 0:
            return user_velocity

        # TODO - Add noise to user velocity

        return user_velocity

    def check_distance(self, end_id, threshold_distance = 0.5):
        pos, _ = self.pybulletClient.getBasePositionAndOrientation(self.robot_id)
        endpoint, _ = self.pybulletClient.getBasePositionAndOrientation(end_id)
        distance = np.linalg.norm(np.array(pos) - endpoint)
        return distance < threshold_distance

    def check_collision(self):
        contact_points = self.pybulletClient.getContactPoints(bodyA=self.robot_id)
        return len(contact_points) > 1
