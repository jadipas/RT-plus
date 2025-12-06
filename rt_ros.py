#!/usr/bin/env python3
import rospy
from std_msgs.msg import Float32MultiArray
from geometry_msgs.msg import Vector3
import numpy as np
import torch
from model.trajectron import Trajectron
from argument_parser import args
import json
import os
from human_ws.msg import EnvironmentData, ModelData
import util.mapping as cxtmap
from util.misc import transform, derivatives_of
import time

from util.debug_memory import print_gpu_memory_state, memory_cleanup, trace_memory_usage


class RT_Node:
    def __init__(self, grid_size=16, dt=0.1):

        # Initialize model

        self.model = self.load_model()
        self.walls = None
        self.goals = None
        self.obstacles = None
        self.user_velocity = None
        self.past_trajectory = None
        self.grid_size = grid_size
        self.tr_num = 1
        self.dt = dt
        self.use_input = True
        self.times = []

        # Initialize ROS node
        rospy.init_node("rt_node")

        # Subscribers for user input, context grid, and past robot dynamics
        rospy.Subscriber("environment_dynamics", EnvironmentData, self.input_callback)

        # Publisher for model predictions
        self.prediction_pub = rospy.Publisher(
            "predicted_velocities", ModelData, queue_size=1
        )

    def load_model(self, target_frequency=20):
        # Load model and config
        curr_dir = os.path.dirname(os.path.realpath(__file__))
        args.conf = os.path.join(
            curr_dir,
            "config",
            "test_config.json",
        )
        with open(args.conf, "r", encoding="utf-8") as conf_json:
            hyperparams = json.load(conf_json)

        hyperparams["frequency"] = target_frequency
        model = Trajectron(hyperparams, None, args.device)
        loaded_model = torch.load(args.checkpoint)
        model.model.node_modules = loaded_model
        model.model.to(args.device)
        model.model.eval()

        return model

    def input_callback(self, msg):
        # print("Received mesage: ", msg)

        self.times.append(time.time())
        self.walls = torch.tensor(
            [(vector.x, vector.y, vector.z) for vector in msg.walls],
            dtype=torch.float32,
        )[:, :2]

        # Unpack goals
        self.goals = torch.tensor(
            [(vector.x, vector.y, vector.z) for vector in msg.goals],
            dtype=torch.float32,
        )[:, :2]

        # Unpack obstacles
        self.obstacles = (
            torch.tensor(
                [(vector.x, vector.y, vector.z) for vector in msg.obstacles],
                dtype=torch.float32,
            )[:, :2]
            if msg.obstacles
            else torch.tensor([(-999, -999)], dtype=torch.float32)
        )

        # Unpack past_trajectory
        self.past_trajectory = np.array(
            [(vector.x, vector.y, vector.z) for vector in msg.past_trajectory],
            dtype=np.dtype(float),
        )[:, :2]

        # Unpack current_velocity
        self.user_velocity = np.array(
            [(vector.x, vector.y, vector.z) for vector in msg.user_velocities],
            dtype=np.dtype(float),
        )[:, :2]

        # print("Received input data")
        # print("Walls: ", self.walls.shape)
        # print("Goals: ", self.goals.shape)
        # print("Obstacles: ", self.obstacles.shape)
        # print("Past: ", self.past_trajectory.shape)
        # print("User: ", self.user_velocity)
        # print("Time to process: ", time.time() - start, " for ", len(self.past_trajectory), " points")
        self.times.append(time.time())
        if len(self.past_trajectory) == 8:
            self.run_prediction()

    def run_prediction(self):
        memory_cleanup()  # Clean up before prediction

        if (
            self.walls is None
            or self.goals is None
            or self.obstacles is None
            or self.user_velocity is None
            or self.past_trajectory is None
        ):
            return

        # start = time.time()
        # Prepare input batch for model
        input_batch = self.prepare_input_batch()
        self.times.append(time.time())
        # print("Time to prepare input: ", time.time() - start)

        # start = time.time()
        # Run model prediction
        with torch.no_grad():
            _, predictions = self.model.predict_velocities(
                input_batch,
                num_samples=1,
                z_mode=False,
                gmm_mode=True,
                all_z_sep=False,
                full_dist=True,
                dist=True,
                ph=12,
            )
        self.times.append(time.time())
        # print("Time to predict: ", time.time() - start)
        # start = time.time()
        # Process predictions.
        pred_data = predictions[0][0]  # Pred_data has shape (ph, 2)

        # Process predictions and publish
        model_data = ModelData()

        # Convert walls, goals, and obstacles to Vector3 messages
        model_data.predictions = [
            Vector3(x=x, y=y, z=0) for x, y in pred_data
        ]  # z=0 for 2D and send the entirety of the prediction steps
        self.prediction_pub.publish(model_data)

        self.walls = None
        self.goals = None
        self.obstacles = None
        self.user_velocity = None
        self.past_trajectory = None

        self.times.append(time.time())
        # print("Time to publish: ", time.time() - start)
        # print("Total time: ", time.time() - self.start)
        times = [self.times[i] - self.times[i - 1] for i in range(1, len(self.times))]
        print("Input process time: ", times[0])
        print("Batch process time: ", times[1])
        print("Prediction process time: ", times[2])
        print("Publish process time: ", times[3])
        print("Total time: ", self.times[-1] - self.times[0])
        self.times = []

    def prepare_input_batch(self):
        # Standardize and batch inputs for Trajectron; customize based on your data shapes
        term_ori = self.past_trajectory
        term_input = self.user_velocity
        t_ori = torch.tensor(term_ori, dtype=torch.float32)
        term_context = cxtmap.project(
            self.walls,
            self.goals,
            self.obstacles,
            t_ori[-1].reshape(1, -1),
            size=self.grid_size,
        )
        # print("term_context: ", term_context.shape)

        for tr in range(0, self.tr_num):
            term = transform(term_ori, tr)
            vel_term = derivatives_of(term, dt=self.dt)
            acc_term = derivatives_of(vel_term, dt=self.dt)

            if self.use_input:
                term = np.concatenate((term, vel_term, acc_term, term_input), axis=-1)
            else:
                term = np.concatenate((term, vel_term, acc_term), axis=-1)

        x = torch.tensor(term, dtype=torch.float32).unsqueeze(0)
        if self.use_input:
            std = torch.tensor([3, 3, 2, 2, 1, 1, 2, 2], dtype=torch.float32)
        else:
            std = torch.tensor([3, 3, 2, 2, 1, 1], dtype=torch.float32)

        rel_state = torch.zeros_like(x[0])
        rel_state[0:3] = x[-1, 0:3]

        x_st = torch.where(
            torch.isnan(x),
            torch.tensor(float("nan"), dtype=torch.float32),
            (x - rel_state) / std,
        )

        cxt = term_context.to(args.device)

        x = x.to(args.device)
        x_st = x_st.to(args.device)

        return (torch.tensor([0]), x, None, x_st, None, cxt)

    def spin(self):
        rospy.spin()


if __name__ == "__main__":
    try:
        node = RT_Node()
        node.spin()
    except rospy.ROSInterruptException:
        pass
