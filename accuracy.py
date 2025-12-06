import pybullet as p
from pybullet_utils import bullet_client
import numpy as np
import os
import json
import nav_sim.util.movement as mv
import os
import matplotlib.pyplot as plt
import os
import numpy as np
import torch
from dataset.preprocessing import load_data_cartesian, TrajDataset, load_data_cartesian2
from torch.utils.data import Dataset, DataLoader
import torch.nn as nn
import torch.optim as optim
from model.trajectron import Trajectron
from argument_parser import args
import json
import dataset.mapping as cxtmap
from dataset.preprocessing import derivative_of


GATHER_PC = False  # Gather point cloud data or just give wall data
EXP_NUM = 75  # Number of experiments to run per process
DETECTION_RANGE = None
GUI = False


def run_nav_experiment(
    trajectron, data, cxt, walls_pos, obstacles, goals, steps, timeStep=1.0 / 100.0
):
    curr_dir = os.path.dirname(os.path.abspath(__file__))
    wheelchair_path = os.path.join(curr_dir, "nav_sim/assets/agent_small.urdf")
    # print(path)

    # Initialize PyBullet
    gui = GUI
    connection_mode = p.GUI if gui else p.DIRECT
    physicsClient = bullet_client.BulletClient(connection_mode)

    physicsClient.setTimeStep(timeStep)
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

    cube_body_ids = []
    merged_walls = {}

    for row in walls_pos:
        x, y = row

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

    # Set initial position and orientation of the ball
    ball_start_orientation = p.getQuaternionFromEuler([0, 0, 0])

    # Create a multi-body (rigid body) for the ball
    ball_mass = 1.0  # Mass of the ball
    ball_radius = 0.25  # Radius of the ball

    start_position = data[0, :2]
    end_position = data[-1, :2]

    wheelchair_id = p.loadURDF(
        wheelchair_path,
        basePosition=[start_position[0], start_position[1], ball_radius],
        baseOrientation=ball_start_orientation,
        globalScaling=10,
    )

    # print(start_position)
    # print(end_position)

    if gui:
        cube_visual_id = p.createVisualShape(
            shapeType=p.GEOM_BOX,
            halfExtents=[0.3, 0.3, 0.3],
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
                baseCollisionShapeIndex=-1,
                basePosition=[obstacle[0], obstacle[1], 0.5],
                baseOrientation=[0, 0, 0, 1],
                flags=p.URDF_ENABLE_CACHED_GRAPHICS_SHAPES,
            )
        )

    traj = data[:8, :2]

    traj3 = np.concatenate([traj, np.full((traj.shape[0], 1), ball_radius)], axis=1)
    res = mv.move2goal(traj3, wheelchair_id, physicsClient)

    if res is None:
        physicsClient.disconnect()
        return False

    ph = 12
    while True:
        pos, _ = p.getBasePositionAndOrientation(wheelchair_id)

        if np.linalg.norm(np.array(pos)[:2] - traj[-1]) > 0.1:
            traj = np.vstack([traj, pos[:2]])

        if np.linalg.norm(np.array(pos)[:2] - end_position) < 0.5:
            break

        first_history_index = torch.LongTensor(np.array([0])).cuda()
        term = traj[-8:, :]
        vel_term = derivative_of(term, dt=timeStep)
        acc_term = derivative_of(vel_term, dt=timeStep)
        x = np.concatenate([term, vel_term, acc_term], axis=1)
        y = x

        std = np.array([3, 3, 2, 2, 1, 1, 2, 2])  # For RTP
        # std = np.array([3, 3, 2, 2, 1, 1]) # For RT

        rel_state = np.zeros_like(x[0])
        rel_state[0:2] = np.array(x)[-1, 0:2]

        x_st = np.where(np.isnan(x), np.array(np.nan), (x - rel_state) / std)
        y_st = np.where(np.isnan(y), np.array(np.nan), y / std)
        x_t = torch.tensor(x, dtype=torch.float).unsqueeze(0).cuda()
        y_t = torch.tensor(y, dtype=torch.float).unsqueeze(0).cuda()
        x_st_t = torch.tensor(x_st, dtype=torch.float).unsqueeze(0).cuda()
        y_st_t = torch.tensor(y_st, dtype=torch.float).unsqueeze(0).cuda()

        cxt = cxtmap.project(walls_pos, obstacles, goals, pos)
        batch = (
            first_history_index,
            x_t,
            y_t,
            x_st_t,
            y_st_t,
            cxt,
        )
        with torch.no_grad():
            predictions = trajectron.predict(
                batch,
                ph,
                num_samples=1,
                z_mode=True,
                gmm_mode=True,
                all_z_sep=False,
                full_dist=False,
            )
        traj = np.vstack([traj, predictions[0, 0, 0]])
        mv.move2pose(
            wheelchair_id,
            [predictions[0, 0, 0, 0], predictions[0, 0, 0, 1], ball_radius],
            physicsClient,
        )

    for j in range(steps):

        first_history_index = torch.LongTensor(np.array([0])).cuda()
        x = data[j : j + 8, :]
        y = data[j + 8 : j + 12, :]
        ph = 12
        std = np.array([3, 3, 2, 2, 1, 1, 2, 2]) # For RTP
        # std = np.array([3, 3, 2, 2, 1, 1]) # For RT

        rel_state = np.zeros_like(x[0])
        rel_state[0:2] = np.array(x)[-1, 0:2]

        x_st = np.where(np.isnan(x), np.array(np.nan), (x - rel_state) / std)
        y_st = np.where(np.isnan(y), np.array(np.nan), y / std)
        x_t = torch.tensor(x, dtype=torch.float).unsqueeze(0).cuda()
        y_t = torch.tensor(y, dtype=torch.float).unsqueeze(0).cuda()
        x_st_t = torch.tensor(x_st, dtype=torch.float).unsqueeze(0).cuda()
        y_st_t = torch.tensor(y_st, dtype=torch.float).unsqueeze(0).cuda()
        batch = (
            first_history_index,
            x_t,
            y_t[..., 2:4],
            x_st_t,
            y_st_t[..., 2:4],
            cxt[j + 8].unsqueeze(0).cuda(),
        )
        with torch.no_grad():
            predictions = trajectron.predict(
                batch,
                ph,
                num_samples=1,
                z_mode=True,
                gmm_mode=True,
                all_z_sep=False,
                full_dist=False,
            )
        traj = np.vstack([traj, predictions[0, 0, 0]])

    traj = np.concatenate([traj, np.full((traj.shape[0], 1), ball_radius)], axis=1)
    res = mv.move2goal(traj, wheelchair_id, physicsClient)
    # Reset experiment
    physicsClient.removeBody(wheelchair_id)
    if gui:
        physicsClient.removeBody(goal_id)
        for obstacle in obstacle_ids:
            physicsClient.removeBody(obstacle)

    physicsClient.disconnect()
    return res is not None


def main():
    if not torch.cuda.is_available() or args.device == "cpu":
        args.device = torch.device("cpu")
    else:
        if torch.cuda.device_count() == 1:
            args.device = "cuda:0"

        args.device = torch.device(args.device)
        torch.cuda.set_device(args.device)

    if args.eval_device is None:
        args.eval_device = torch.device("cpu")

    curr_dir = os.path.dirname(os.path.realpath(__file__))
    args.conf = os.path.join(curr_dir, "config", "config.json")
    # args.conf = os.path.join(curr_dir, "config", "config_copy.json")
    if not os.path.exists(args.conf):
        print("Config json not found!")
    with open(args.conf, "r", encoding="utf-8") as conf_json:
        hyperparams = json.load(conf_json)

    hyperparams["batch_size"] = args.batch_size
    hyperparams["k_eval"] = args.k_eval

    _, testData, target_frequecy, context, walls, goals, obstacles = (
        load_data_cartesian(
            args.data_path,
            10,
            20,
            16,
            test_size=0.05,
        )
    )

    hyperparams["frequency"] = target_frequecy

    trajectron = Trajectron(hyperparams, None, args.device)
    model = torch.load(args.checkpoint)
    trajectron.model.node_modules = model
    trajectron.set_annealing_params()
    max_hl = hyperparams["maximum_history_length"]
    ph = hyperparams["prediction_horizon"]
    trajectron.model.to(args.device)
    trajectron.model.eval()

    success = 0
    total = len(testData)
    for data, cxt, w, g, o in zip(testData, context, walls, goals, obstacles):

        steps = data.shape[0] - 10

        if run_nav_experiment(trajectron, data, cxt, w, o, g, steps):
            success += 1

    print(f"Accuracy: {success}/{total}")
    return


if __name__ == "__main__":
    main()
