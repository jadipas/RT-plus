import matplotlib.pyplot as plt
import matplotlib.patches as patches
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
from evaluate import visualize_distribution2d, visualize_distribution2d_running


def plot_context(ax, walls, goals, obstacles):
    # Plot walls as 1x1 squares
    for wall in walls:
        square = patches.Rectangle(
            (wall[0] - 0.5, wall[1] - 0.5), 1, 1, color="navy", zorder=1
        )
        ax.add_patch(square)

    # Plot obstacles in a different variation of purple
    for obstacle in obstacles:
        ax.scatter(
            obstacle[0],
            obstacle[1],
            color="darkslateblue",
            marker="H",
            label="Obstacles",
            zorder=1,
        )

    # Plot goals in a variation of green
    for goal in goals:
        ax.scatter(
            goal[0], goal[1], color="limegreen", marker="+", label="Goals", zorder=1
        )


def calculate_trajectory_from_velocity(start_pos, velocities):
    positions = [start_pos]
    for velocity in velocities:
        next_pos = positions[-1] + velocity
        positions.append(next_pos)
    return np.array(positions)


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
    args.conf = os.path.join(curr_dir, "config", "test_config.json")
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
    count = 1
    colorbar = None  # Initialize colorbar variable

    for data, cxt, w, g, o in zip(testData, context, walls, goals, obstacles):
        if count % 13 != 1:
            count += 4
            continue

        ax1 = plt.gca()
        ax1.axis("off")
        ax1.set_aspect("equal")

        plt.ion()

        steps = data.shape[0] - 10
        colorbar = None
        curve = None
        # Calculate the positions from the velocities using your function
        start_pos = data[0, 0:2]
        velocities = data[:, 6:8]  # Assuming these are the velocities

        end = (data[-1, 0], data[-1, 1])

        for j in range(steps):
            ax1.clear()

            plot_context(ax1, w, g, o)

            ax1.scatter(
                end[0],
                end[1],
                color="limegreen",
                marker="o",
                label="FinalGoal",
                zorder=1,
            )

            first_history_index = torch.LongTensor(np.array([0])).cuda()
            x = data[j : j + 8, :]
            y = data[j + 8 : j + 12, :]
            ph = 12
            cuinpt = calculate_trajectory_from_velocity(
                x[-1, :2], velocities[j + 8 : j + 12]
            )
            std = np.array([3, 3, 2, 2, 1, 1, 2, 2])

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
                y_dist, predictions = trajectron.predict(
                    batch,
                    num_samples=1,
                    z_mode=False,
                    gmm_mode=True,
                    all_z_sep=False,
                    full_dist=True,
                    dist=True,
                    ph=12,
                )

            vis_data = data[: j + 8, :2]
            ax1.plot(cuinpt[:, 0], cuinpt[:, 1], "orange", zorder=2)
            ax1.plot(vis_data[:, 0], vis_data[:, 1], "green")
            ax1.scatter(vis_data[::2, 0], vis_data[::2, 1], s=5, c="green", zorder=2)
            vis_pred = predictions[0]
            vis_pred = np.concatenate(
                (data[j + 7 : j + 8, :2].reshape(1, 1, 2), vis_pred), axis=1
            )
            if curve is not None:
                curve.remove()
            current_position = vis_data[-1]
            colorbar = visualize_distribution2d(
                ax1, y_dist, current_position, colorbar=colorbar
            )
            (curve,) = ax1.plot(vis_pred[0, :, 0], vis_pred[0, :, 1], "red", zorder=2)

            plt.pause(0.01)
            plt.ioff()

            plt.show()
            plt.savefig(f"./output/trajectory_{count}_{j}.png")
    return


if __name__ == "__main__":
    main()
