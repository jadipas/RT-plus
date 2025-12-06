import numpy as np
import torch
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D


def project_point_clouds_to_grids(
    point_clouds,
    trajectory_positions,
    grid_size=16,
    grid_scale=1.0,
    kernel_type="bilinear",
    sigma=1.0,
    kernel_radius=None,
):
    """
    Projects point clouds onto 2D grids relative to their respective trajectory positions using PyTorch.

    Parameters:
      point_clouds: Tensor of shape (num_points, dims) with dims==3 or 2.
      trajectory_positions: Tensor of shape (num_positions, dims).
      grid_size: size of the grid.
      grid_scale: scale factor to convert point coordinates into grid coordinates.
      kernel_type: 'bilinear' (default) or 'gaussian'. If 'gaussian', a broader kernel is applied.
      sigma: standard deviation for the Gaussian kernel.
      kernel_radius: radius for the Gaussian kernel window (if None, set to int(3*sigma)).

    Returns:
      grids: Tensor of shape (num_positions, grid_size, grid_size) with the projected occupancy.
    """
    num_points = point_clouds.size(0)
    num_positions = trajectory_positions.size(0)

    # Shift point cloud coordinates to make each trajectory position the origin.
    shifted_points = point_clouds.unsqueeze(0) - trajectory_positions.unsqueeze(1)

    if shifted_points.shape[-1] == 3:
        # Project the points onto the XY plane (discard Z)
        projected_points = shifted_points[:, :, :2]
    else:
        projected_points = shifted_points

    # Scale and shift points to grid coordinates
    grid_points = projected_points / grid_scale + grid_size // 2

    # For bilinear interpolation, we use the floor and fractional parts.
    base = torch.floor(grid_points).long()
    frac = grid_points - base

    # Initialize the occupancy grids.
    grids = torch.zeros(
        (num_positions, grid_size, grid_size),
        dtype=torch.float32,
        device=point_clouds.device,
    )

    if kernel_type == "bilinear":
        # Compute bilinear weights for the four neighbors.
        w00 = (1 - frac[:, :, 0]) * (1 - frac[:, :, 1])
        w01 = (1 - frac[:, :, 0]) * frac[:, :, 1]
        w10 = frac[:, :, 0] * (1 - frac[:, :, 1])
        w11 = frac[:, :, 0] * frac[:, :, 1]

        # Helper function to scatter-add weighted values into the grid.
        def scatter_add_grid(grids, base, weights, offsets):
            idx = base + offsets
            mask = (
                (idx[:, :, 0] >= 0)
                & (idx[:, :, 0] < grid_size)
                & (idx[:, :, 1] >= 0)
                & (idx[:, :, 1] < grid_size)
            )
            idx = idx[mask]
            weights = weights[mask]
            idx = idx[:, 0] * grid_size + idx[:, 1]  # Convert 2D indices to 1D indices

            flat_grids = grids.view(num_positions, -1)
            weights_expanded = weights.unsqueeze(0).expand(num_positions, -1)
            flat_grids.scatter_add_(1, idx.expand(num_positions, -1), weights_expanded)

        scatter_add_grid(
            grids, base, w00, torch.tensor([0, 0], device=point_clouds.device)
        )
        scatter_add_grid(
            grids, base, w01, torch.tensor([0, 1], device=point_clouds.device)
        )
        scatter_add_grid(
            grids, base, w10, torch.tensor([1, 0], device=point_clouds.device)
        )
        scatter_add_grid(
            grids, base, w11, torch.tensor([1, 1], device=point_clouds.device)
        )

    elif kernel_type == "gaussian":
        # Use a Gaussian kernel to spread the influence over a broader neighborhood.
        if kernel_radius is None:
            kernel_radius = int(3 * sigma)  # typical 3-sigma window
        # Create a grid of offsets over the window.
        offsets_range = torch.arange(
            -kernel_radius, kernel_radius + 1, device=point_clouds.device
        )
        # Use meshgrid with explicit indexing.
        grid_offsets = torch.stack(
            torch.meshgrid(offsets_range, offsets_range, indexing="ij"), dim=-1
        )
        grid_offsets = grid_offsets.view(-1, 2)  # shape (n_offsets, 2)

        # Compute candidate indices for each point.
        # base has shape (num_positions, num_points, 2) and we add offsets of shape (n_offsets,2)
        candidate_idx = base.unsqueeze(2) + grid_offsets.unsqueeze(0).unsqueeze(
            0
        )  # (num_positions, num_points, n_offsets, 2)

        # Compute Gaussian weights.
        # The continuous coordinate is grid_points = base + frac. So the difference is (candidate_idx - grid_points)
        # Note: candidate_idx is integer-valued; the difference equals (grid_offsets - frac).
        diff = grid_offsets.unsqueeze(0).unsqueeze(0) - frac.unsqueeze(
            2
        )  # (num_positions, num_points, n_offsets, 2)
        weights_gaussian = torch.exp(
            -(diff**2).sum(dim=-1) / (2 * sigma**2)
        )  # (num_positions, num_points, n_offsets)

        # Filter out indices that fall outside the grid.
        valid_mask = (
            (candidate_idx[..., 0] >= 0)
            & (candidate_idx[..., 0] < grid_size)
            & (candidate_idx[..., 1] >= 0)
            & (candidate_idx[..., 1] < grid_size)
        )

        # Flatten valid indices and corresponding weights.
        nonzero = valid_mask.nonzero(
            as_tuple=False
        )  # (n_valid, 3) where dims: [pos, point, offset]
        # Get corresponding candidate indices.
        valid_candidate_idx = candidate_idx[valid_mask]  # (n_valid, 2)
        # Compute 1D grid indices.
        flat_indices = (
            valid_candidate_idx[:, 0] * grid_size + valid_candidate_idx[:, 1]
        )  # (n_valid,)
        # Corresponding weights.
        valid_weights = weights_gaussian[valid_mask]  # (n_valid,)
        # Get the trajectory position index for each valid candidate.
        pos_idx = nonzero[:, 0]

        # Scatter-add the contributions.
        flat_grids = grids.view(num_positions, -1)
        flat_grids.index_put_((pos_idx, flat_indices), valid_weights, accumulate=True)

    else:
        raise ValueError(f"Unknown kernel_type: {kernel_type}")

    return grids


def project(
    walls,
    goals,
    obstacles,
    trajectory,
    size=11,
    scale=1.0,
    kernel_type="gaussian",
    sigma=1.0,
    kernel_radius=None,
):
    """
    Projects the walls, goals, and obstacles onto 2D grids relative to the trajectory positions using PyTorch.

    Parameters:
      walls, goals, obstacles: point clouds (Tensor) with shape (num_points, dims)
      trajectory: trajectory positions (Tensor) with shape (num_positions, dims)
      size: grid size
      scale: grid scale (resolution)
      kernel_type: interpolation kernel to use ('bilinear' or 'gaussian')
      sigma: Gaussian sigma (if using gaussian kernel)
      kernel_radius: Gaussian kernel radius (if using gaussian kernel)

    Returns:
      occupancy_grid: Tensor of shape (len(trajectory), 3, size, size)
    """
    occupancy_grid = torch.zeros(
        (len(trajectory), 3, size, size), dtype=torch.float32, device=trajectory.device
    )

    wgrids = project_point_clouds_to_grids(
        walls,
        trajectory,
        grid_size=size,
        grid_scale=scale,
        kernel_type=kernel_type,
        sigma=sigma,
        kernel_radius=kernel_radius,
    )
    ggrids = project_point_clouds_to_grids(
        goals,
        trajectory,
        grid_size=size,
        grid_scale=scale,
        kernel_type=kernel_type,
        sigma=sigma,
        kernel_radius=kernel_radius,
    )
    ogrids = project_point_clouds_to_grids(
        obstacles,
        trajectory,
        grid_size=size,
        grid_scale=scale,
        kernel_type=kernel_type,
        sigma=sigma,
        kernel_radius=kernel_radius,
    )

    occupancy_grid[:, 0] = wgrids
    occupancy_grid[:, 1] = ggrids
    occupancy_grid[:, 2] = ogrids

    # Optionally, you could plot the occupancy grid here.
    # plot_occupancy_grid(occupancy_grid, num_classes=3)

    return occupancy_grid


## Example code


def outline_area_3d(corners, num_points_per_side, height_range):
    """
    Outline a 3D rectangular area defined by corners with points, including height variability.
    The x and y coordinates are rounded so that they are integers, ensuring the points fall exactly in grid squares.

    :param corners: List of corner points [(x1, y1), (x2, y2), ...].
    :param num_points_per_side: Number of points to distribute along each side.
    :param height_range: Tuple (min_height, max_height) defining the range of heights for the points.
    :return: Array of points outlining the area with height variability.
    """
    points = []

    # Loop over each pair of consecutive corners
    for i in range(len(corners)):
        start_corner = np.array(corners[i])
        end_corner = np.array(
            corners[(i + 1) % len(corners)]
        )  # Wrap around to the first corner

        # Sample linearly between the corners
        x_values = np.linspace(start_corner[0], end_corner[0], num_points_per_side)
        y_values = np.linspace(start_corner[1], end_corner[1], num_points_per_side)
        # Round x and y to force integer coordinates (ensuring the point falls in the center of a grid square)
        x_values = np.rint(x_values).astype(int)
        y_values = np.rint(y_values).astype(int)

        # Generate random heights (remains continuous)
        z_values = np.random.uniform(
            height_range[0], height_range[1], num_points_per_side
        )

        for x, y, z in zip(x_values, y_values, z_values):
            points.append([x, y, z])

    return np.array(points)


def plot_occupancy_grid(occupancy_grid, num_classes=3):
    """
    Plots the occupancy grid using imshow with a specified colormap.

    :param occupancy_grid: The tensor representing the occupancy grid.
    :param num_classes: The number of classes (e.g., walls, goals, obstacles).
    """
    for i in range(occupancy_grid.size(0)):
        plt.figure()
        plt.imshow(
            occupancy_grid[i].permute(1, 2, 0).cpu().numpy(),
            cmap="jet",
            vmin=0,
            vmax=num_classes,
        )
        plt.title(f"2D Occupancy Grid for Position {i}")
        plt.xlabel("X")
        plt.ylabel("Y")
        plt.colorbar(label="Class")
        plt.savefig(f"2d_projected_grid_{i}.png")  # Save each 2D grid slice
        plt.show()


if __name__ == "__main__":
    # Define corners of the area (e.g., a rectangle)
    corridor_corners = [(0, 0), (0, 16), (1, 0), (1, 16)]
    intersection_corners = [(12, 0), (16, 0), (16, 6), (12, 6)]

    # Number of points along each side
    num_points_per_side = 50  # Increase for more density

    # Define the height range for the 3D outline
    height_range = (0, 1)  # Points can range from height 0 to 1

    # Generate points outlining the corridor and intersection with height variability
    corridor_outline = outline_area_3d(
        corridor_corners, num_points_per_side, height_range
    )
    intersection_outline = outline_area_3d(
        intersection_corners, num_points_per_side, height_range
    )

    # Combine the outlines into a single array
    walls = np.vstack((corridor_outline, intersection_outline))

    # Define the bounds for the obstacle
    obstacle_bounds = {
        "x_min": 12,
        "x_max": 13,
        "y_min": 12,
        "y_max": 13,
        "z_min": 0,
        "z_max": 1,
    }

    # Generate points for the obstacle within the defined area
    num_obstacle_points = 50  # Define how dense the obstacle should be
    obstacle_x = np.random.uniform(
        obstacle_bounds["x_min"], obstacle_bounds["x_max"], num_obstacle_points
    )
    obstacle_y = np.random.uniform(
        obstacle_bounds["y_min"], obstacle_bounds["y_max"], num_obstacle_points
    )
    obstacle_z = np.random.uniform(
        obstacle_bounds["z_min"], obstacle_bounds["z_max"], num_obstacle_points
    )
    obstacle = np.column_stack((obstacle_x, obstacle_y, obstacle_z))

    # Define the bounds for the goal
    goal_bounds = {
        "x_min": 5,
        "x_max": 6,
        "y_min": 6,
        "y_max": 7,
        "z_min": 0,
        "z_max": 1,
    }

    # Generate points for the goal within the defined area
    num_goal_points = 50  # Define how dense the goal should be
    goal_x = np.random.uniform(
        goal_bounds["x_min"], goal_bounds["x_max"], num_goal_points
    )
    goal_y = np.random.uniform(
        goal_bounds["y_min"], goal_bounds["y_max"], num_goal_points
    )
    goal_z = np.random.uniform(
        goal_bounds["z_min"], goal_bounds["z_max"], num_goal_points
    )
    goal = np.column_stack((goal_x, goal_y, goal_z))

    # Define the agent's position
    agent_position = np.array([8.0, 8.0, 0.5])  # Example position

    # Convert to tensors and move to GPU if available
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    walls_tensor = torch.tensor(walls, dtype=torch.float32).to(device)
    obstacle_tensor = torch.tensor(obstacle, dtype=torch.float32).to(device)
    goal_tensor = torch.tensor(goal, dtype=torch.float32).to(device)
    agent_tensor = torch.tensor(agent_position, dtype=torch.float32).to(device)

    # Create a fake trajectory position for projection (this can be adjusted as needed)
    trajectory = torch.tensor([agent_position], dtype=torch.float32).to(device)

    # Project the 3D point clouds to 2D grids
    occupancy_grid = project(
        walls_tensor, goal_tensor, obstacle_tensor, trajectory, size=128, scale=0.125
    )

    # Visualize the original 3D point clouds
    fig = plt.figure()
    ax = fig.add_subplot(111, projection="3d")

    # Set the fixed grid limits
    ax.set_xlim([0, 16])
    ax.set_ylim([0, 16])
    ax.set_zlim([0, 1])

    ax.scatter(
        walls_tensor[:, 0].cpu(),
        walls_tensor[:, 1].cpu(),
        walls_tensor[:, 2].cpu(),
        color="red",
        label="Walls",
    )
    ax.scatter(
        obstacle_tensor[:, 0].cpu(),
        obstacle_tensor[:, 1].cpu(),
        obstacle_tensor[:, 2].cpu(),
        color="blue",
        label="Obstacle",
    )
    ax.scatter(
        goal_tensor[:, 0].cpu(),
        goal_tensor[:, 1].cpu(),
        goal_tensor[:, 2].cpu(),
        color="green",
        label="Goal",
    )

    # Plot the agent's position
    ax.scatter(
        agent_tensor[0].cpu(),
        agent_tensor[1].cpu(),
        agent_tensor[2].cpu(),
        color="violet",
        s=100,  # Size of the marker
        label="Agent",
    )

    # Label axes
    ax.set_xlabel("X Axis")
    ax.set_ylabel("Y Axis")
    ax.set_zlabel("Z Axis")

    # Set the aspect ratio to be equal
    ax.set_box_aspect([16, 16, 1])

    ax.set_title("3D Outlined Area with Obstacle, Goal, and Agent")
    ax.legend()
    plt.savefig("3d_outlined_area_with_obstacle_goal_and_agent.png")  # Save the 3D plot
    plt.show()

    plot_occupancy_grid(occupancy_grid, num_classes=3)
