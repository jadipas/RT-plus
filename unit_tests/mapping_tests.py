import torch
import numpy as np
import pytest

import sys
import os

# Get the parent directory
parent_dir = os.path.dirname(os.path.realpath(__file__))
parent_dir = os.path.dirname(parent_dir)

# Add the parent directory to sys.path
sys.path.append(parent_dir)

from dataset.mapping import project_point_clouds_to_grids, project, plot_occupancy_grid


# Utility to create a simple trajectory and point cloud
def create_test_data():
    trajectory = torch.tensor([[0.0, 0.0, 0.0], [1.0, 1.0, 0.0]], dtype=torch.float32)
    point_cloud = torch.tensor(
        [[0.5, 0.5, 0.0], [1.5, 1.5, 0.0], [-0.5, -0.5, 0.0]], dtype=torch.float32
    )
    return trajectory, point_cloud


def test_shift_points():
    """
    Test that point clouds are shifted correctly relative to trajectory positions.
    """
    trajectory, point_cloud = create_test_data()
    shifted_points = point_cloud.unsqueeze(0) - trajectory.unsqueeze(1)

    # Comparison: Check if the first trajectory position shifts the points correctly
    expected_shifted_points = torch.tensor(
        [
            [[0.5, 0.5, 0.0], [1.5, 1.5, 0.0], [-0.5, -0.5, 0.0]],
            [[-0.5, -0.5, 0.0], [0.5, 0.5, 0.0], [-1.5, -1.5, 0.0]],
        ],
        dtype=torch.float32,
    )
    assert torch.allclose(shifted_points, expected_shifted_points)


def test_projection_to_grid():
    """
    Test projection of shifted points to 2D grids.
    """
    trajectory, point_cloud = create_test_data()
    grid_size = 16
    grid_scale = 1.0

    grids = project_point_clouds_to_grids(
        point_cloud, trajectory, grid_size=grid_size, grid_scale=grid_scale
    )

    # Comparison: Ensure that the grid size and contents are consistent
    assert grids.size() == (
        2,
        grid_size,
        grid_size,
    )  # (num_trajectory, grid_size, grid_size)
    assert (
        grids.sum() > 0
    )  # At least some values must be non-zero due to point projection


def test_out_of_bounds_handling():
    """
    Ensure that out-of-bounds points do not affect the grid.
    """
    trajectory = torch.tensor([[0.0, 0.0, 0.0]], dtype=torch.float32)
    point_cloud = torch.tensor(
        [[20.0, 20.0, 0.0]], dtype=torch.float32
    )  # Out of bounds
    grid_size = 16
    grid_scale = 1.0

    grids = project_point_clouds_to_grids(
        point_cloud, trajectory, grid_size=grid_size, grid_scale=grid_scale
    )

    # Comparison: Grid should be all zeros since point is out of bounds
    assert torch.all(grids == 0)


def test_multilayer_occupancy_grid():
    """
    Test creation of multi-layer occupancy grids.
    """
    trajectory = torch.tensor([[0.0, 0.0, 0.0]], dtype=torch.float32)
    walls = torch.tensor([[0.5, 0.5, 0.0]], dtype=torch.float32)
    goals = torch.tensor([[1.0, 1.0, 0.0]], dtype=torch.float32)
    obstacles = torch.tensor([[-0.5, -0.5, 0.0]], dtype=torch.float32)
    grid_size = 16
    grid_scale = 1.0

    occupancy_grid = project(
        walls, goals, obstacles, trajectory, size=grid_size, scale=grid_scale
    )

    # Comparison 1: Occupancy grid has 3 layers for walls, goals, and obstacles
    assert occupancy_grid.size() == (1, 3, grid_size, grid_size)

    # Comparison 2: Ensure each class is represented in the appropriate layer
    assert occupancy_grid[0, 0].sum() > 0  # Walls
    assert occupancy_grid[0, 1].sum() > 0  # Goals
    assert occupancy_grid[0, 2].sum() > 0  # Obstacles


def test_projection_with_different_scales():
    """
    Test how projection behaves under different grid scales.
    """
    trajectory, point_cloud = create_test_data()
    grid_size = 16
    small_scale = 0.5
    large_scale = 2.0

    small_scale_grid = project_point_clouds_to_grids(
        point_cloud, trajectory, grid_size=grid_size, grid_scale=small_scale
    )
    large_scale_grid = project_point_clouds_to_grids(
        point_cloud, trajectory, grid_size=grid_size, grid_scale=large_scale
    )

    # Comparison 1: Small scale grid should have more spread-out activation
    assert small_scale_grid.sum() > large_scale_grid.sum()

    # Comparison 2: Both grids should have the same overall dimensions
    assert small_scale_grid.size() == large_scale_grid.size()


def test_occupancy_grid_plot():
    """
    Test the grid plotting function to ensure it completes without errors.
    """
    trajectory, point_cloud = create_test_data()
    grid_size = 16
    grids = project_point_clouds_to_grids(
        point_cloud, trajectory, grid_size=grid_size, grid_scale=1.0
    )

    try:
        plot_occupancy_grid(grids)
    except Exception as e:
        pytest.fail(f"Plotting failed with error: {e}")


def main():
    """
    Main function to run tests for the projection and grid generation code.
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    grid_size = 16
    grid_scale = 1.0

    # Single trajectory point test
    print("Testing single trajectory point...")
    trajectory_single = torch.tensor([[0.0, 0.0, 0.0]], dtype=torch.float32).to(device)
    point_cloud_single = torch.tensor(
        [[2.0, 1.0, 0.0], [-1.0, -1.0, 0.0], [1.0, 1.0, 0.0]], dtype=torch.float32
    ).to(device)

    expected_grid_single = torch.zeros(
        (1, grid_size, grid_size), dtype=torch.float32
    ).to(device)
    # Manually set expected results for known points
    expected_grid_single[0, 10, 9] = 1.0  # Point at (2.0, 1.0)
    expected_grid_single[0, 7, 7] = 1.0  # Point at (1.0, -1.0)
    expected_grid_single[0, 9, 9] = 1.0  # Point at (1.0, 1.0)

    # Compute the result and compare
    grid_single = project_point_clouds_to_grids(
        point_cloud_single,
        trajectory_single,
        grid_size=grid_size,
        grid_scale=grid_scale,
    )
    assert torch.allclose(
        grid_single, expected_grid_single
    ), "Single trajectory point test failed!"
    print("Single trajectory point test passed.")

    # Multiple trajectory points test
    print("Testing multiple trajectory points...")
    trajectory_multiple = torch.tensor(
        [[0.0, 0.0, 0.0], [1.0, 1.0, 0.0]], dtype=torch.float32
    ).to(device)
    point_cloud_multiple = torch.tensor(
        [[0.5, 0.5, 0.0], [1.5, 1.5, 0.0], [-0.5, -0.5, 0.0]], dtype=torch.float32
    ).to(device)

    expected_grid_multiple = torch.zeros(
        (2, grid_size, grid_size), dtype=torch.float32
    ).to(device)
    # Expected for first trajectory point
    expected_grid_multiple[0, 5, 5] = 1.0  # Point at (0.5, 0.5)
    expected_grid_multiple[0, 6, 6] = 1.0  # Point at (1.5, 1.5)
    expected_grid_multiple[0, 4, 4] = 1.0  # Point at (-0.5, -0.5)
    # Expected for second trajectory point
    expected_grid_multiple[1, 4, 4] = 1.0  # (0.5, 0.5) relative to (1, 1)
    expected_grid_multiple[1, 5, 5] = 1.0  # (1.5, 1.5) relative to (1, 1)
    expected_grid_multiple[1, 3, 3] = 1.0  # (-0.5, -0.5) relative to (1, 1)

    # Compute the result and compare
    grid_multiple = project_point_clouds_to_grids(
        point_cloud_multiple,
        trajectory_multiple,
        grid_size=grid_size,
        grid_scale=grid_scale,
    )
    assert torch.allclose(
        grid_multiple, expected_grid_multiple
    ), "Multiple trajectory points test failed!"
    print("Multiple trajectory points test passed.")

    # Multi-layer occupancy grid test
    print("Testing multi-layer occupancy grid...")
    walls = torch.tensor([[0.5, 0.5, 0.0], [1.5, 1.5, 0.0]], dtype=torch.float32).to(
        device
    )
    goals = torch.tensor([[0.0, 1.0, 0.0]], dtype=torch.float32).to(device)
    obstacles = torch.tensor([[-0.5, -0.5, 0.0]], dtype=torch.float32).to(device)

    expected_occupancy_grid = torch.zeros(
        (1, 3, grid_size, grid_size), dtype=torch.float32
    ).to(device)
    # Walls layer
    expected_occupancy_grid[0, 0, 5, 5] = 1.0  # (0.5, 0.5)
    expected_occupancy_grid[0, 0, 6, 6] = 1.0  # (1.5, 1.5)
    # Goals layer
    expected_occupancy_grid[0, 1, 5, 6] = 1.0  # (0.0, 1.0)
    # Obstacles layer
    expected_occupancy_grid[0, 2, 4, 4] = 1.0  # (-0.5, -0.5)

    occupancy_grid = project(
        walls, goals, obstacles, trajectory_single, size=grid_size, scale=grid_scale
    )
    assert torch.allclose(
        occupancy_grid, expected_occupancy_grid
    ), "Multi-layer occupancy grid test failed!"
    print("Multi-layer occupancy grid test passed.")


if __name__ == "__main__":
    main()
