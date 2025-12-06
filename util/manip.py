import numpy as np
import matplotlib.pyplot as plt
import os
import errno

def euclidean_distance(p1, p2):
    """
    Compute the euclidean distance between two points.
    """
    return np.linalg.norm(np.array(p1) - np.array(p2))

def aggregate_points(rooms, walls=None, obstacles=None):
    """
    Aggregate all points in rooms, walls, and obstacles into a single list.
    """
    valid = []
    for room in rooms:
        # print(rooms[str(room)])
        valid.extend(rooms[str(room)])

    invalid = []
    if walls is not None:
        invalid.extend(walls)
    if obstacles is not None:
        for obstacle in obstacles:
            invalid.extend(obstacle)

    return valid, invalid


def mkdir_p(path):
    try:
        os.makedirs(path)
    except OSError as exc:  # Python >2.5
        if exc.errno == errno.EEXIST and os.path.isdir(path):
            pass
        else:
            raise


def parse_matrix(filename):
    """
    Parse a matrix from a file.
    """
    with open(filename, 'r') as f:
        lines = f.readlines()
        width, height, _ = lines[-1].strip().split(",")
        matrix = np.zeros((int(height)+1, int(width)+1))
        for line in lines:
            x, y, value = line.strip().split(',')
            if value == '1':
                matrix[int(y), int(x)] = 1
    # plt.imshow(matrix, cmap='gray')
    # plt.show()
    return matrix

def random_obstacles_from_grid(grid, valid_points, start, goal, min_num=3, max_num=6, radius=2):
    """
    Generate random obstacles on the grid.
    """
    obstacles = []
    num_obstacles = np.random.randint(min_num, max_num)

    try:
        valid_points.remove(start)
    except:
        pass
    
    try:
        valid_points.remove(goal)
    except:
        pass

    start = (int(start[0]), int(start[1]))
    goal = (int(goal[0]), int(goal[1]))

    for _ in range(num_obstacles):
        idx = np.random.randint(0, len(valid_points))
        y, x, z = valid_points.pop(idx)

        if euclidean_distance(start, (y, x)) <= (radius) or euclidean_distance(goal, (y, x)) <= (radius):
            continue
        
        obstacles.append((y,x,z))
        x = int(x)
        y = int(y)

        # Get all neighbors in a radius to set as an obstacle
        neighbors = set()
        for i in range(-radius, radius+1):
            for j in range(-radius+1, radius):
                neighbors.add((x+j, y+i))

        for x, y in neighbors:
            if x >= grid.shape[1] or y >= grid.shape[0] or x < 0 or y < 0:
                continue
            try:
                valid_points.remove((y+0.5, x+0.5, z))
            except:
                pass

            grid[y, x] = 1

    return obstacles

def add_noise(trajectory, noise_std = 0.1):
    """
    Add noise to a trajectory.
    """
    return trajectory + np.random.normal(0, noise_std, trajectory.shape)