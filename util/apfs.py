import random
import numpy as np
import matplotlib.pyplot as plt


class ArtificialPotentialField():

    def __init__(self, goal=[40,40], walls=[(5,7), (15, 10)], obstacles = [(39,39)], seek_points = np.array([[0,0]]), visualize=False):
        self.x = np.arange(-0, 50, 1)
        self.y = np.arange(-0, 50, 1)
        self.goal = goal
        self.obstacles = obstacles
        self.walls = walls
        s = 1
        r = 0.7
        obs_s = 2
        obs_r = 0.7
        self.seek_points = seek_points
        self.X, self.Y = np.meshgrid(self.x, self.y)

        if visualize: fig, ax = plt.subplots(figsize=(10, 10))
        delx, dely = self.add_goal(self.X, self.Y, 2*s, r/2, self.goal)

        if visualize: self.plot_graph(self.X, self.Y, delx, dely, "Goal", fig, ax, self.goal, r, 0, "b")

        for j in range(len(self.obstacles)):
            delx, dely, loc, r = self.add_obstacle(self.X, self.Y, delx, dely, obs_s, obs_r, self.obstacles[j])
            if visualize: self.plot_graph(self.X, self.Y, delx, dely, "Obstacle", fig, ax, loc, r, j + 1, "m")
        
        for j in range(len(self.walls)):
            delx, dely, loc, r = self.add_obstacle(self.X, self.Y, delx, dely, s, r, self.walls[j])
            if visualize: self.plot_graph(self.X, self.Y, delx, dely, "Wall", fig, ax, loc, r, j + 1, "r")

        if visualize:
            ax.streamplot(
                self.X,
                self.Y,
                delx,
                dely,
                start_points=self.seek_points,
                linewidth=4,
                cmap="autu",
            )

        self.path = self.trace_path( self.X, self.Y, delx, dely, seek_points[-1], step_size=1)
        if visualize: 
            ax.plot(self.path[:, 0], self.path[:, 1], color="red")
            plt.show()

    def add_goal(self, X, Y, s, r, loc):

        delx = np.zeros_like(X)
        dely = np.zeros_like(Y)
        for i in range(len(self.x)):
            for j in range(len(self.y)):

                d = np.sqrt((loc[0] - X[i][j]) ** 2 + (loc[1] - Y[i][j]) ** 2)
                # print(f"{i} and {j}")
                theta = np.arctan2(loc[1] - Y[i][j], loc[0] - X[i][j])
                if d < r:
                    delx[i][j] = 0
                    dely[i][j] = 0
                elif d > r + s:
                    delx[i][j] = 50 * s * np.cos(theta)
                    dely[i][j] = 50 * s * np.sin(theta)
                else:
                    delx[i][j] = 50 * (d - r) * np.cos(theta)
                    dely[i][j] = 50 * (d - r) * np.sin(theta)
        return delx, dely

    def plot_graph(
        self, X, Y, delx, dely, obj, fig, ax, loc, r, i, color, start_goal=np.array([[0, 0]])
    ):

        ax.quiver(X, Y, delx, dely)
        ax.add_patch(plt.Circle(loc, r, color=color))
        ax.set_title(f"Robot path with {i} obstacles ")
        ax.annotate(obj, xy=loc, fontsize=10, ha="center")
        return ax

    def add_obstacle(self, X, Y, delx, dely, s, r, obstacle):

        # generating random location of the obstacle

        for i in range(len(self.x)):
            for j in range(len(self.y)):

                d_goal = np.sqrt((self.goal[0] - X[i][j]) ** 2 + ((self.goal[1] - Y[i][j])) ** 2)
                d_obstacle = np.sqrt(
                    (obstacle[0] - X[i][j]) ** 2 + (obstacle[1] - Y[i][j]) ** 2
                )
                # print(f"{i} and {j}")
                theta_goal = np.arctan2(self.goal[1] - Y[i][j], self.goal[0] - X[i][j])
                theta_obstacle = np.arctan2(obstacle[1] - Y[i][j], obstacle[0] - X[i][j])
                if d_obstacle < r:
                    delx[i][j] = -1 * np.sign(np.cos(theta_obstacle)) * 5 + 0
                    dely[i][j] = -1 * np.sign(np.cos(theta_obstacle)) * 5 + 0
                elif d_obstacle > r + s:
                    delx[i][j] += 0 - (50 * s * np.cos(theta_goal))
                    dely[i][j] += 0 - (50 * s * np.sin(theta_goal))
                elif d_obstacle < r + s:
                    delx[i][j] += -150 * (s + r - d_obstacle) * np.cos(theta_obstacle)
                    dely[i][j] += -150 * (s + r - d_obstacle) * np.sin(theta_obstacle)
                if d_goal < r + s:
                    if delx[i][j] != 0:
                        delx[i][j] += 50 * (d_goal - r) * np.cos(theta_goal)
                        dely[i][j] += 50 * (d_goal - r) * np.sin(theta_goal)
                    else:

                        delx[i][j] = 50 * (d_goal - r) * np.cos(theta_goal)
                        dely[i][j] = 50 * (d_goal - r) * np.sin(theta_goal)

                if d_goal > r + s:
                    if delx[i][j] != 0:
                        delx[i][j] += 50 * s * np.cos(theta_goal)
                        dely[i][j] += 50 * s * np.sin(theta_goal)
                    else:

                        delx[i][j] = 50 * s * np.cos(theta_goal)
                        dely[i][j] = 50 * s * np.sin(theta_goal)
                if d_goal < r:
                    delx[i][j] = 0
                    dely[i][j] = 0

        return delx, dely, obstacle, r

    def trace_path(self, X, Y, delx, dely, start_point, num_steps=1000, step_size=0.01, tolerance=1):
        path = [start_point]
        for _ in range(num_steps):
            x, y = path[-1]
            i = np.argmin(np.abs(X[0,:] - x))
            j = np.argmin(np.abs(Y[:,0] - y))
            dx = delx[j, i]
            dy = dely[j, i]
            magnitude = np.sqrt(dx**2 + dy**2)
            next_point = (x + step_size * dx / magnitude, y + step_size * dy / magnitude)
            path.append(next_point)

            # Calculate the distance to the goal
            distance_to_goal = np.sqrt((next_point[0] - self.goal[0])**2 + (next_point[1] - self.goal[1])**2)

            # If the distance to the goal is less than the tolerance, break the loop
            if distance_to_goal < tolerance:
                break

        return np.array(path)

# ArtificialPotentialField()
