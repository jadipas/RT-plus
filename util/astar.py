import heapq
import matplotlib.pyplot as plt
import numpy as np
from scipy.spatial.distance import cdist

class Astar():
    def __init__(self, grid, start, goal, limit=10000):
        self.limit = limit
        self.grid = np.array(grid)
        self.start = start
        self.goal = goal
        self.heuristic = self.manhattan
        self.open_set = []
        self.closed_set = []
        self.came_from = {}
        self.g_score = {start: 0}
        self.f_score = {start: self.heuristic(start, goal)}
        self.path = None
        heapq.heappush(self.open_set, (self.f_score[start], start))

    def eucledian(self, a, b):
        return np.linalg.norm(np.array(a) - np.array(b))

    def manhattan(self, a, b):
        return cdist([a], [b], metric="cityblock")

    def hamming(self, a, b):
        dist = cdist([a], [b], metric="cityblock")
        sx = max(a[0], b[0])
        ex = min(a[0], b[0])
        sy = max(a[1], b[1])
        ey = min(a[1], b[1])
        paths = []  # record the bit sequence of the path
        for i in range(ex, sx):
            paths.append(self.grid[i, a[1]])

        for i in range(ey, sy):
            paths.append(self.grid[a[0], i])

        dist += cdist([paths], np.ones_like([paths]), metric="hamming")*len(paths)
        return dist

    def reconstruct_path(self, current):
        total_path = [current]
        while current in self.came_from:
            current = self.came_from[current]
            total_path.append(current)
        return total_path

    def neighbors(self, current):
        final = []
        x, y = current
        neighbors = [(x-1, y), (x+1, y), (x, y-1), (x, y+1)]
        for neighbor in neighbors:
            if neighbor[0] < 0 or neighbor[0] >= self.grid.shape[0] or neighbor[1] < 0 or neighbor[1] >= self.grid.shape[1]:
                continue
            if self.grid[neighbor] == 1:
                continue
            final.append(neighbor)
        return final

    def search(self):
        while self.open_set and self.limit > 0:
            current = heapq.heappop(self.open_set)[1]
            self.limit -= 1
            if current == self.goal:
                self.path = self.reconstruct_path(current)
                return np.array(self.path)
            self.closed_set.append(current)
            for neighbor in self.neighbors(current):
                tentative_g_score = self.g_score[current] + 1
                if neighbor in self.closed_set and tentative_g_score >= self.g_score.get(neighbor, 0):
                    continue
                if neighbor not in self.closed_set or tentative_g_score < self.g_score.get(neighbor, 0):
                    self.came_from[neighbor] = current
                    self.g_score[neighbor] = tentative_g_score
                    self.f_score[neighbor] = tentative_g_score + self.heuristic(neighbor, self.goal)
                    if neighbor not in self.open_set:
                        heapq.heappush(self.open_set, (self.f_score[neighbor], neighbor))
        return None

    def plot_graph(self, filename=None):
        grid = np.copy(self.grid)

        sx, sy = self.start
        ex, ey = self.goal
        grid[int(sx),int(sy)] = 0.2
        grid[int(ex),int(ey)] = 0.8
        if self.path is not None:
            for x, y in self.path[1:-1]:
                grid[int(x),int(y)] = 0.5

        plt.imshow(grid, cmap='gray')
        if filename is not None:
            plt.savefig(filename)
        else:
            plt.show()
