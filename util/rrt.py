# https://github.com/riley-knox/RRT/blob/master/RRT.py
import numpy as np
import matplotlib.pyplot as plt


class Node:
    def __init__(self, x, y) -> None:
        self.x = x
        self.y = y
        self.parent = None

    def __str__(self) -> str:
        return f"({self.x}, {self.y})"


class RRT:
    def __init__(self, start, goal, obstacles) -> None:
        self.goal = Node(goal[0], goal[1])
        self.obstacles = []
        self.start = Node(start[0], start[1])
        self.limit = 4096
        self.exists = True
        self.obstacle_radius = (
            0.5  # Change depending on the size of the walls/obstacles
        )
        self.goal_radius = 0.5  # Change depending on the size of the robot
        self.H_max = -np.inf
        self.W_max = -np.inf
        self.H_min = np.inf
        self.W_min = np.inf
        for x, y in obstacles:
            self.obstacles.append(Node(x, y))
            if x > self.H_max:
                self.H_max = x
            elif x < self.H_min:
                self.H_min = x

            if y > self.W_max:
                self.W_max = y
            elif y < self.W_min:
                self.W_min = y

        self.nodes = [self.start]
        self.path = [(self.goal.x, self.goal.y)]

        self.gen_tree()
        self.path = self.find_path()

    def check_collision(self, node):
        for obstacle in self.obstacles:
            if (node.x - obstacle.x) ** 2 + (
                node.y - obstacle.y
            ) ** 2 <= self.goal_radius + self.obstacle_radius:
                return True
        return False

    def get_nearest_node(self, node):
        min_dist = float("inf")
        nearest_node = None
        for n in self.nodes:
            dist = self.distance(n, node)
            if dist < min_dist:
                min_dist = dist
                nearest_node = n
        return nearest_node

    def random_node(self):
        x = np.random.randint(self.H_min, self.H_max)
        y = np.random.randint(self.W_min, self.W_max)
        tnode = Node(x, y)
        parent = self.get_nearest_node(tnode)

        dx = x - parent.x
        dy = y - parent.y
        magnitude = np.sqrt(dx**2 + dy**2)
        if magnitude > 1:
            dx = dx / magnitude
            dy = dy / magnitude

        nnode = Node(parent.x + dx, parent.y + dy)
        nnode.parent = parent

        if self.check_collision(nnode):
            self.limit -= 1
            return None

        self.nodes.append(nnode)
        return nnode

    def chain(self, start, end):
        dx = end.x - start.x
        dy = end.y - start.y
        magnitude = np.sqrt(dx**2 + dy**2)
        if magnitude > 1:
            dx = dx / magnitude
            dy = dy / magnitude
        return Node(start.x + dx, start.y + dy)

    def distance(self, start, end):
        return np.sqrt((start.x - end.x) ** 2 + (start.y - end.y) ** 2)

    def point_to_line(self, start, end, point):
        """
        Defines a line passing through two points. Determines whether the tangent to
        the line passing through a third point intersects between the first two. Formula is
        defined at http://paulbourke.net/geometry/pointlineplane/

        ARGUMENTS
            start     Point 1 coordinates; tuple
            end       Point 2 coordinates; tuple
            point     Point 3 coordinates; tuple

        OUTPUT
            r_u         start -> end distance intersection ratio; scalar
            tan_len     Distance from start -> end line to point; scalar
        """
        dist = self.distance(start, end)

        # determine intersection ratio u
        # for three points A, B with a line between them and a third point C, the tangent to the line AB
        # passing through C intersects the line AB a distance along its length equal to u*|AB|
        r_u = (
            (point.x - start.x) * (end.x - start.x)
            + (point.y - start.y) * (end.y - start.y)
        ) / (dist**2)

        # intersection point
        p_i = Node(start.x + r_u * (end.x - start.x), start.y + r_u * (end.y - start.y))

        # distance from P3 to intersection point
        tan_len = self.distance(p_i, point)

        return r_u, tan_len

    def path_check(self, node):
        pathExists = True
        for obstacle in self.obstacles:
            r_u, tan_len = self.point_to_line(node, self.goal, obstacle)
            if (
                tan_len <= self.obstacle_radius + self.goal_radius
                and r_u >= 0
                and r_u <= 1
            ):
                pathExists = False
                break
        if pathExists:
            return True
        return False

    def gen_tree(self):
        while not self.path_check(self.nodes[-1]):
            self.random_node()
            if len(self.nodes) > self.limit:
                self.exists = False
                break

        self.goal.parent = self.nodes[-1]

    def find_path(self):
        curr = self.nodes[-1]
        self.path.append((curr.x, curr.y))

        while curr.parent:
            curr = curr.parent
            self.path.append((curr.x, curr.y))

        return self.path[::-1]

    def plot(self):
        fig, ax = plt.subplots()
        for obs in self.obstacles:
            ax.add_artist(plt.Circle((obs.x, obs.y), self.obstacle_radius, color="r"))
        for i in range(len(self.path) - 1):
            ax.plot(
                [self.path[i][0], self.path[i + 1][0]],
                [self.path[i][1], self.path[i + 1][1]],
                color="b",
            )
        for node in self.nodes:
            ax.plot(node.x, node.y, color="g")

        ax.plot(self.start.x, self.start.y, "go")
        ax.plot(self.goal.x, self.goal.y, "go")
        ax.set_xlim([self.H_min - 1, self.H_max + 1])
        ax.set_ylim([self.W_min - 1, self.W_max + 1])
        plt.show()
