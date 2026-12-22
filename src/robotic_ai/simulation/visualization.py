import math
import matplotlib.pyplot as plt
import matplotlib.patches as patches


class RobotVisualizer:

    def __init__(self, env):

        self.env = env

        plt.ion()

        self.fig, self.ax = plt.subplots(figsize=(8, 8))

    def render(self, reward=0, done=False, path=None):

        self.ax.clear()

        self.ax.set_xlim(0, self.env.width)
        self.ax.set_ylim(0, self.env.height)
        self.ax.set_aspect("equal")

        # Obstacles
        for x1, y1, x2, y2 in self.env.obstacles:

            rectangle = patches.Rectangle(
                (x1, y1),
                x2 - x1,
                y2 - y1,
                color="red",
                alpha=0.6
            )

            self.ax.add_patch(rectangle)

        # Planned path
        if path:

            xs = [p[0] for p in path]
            ys = [p[1] for p in path]

            self.ax.plot(
                xs,
                ys,
                "b--",
                linewidth=1.5,
                alpha=0.6,
                label="A* Path"
            )

        # Robot
        state = self.env.robot.get_state()

        x = state.x
        y = state.y

        robot = patches.Circle(
            (x, y),
            radius=10,
            color="blue"
        )

        self.ax.add_patch(robot)

        # Heading arrow
        heading = math.radians(state.heading)

        dx = 20 * math.cos(heading)
        dy = 20 * math.sin(heading)

        self.ax.arrow(
            x,
            y,
            dx,
            dy,
            head_width=8,
            head_length=10,
            color="black"
        )

        # Goal
        self.ax.plot(
            self.env.goal[0],
            self.env.goal[1],
            "go",
            markersize=15
        )

        self.ax.text(
            x, y, "R",
            ha="center",
            va="center",
            color="white",
            fontweight="bold"
        )

        self.ax.text(
            self.env.goal[0],
            self.env.goal[1],
            "G",
            ha="center",
            va="center",
            color="white",
            fontweight="bold"
        )

        self.ax.set_title(
            f"Robot Simulation | Reward: {reward} | Done: {done}"
        )

        self.ax.grid(True)

        if path:
            self.ax.legend()

        plt.draw()
        plt.pause(0.3)

    def close(self):

        plt.ioff()
        plt.close(self.fig)