
import math

from robotic_ai.simulation.robot import Robot, RobotState, Action


class RobotEnvironment:

    def __init__(
        self,
        width=500,
        height=500,
        robot=None,
        goal=(450, 450),
        obstacles=None,
        goal_radius=10,
        movement_step=10
    ):

        if width <= 0 or height <= 0:
            raise ValueError("World dimensions must be positive")

        if goal_radius < 0:
            raise ValueError("goal_radius cannot be negative")

        self.width = width
        self.height = height

        self.goal = goal

        self.obstacles = obstacles if obstacles is not None else [
            (150, 100, 200, 200),
            (300, 250, 350, 400)
        ]

        self.goal_radius = goal_radius

        self._initial_robot_state = (
            RobotState(robot.x, robot.y, robot.heading)
            if robot is not None
            else RobotState(50, 50, 0)
        )

        self.movement_step = movement_step

        self.robot = self._create_robot()

        self.done = False

        self.last_info = {}

    def _create_robot(self):

        return Robot(
            x=self._initial_robot_state.x,
            y=self._initial_robot_state.y,
            heading=self._initial_robot_state.heading,
            movement_step=self.movement_step
        )

    def reset(self):

        self.robot = self._create_robot()

        self.done = False
        self.last_info = {}

        return self.get_state()

    def get_state(self):

        state = self.robot.get_state()

        return {
            "robot": {
                "x": state.x,
                "y": state.y,
                "heading": state.heading
            },
            "goal": self.goal,
            "obstacles": list(self.obstacles)
        }

    def is_inside_world(self, x, y):

        return (
            0 <= x <= self.width
            and
            0 <= y <= self.height
        )

    def check_collision(self, x, y):

        for obstacle in self.obstacles:

            x_min, y_min, x_max, y_max = obstacle

            if (
                x_min <= x <= x_max
                and
                y_min <= y <= y_max
            ):

                return True

        return False

    def distance_to_goal(self):

        state = self.robot.get_state()

        dx = state.x - self.goal[0]
        dy = state.y - self.goal[1]

        return math.sqrt(dx**2 + dy**2)

    def is_goal_reached(self):

        return self.distance_to_goal() <= self.goal_radius

    def step(self, action):

        if self.done:
            raise RuntimeError(
                "Episode finished. Call reset() before another step."
            )

        if action not in (
            Action.MOVE_FORWARD,
            Action.TURN_LEFT,
            Action.TURN_RIGHT
        ):
            raise ValueError(f"Invalid action: {action}")

        previous_state = self.get_state()

        # Execute robot dynamics
        self.robot.execute_action(action)

        robot_state = self.robot.get_state()

        # Detect collision
        outside_world = not self.is_inside_world(
            robot_state.x,
            robot_state.y
        )

        obstacle_collision = self.check_collision(
            robot_state.x,
            robot_state.y
        )

        collision = outside_world or obstacle_collision

        reward = -1.0

        info = {
            "collision": False,
            "collision_type": None,
            "goal_reached": False,
            "distance_to_goal": self.distance_to_goal()
        }

        # Roll back movement if collision occurs
        if collision:

            self.robot.state = RobotState(
                previous_state["robot"]["x"],
                previous_state["robot"]["y"],
                previous_state["robot"]["heading"]
            )

            self.done = True

            reward = -100.0

            info["collision"] = True

            if outside_world:
                info["collision_type"] = "world_boundary"
            else:
                info["collision_type"] = "obstacle"

        # Check goal
        elif self.is_goal_reached():

            self.done = True

            reward = 100.0

            info["goal_reached"] = True

        info["distance_to_goal"] = self.distance_to_goal()

        self.last_info = info

        return {
            "state": self.get_state(),
            "reward": reward,
            "terminated": self.done,
            "info": info
        }
