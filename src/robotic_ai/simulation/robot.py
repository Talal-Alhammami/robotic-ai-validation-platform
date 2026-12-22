
from dataclasses import dataclass
from enum import IntEnum
import math


class Action(IntEnum):
    MOVE_FORWARD = 0
    TURN_LEFT = 1
    TURN_RIGHT = 2


@dataclass
class RobotState:
    x: float
    y: float
    heading: float


class Robot:

    def __init__(
        self,
        x: float = 50,
        y: float = 50,
        heading: float = 0,
        movement_step: float = 10
    ):
        self.state = RobotState(x, y, heading)
        self.movement_step = movement_step

    def turn_left(self):
        self.state.heading = (self.state.heading + 90) % 360

    def turn_right(self):
        self.state.heading = (self.state.heading - 90) % 360

    def move_forward(self):
        angle = math.radians(self.state.heading)

        dx = self.movement_step * math.cos(angle)
        dy = self.movement_step * math.sin(angle)

        self.state.x += round(dx, 10)
        self.state.y += round(dy, 10)

    def execute_action(self, action: Action):

        if action == Action.MOVE_FORWARD:
            self.move_forward()

        elif action == Action.TURN_LEFT:
            self.turn_left()

        elif action == Action.TURN_RIGHT:
            self.turn_right()

        else:
            raise ValueError(f"Invalid action: {action}")

    def get_state(self):
        return self.state
