
import pytest

from robotic_ai.simulation.robot import Robot, Action


def test_robot_initial_state():
    robot = Robot(x=50, y=50, heading=0)

    assert robot.state.x == 50
    assert robot.state.y == 50
    assert robot.state.heading == 0


def test_move_forward():
    robot = Robot(x=50, y=50, heading=0)

    robot.execute_action(Action.MOVE_FORWARD)

    assert robot.state.x == 60
    assert robot.state.y == 50


def test_turn_left():
    robot = Robot(heading=0)

    robot.execute_action(Action.TURN_LEFT)

    assert robot.state.heading == 90


def test_turn_right():
    robot = Robot(heading=0)

    robot.execute_action(Action.TURN_RIGHT)

    assert robot.state.heading == 270


def test_move_forward_after_turn():
    robot = Robot(x=50, y=50, heading=90)

    robot.execute_action(Action.MOVE_FORWARD)

    assert robot.state.x == 50
    assert robot.state.y == 60


def test_invalid_action():
    robot = Robot()

    with pytest.raises(ValueError):
        robot.execute_action(99)
