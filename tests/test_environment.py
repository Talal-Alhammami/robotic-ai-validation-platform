
import pytest

from robotic_ai.simulation.environment import RobotEnvironment
from robotic_ai.simulation.robot import RobotState, Action


def test_environment_initialization():

    env = RobotEnvironment()

    state = env.get_state()

    assert state["robot"]["x"] == 50
    assert state["robot"]["y"] == 50
    assert state["robot"]["heading"] == 0


def test_environment_boundaries():

    env = RobotEnvironment(width=500, height=500)

    assert env.is_inside_world(100, 100)
    assert env.is_inside_world(0, 0)
    assert env.is_inside_world(500, 500)

    assert not env.is_inside_world(-1, 100)
    assert not env.is_inside_world(100, 501)


def test_obstacle_collision():

    env = RobotEnvironment()

    assert env.check_collision(160, 150)
    assert not env.check_collision(100, 100)


def test_distance_to_goal():

    env = RobotEnvironment(
        goal=(450, 450)
    )

    assert env.distance_to_goal() == pytest.approx(
        565.6854,
        abs=0.001
    )


def test_reset():

    env = RobotEnvironment()

    env.robot.execute_action(Action.MOVE_FORWARD)

    env.reset()

    state = env.get_state()

    assert state["robot"]["x"] == 50
    assert state["robot"]["y"] == 50
    assert state["robot"]["heading"] == 0


# Environment Step Tests


def test_step_move_forward():

    env = RobotEnvironment(
        goal=(450, 450),
        obstacles=[]
    )

    result = env.step(Action.MOVE_FORWARD)

    assert result["state"]["robot"]["x"] == 60
    assert result["state"]["robot"]["y"] == 50

    assert result["reward"] == -1
    assert not result["terminated"]


def test_step_turn_left():

    env = RobotEnvironment(obstacles=[])

    result = env.step(Action.TURN_LEFT)

    assert result["state"]["robot"]["heading"] == 90

    assert not result["terminated"]


def test_step_turn_right():

    env = RobotEnvironment(obstacles=[])

    result = env.step(Action.TURN_RIGHT)

    assert result["state"]["robot"]["heading"] == 270

    assert not result["terminated"]


def test_step_obstacle_collision():

    env = RobotEnvironment(
        width=100,
        height=100,
        robot=RobotState(50, 50, 0),
        goal=(90, 90),
        obstacles=[(55, 40, 70, 60)],
        movement_step=10
    )

    result = env.step(Action.MOVE_FORWARD)

    assert result["info"]["collision"]

    assert result["info"]["collision_type"] == "obstacle"

    # Robot must remain at previous position
    assert result["state"]["robot"]["x"] == 50
    assert result["state"]["robot"]["y"] == 50

    assert result["reward"] == -100
    assert result["terminated"]


def test_step_world_boundary_collision():

    env = RobotEnvironment(
        width=100,
        height=100,
        robot=RobotState(95, 50, 0),
        goal=(10, 10),
        obstacles=[],
        movement_step=10
    )

    result = env.step(Action.MOVE_FORWARD)

    assert result["info"]["collision"]

    assert result["info"]["collision_type"] == "world_boundary"

    assert result["state"]["robot"]["x"] == 95

    assert result["terminated"]


def test_goal_reached():

    env = RobotEnvironment(
        width=100,
        height=100,
        robot=RobotState(80, 50, 0),
        goal=(90, 50),
        obstacles=[],
        goal_radius=1,
        movement_step=10
    )

    result = env.step(Action.MOVE_FORWARD)

    assert result["info"]["goal_reached"]

    assert result["reward"] == 100

    assert result["terminated"]


def test_invalid_action():

    env = RobotEnvironment()

    with pytest.raises(ValueError):
        env.step(99)


def test_step_after_termination():

    env = RobotEnvironment(
        width=100,
        height=100,
        robot=RobotState(95, 50, 0),
        goal=(10, 10),
        obstacles=[],
        movement_step=10
    )

    env.step(Action.MOVE_FORWARD)

    with pytest.raises(RuntimeError):
        env.step(Action.TURN_LEFT)
