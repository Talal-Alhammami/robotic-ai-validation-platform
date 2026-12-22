from robotic_ai.simulation import (
    RobotEnvironment,
    RobotState,
    Action
)


def test_robot_navigation_sequence():

    env = RobotEnvironment(
        width=100,
        height=100,
        robot=RobotState(20, 20, 0),
        goal=(30, 30),
        obstacles=[],
        goal_radius=1,
        movement_step=10
    )

    # Step 1: Move right
    result1 = env.step(Action.MOVE_FORWARD)

    assert result1["state"]["robot"]["x"] == 30
    assert result1["state"]["robot"]["y"] == 20
    assert result1["terminated"] is False

    # Step 2: Turn left (0 -> 90 degrees)
    result2 = env.step(Action.TURN_LEFT)

    assert result2["state"]["robot"]["heading"] == 90
    assert result2["terminated"] is False

    # Step 3: Move up toward goal
    result3 = env.step(Action.MOVE_FORWARD)

    assert result3["state"]["robot"]["x"] == 30
    assert result3["state"]["robot"]["y"] == 30

    # Goal validation
    assert result3["info"]["goal_reached"] is True
    assert result3["reward"] == 100.0
    assert result3["terminated"] is True