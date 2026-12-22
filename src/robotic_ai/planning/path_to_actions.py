from robotic_ai.simulation.robot import Action


def path_to_actions(path, initial_heading=0):

    actions = []

    heading = initial_heading % 360

    direction_to_heading = {
        (1, 0): 0,
        (0, 1): 90,
        (-1, 0): 180,
        (0, -1): 270
    }

    for current, next_point in zip(path, path[1:]):

        dx = next_point[0] - current[0]
        dy = next_point[1] - current[1]

        direction = (
            0 if dx == 0 else int(dx / abs(dx)),
            0 if dy == 0 else int(dy / abs(dy))
        )

        target_heading = direction_to_heading[direction]

        # Calculate shortest rotation
        difference = (target_heading - heading) % 360

        if difference == 90:

            actions.append(Action.TURN_LEFT)

        elif difference == 180:

            actions.extend([
                Action.TURN_LEFT,
                Action.TURN_LEFT
            ])

        elif difference == 270:

            actions.append(Action.TURN_RIGHT)

        heading = target_heading

        # Move forward
        actions.append(Action.MOVE_FORWARD)

    return actions