from robotic_ai.simulation.environment import RobotEnvironment
from robotic_ai.simulation.robot import Action
from robotic_ai.simulation.visualization import RobotVisualizer

from robotic_ai.planning.astar import astar
from robotic_ai.planning.path_to_actions import path_to_actions


def select_scenario():

    print("\n" + "=" * 50)
    print("          ROBOT AI VALIDATION PLATFORM")
    print("=" * 50)

    print("1 - Collision Test")
    print("2 - Reach Goal From Start")
    print("3 - Navigate Between Obstacles")
    print("4 - A* Automatic Path Planning")
    print("0 - Exit")

    while True:

        choice = input("\nSelect scenario: ").strip()

        if choice in ["0", "1", "2", "3", "4"]:
            return choice

        print("Invalid choice.")


def run_simulation(choice):

    env = RobotEnvironment()
    env.reset()

    if choice == "1":

        env.robot.state.x = 50
        env.robot.state.y = 150
        env.robot.state.heading = 0

        actions = [Action.MOVE_FORWARD] * 20
        path = None

    elif choice == "2":

        env.robot.state.x = 50
        env.robot.state.y = 50

        path = astar(
            (50, 50),
            env.goal,
            env.obstacles,
            env.width,
            env.height,
            step=env.robot.movement_step
        )

        actions = path_to_actions(path)

    elif choice == "3":

        env.robot.state.x = 250
        env.robot.state.y = 300

        path = astar(
            (250, 300),
            env.goal,
            env.obstacles,
            env.width,
            env.height,
            step=env.robot.movement_step
        )

        actions = path_to_actions(path)

    elif choice == "4":

        start = (
            env.robot.state.x,
            env.robot.state.y
        )

        path = astar(
            start,
            env.goal,
            env.obstacles,
            env.width,
            env.height,
            step=env.robot.movement_step
        )

        actions = path_to_actions(path)

    if choice in ["2", "3", "4"] and path is None:
        print("No valid path found!")
        return

    visualizer = RobotVisualizer(env)

    try:

        visualizer.render(path=path)

        for action in actions:

            result = env.step(action)

            reward = result["reward"]
            done = result["terminated"]
            info = result["info"]

            print(
                f"Action: {action.name:12s} | "
                f"X: {env.robot.state.x:6.1f} | "
                f"Y: {env.robot.state.y:6.1f} | "
                f"Heading: {env.robot.state.heading:3.0f} | "
                f"Reward: {reward:6.1f}"
            )

            visualizer.render(
                reward=reward,
                done=done,
                path=path
            )

            if done:

                if info["goal_reached"]:
                    print("\nGOAL REACHED!")

                elif info["collision"]:
                    print("\nCOLLISION!")
                    print(
                        "Type:",
                        info["collision_type"]
                    )

                break

        input("\nPress Enter to close...")

    finally:
        visualizer.close()


def main():

    while True:

        choice = select_scenario()

        if choice == "0":
            print("Goodbye!")
            break

        run_simulation(choice)


if __name__ == "__main__":
    main()