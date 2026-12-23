from robotic_ai.simulation.robot import RobotState
from robotic_ai.vision.renderer import render_observation

robot = RobotState(
    x=50,
    y=50,
    heading=0
)

goal = (450, 450)

obstacles = [
    (100, 100, 180, 180),
    (250, 200, 320, 300)
]

image = render_observation(
    robot=robot,
    goal=goal,
    obstacles=obstacles,
    image_size=224
)

image.show()