"""Top-down synthetic RGB camera renderer for the 2D simulator.

These images are deliberately synthetic and are not a substitute for real camera data.
"""
from __future__ import annotations

from PIL import Image, ImageDraw
from robotic_ai.simulation.robot import RobotState


def render_observation(
    robot: RobotState,
    goal: tuple[int, int],
    obstacles: list[tuple[int, int, int, int]],
    world_size: tuple[int, int] = (500, 500),
    image_size: int = 224,
    background: tuple[int, int, int] = (242, 242, 242),
) -> Image.Image:
    """Render a deterministic top-down RGB observation."""
    if image_size < 32:
        raise ValueError("image_size must be at least 32")
    width, height = world_size
    if width <= 0 or height <= 0:
        raise ValueError("world dimensions must be positive")

    image = Image.new("RGB", (image_size, image_size), background)
    draw = ImageDraw.Draw(image)

    def point(x: float, y: float) -> tuple[float, float]:
        return (x / width * (image_size - 1),
                (height - y) / height * (image_size - 1))

    # World boundary and obstacles.
    draw.rectangle((0, 0, image_size - 1, image_size - 1), outline=(70, 70, 70), width=2)
    for x1, y1, x2, y2 in obstacles:
        left, bottom = point(x1, y1)
        right, top = point(x2, y2)
        draw.rectangle((left, top, right, bottom), fill=(190, 65, 65), outline=(120, 25, 25))

    gx, gy = point(*goal)
    radius = max(3, image_size // 45)
    draw.ellipse((gx-radius, gy-radius, gx+radius, gy+radius), fill=(40, 175, 85), outline=(15, 95, 40))

    rx, ry = point(robot.x, robot.y)
    robot_radius = max(4, image_size // 35)
    draw.ellipse((rx-robot_radius, ry-robot_radius, rx+robot_radius, ry+robot_radius),
                 fill=(45, 105, 220), outline=(15, 45, 120), width=2)

    # Heading indicator; image Y is inverted relative to world Y.
    import math
    angle = math.radians(robot.heading)
    length = robot_radius * 2.2
    ex = rx + length * math.cos(angle)
    ey = ry - length * math.sin(angle)
    draw.line((rx, ry, ex, ey), fill=(255, 255, 255), width=3)
    return image
