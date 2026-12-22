"""Generate reproducible imitation-learning datasets from the A* expert."""
from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np

from robotic_ai.planning.astar import astar
from robotic_ai.planning.path_to_actions import path_to_actions
from robotic_ai.simulation.robot import Action, Robot, RobotState
from robotic_ai.vision.renderer import render_observation

ACTION_NAMES = ["MOVE_FORWARD", "TURN_LEFT", "TURN_RIGHT"]
DEFAULT_SPLITS = {"train": 24, "validation": 6, "test": 6}


def _random_obstacles(rng: random.Random) -> list[tuple[int, int, int, int]]:
    obstacles = []
    for _ in range(2):
        for _attempt in range(100):
            x1 = rng.randrange(100, 391, 10)
            y1 = rng.randrange(80, 391, 10)
            x2 = min(490, x1 + rng.randrange(40, 101, 10))
            y2 = min(490, y1 + rng.randrange(40, 101, 10))
            # Keep spawn and goal regions clear.
            if (x1 <= 90 and y1 <= 90) or (x1 <= 490 <= x2 and y1 <= 490 <= y2):
                continue
            candidate = (x1, y1, x2, y2)
            if all(not (x1 <= ox2 and x2 >= ox1 and y1 <= oy2 and y2 >= oy1)
                   for ox1, oy1, ox2, oy2 in obstacles):
                obstacles.append(candidate)
                break
    return obstacles


def _episode_samples(seed: int, image_size: int) -> tuple[list[np.ndarray], list[int]]:
    rng = random.Random(seed)
    start, goal = (50, 50), (450, 450)
    for _ in range(50):
        obstacles = _random_obstacles(rng)
        path = astar(start, goal, obstacles, 500, 500, step=10)
        if path and len(path) > 1:
            break
    else:
        raise RuntimeError(f"Could not generate a solvable map for seed={seed}")

    actions = path_to_actions(path, initial_heading=0)
    robot = Robot(x=start[0], y=start[1], heading=0, movement_step=10)
    images: list[np.ndarray] = []
    labels: list[int] = []

    for action in actions:
        # Appearance randomization changes only rendering, not geometry or labels.
        shade = rng.randint(-12, 12)
        background = tuple(max(0, min(255, 242 + shade + rng.randint(-3, 3))) for _ in range(3))
        frame = render_observation(
            robot.get_state(), goal, obstacles, image_size=image_size, background=background
        )
        images.append(np.asarray(frame, dtype=np.uint8))
        labels.append(int(action))
        robot.execute_action(action)

    return images, labels


def generate_dataset(
    output_dir: str | Path = "data/processed",
    seed: int = 42,
    episodes: dict[str, int] | None = None,
    image_size: int = 224,
) -> dict:
    """Create separate map-level train/validation/test splits and metadata."""
    if image_size != 224:
        raise ValueError("The current CNN contract expects 224x224 RGB images")
    split_episodes = episodes or DEFAULT_SPLITS
    if set(split_episodes) != {"train", "validation", "test"}:
        raise ValueError("episodes must define train, validation, and test")
    if any(count <= 0 for count in split_episodes.values()):
        raise ValueError("Each split must contain at least one episode")

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    total_samples = {}
    for split_index, (split, count) in enumerate(split_episodes.items()):
        all_images, all_labels = [], []
        # Distinct seed ranges guarantee map-level separation between splits.
        for episode_index in range(count):
            episode_seed = seed + split_index * 100_000 + episode_index
            images, labels = _episode_samples(episode_seed, image_size)
            all_images.extend(images)
            all_labels.extend(labels)

        x = np.stack(all_images).astype(np.uint8)
        y = np.asarray(all_labels, dtype=np.int64)
        np.savez_compressed(output / f"{split}.npz", images=x, labels=y)
        total_samples[split] = {"episodes": count, "samples": int(len(y))}

    manifest = {
        "dataset_version": "1.0.0",
        "seed": seed,
        "image_size": [224, 224],
        "channels": "RGB",
        "normalization": {"mean": [0.5, 0.5, 0.5], "std": [0.5, 0.5, 0.5]},
        "action_mapping": {str(i): name for i, name in enumerate(ACTION_NAMES)},
        "label_source": "A* path converted to actions (imitation-learning reference, not optimality proof)",
        "renderer": "synthetic top-down 2D scene; not real camera data",
        "splits": total_samples,
    }
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest
