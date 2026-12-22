# Robotic AI Validation Platform

## Stage 1: Robot Simulation Environment & A* Path Planning

**Status:** Stage 1 functional prototype completed and tested through terminal-driven simulation scenarios.

The Robotic AI Validation Platform is a Python project for developing and validating robot navigation behavior in a two-dimensional simulated environment. **Stage 1** establishes robot movement, environment constraints, collision handling, goal detection, episode lifecycle management, reward calculation, A* path planning, and live visualization.

> **Scope:** This stage uses deterministic motion and classical path planning. It does **not** train a reinforcement learning agent or use a large language model.

## 1. Stage 1 Objectives

- Robot Modeling, represent a robot's position and orientation.
- Robot Dynamics, execute forward movement and left/right turns.
- Model world boundaries, rectangular obstacles, and a goal region.
- Detect collisions and reject invalid movements.
- Assign rewards for ordinary actions, collisions, and reaching the goal.
- Terminate an episode and restart it using `reset()`.
- Expose an action-based `step()` interface returning state and feedback.
- Plan obstacle-avoiding routes using A* and convert routes into robot actions.
- Visualize simulation behavior and run scenarios from a terminal menu.

## 2. Implemented Features

| Component | Implementation |
|---|---|
| Robot state | `x`, `y`, and `heading` |
| Actions | `MOVE_FORWARD`, `TURN_LEFT`, `TURN_RIGHT` |
| Environment | Default 500 × 500 coordinate space |
| Motion | Default forward step of 10 units |
| Obstacles | Two rectangular obstacles |
| Goal | Default center `(450, 450)` and configurable `goal_radius` |
| Collision | Boundary and obstacle checks; movement rollback on collision |
| Reward | `-1.0` ordinary action, `-100.0` collision, `+100.0` goal reached |
| Episode | `done`/`terminated` flag and `reset()` |
| Planning | Grid-based A* using Manhattan distance |
| Action conversion | `path_to_actions()` translates grid steps into turns and forward moves |
| Visualization | Matplotlib rendering of robot, heading, obstacles, goal, and planned path |
| Scenario runner | Interactive menu in `run_simulation.py` |

## 3. Project Structure

```text
robotic-ai-validation-platform/
├── README.md
├── .gitignore
├── pyproject.toml
├── run_simulation.py             # Main entry point
├── src/
│   └── robotic_ai/
│       ├── __init__.py
│       ├── simulation/
│       │   ├── __init__.py
│       │   ├── robot.py          # RobotState, Action, Robot
│       │   ├── environment.py    # World, collision, rewards, episodes
│       │   └── visualization.py  # Matplotlib visualizer
│       └── planning/
│           ├── __init__.py
│           ├── astar.py          # Grid-based A* search
│           └── path_to_actions.py
└── tests/
    └── test_environment.py      # Pytest tests, if present locally
```

**Only `run_simulation.py` is the application entry point.** Planning, simulation, and visualization modules are imported by it.

## 4. Installation

### Requirements

- Python 3.10+ (as specified in the proposed project configuration)
- Matplotlib
- Pytest (for automated tests)

From the project root, run in **Windows PowerShell**:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -e .
python -m pip install matplotlib pytest
```

If `.venv` already exists, activate it instead of recreating it. Editable installation (`-e`) assumes `pyproject.toml` is configured for the `src/` package layout.

## 5. Run the Simulation

```powershell
python run_simulation.py
```

The terminal displays:

```text
==================================================
          ROBOT AI VALIDATION PLATFORM
==================================================
1 - Collision Test
2 - Reach Goal From Start
3 - Navigate Between Obstacles
4 - A* Automatic Path Planning
0 - Exit

Select scenario:
```

### Available Scenarios

| Option | Scenario | Observed outcome |
|---|---|---|
| **1** | Start at `(50, 150)` and move toward the first obstacle | Collision detected; episode terminated; reward `-100.0` |
| **2** | Start at `(50, 50)` and follow an A*-planned route | Goal reached; reward `+100.0` |
| **3** | Start at `(250, 300)` between obstacles and plan a route | Goal reached; reward `+100.0` |
| **4** | Automatically plan from the default start position | Goal reached; reward `+100.0` |

**Important:** Options 2, 3, and 4 use A* in the implementation tested so far. Option 1 intentionally uses a fixed forward-action sequence to validate collision handling.

## 6. Robot Movement Model

`robot.py` defines the available actions:

```python
class Action(IntEnum):
    MOVE_FORWARD = 0
    TURN_LEFT = 1
    TURN_RIGHT = 2
```

The robot state contains:

```python
@dataclass
class RobotState:
    x: float
    y: float
    heading: float
```

Forward motion is calculated as:

```python
angle = math.radians(self.state.heading)
dx = self.movement_step * math.cos(angle)
dy = self.movement_step * math.sin(angle)
self.state.x += round(dx, 10)
self.state.y += round(dy, 10)
```

With the corrected mathematical coordinate convention:

| Heading | Direction |
|---|---|
| `0°` | Right (+X) |
| `90°` | Up (+Y) |
| `180°` | Left (-X) |
| `270°` | Down (-Y) |

`TURN_LEFT` increases heading by 90°, while `TURN_RIGHT` decreases it by 90°. The robot implementation and `path_to_actions.py` **must use the same convention**. We fixed an earlier mismatch that caused the robot to move in the wrong direction.

## 7. Simulation Environment and `step()`

`RobotEnvironment` is responsible for:

- World dimensions and obstacle geometry.
- Checking whether a proposed position lies inside the world.
- Detecting obstacle collisions.
- Restoring the previous robot state after an invalid move.
- Detecting entry into the goal region.
- Computing reward and episode termination.

The `step()` method accepts an action and returns a **dictionary**, not a tuple:

```python
result = env.step(Action.MOVE_FORWARD)

state = result["state"]
reward = result["reward"]
done = result["terminated"]
info = result["info"]
```

The `info` dictionary includes diagnostic fields such as:

```python
{
    "collision": False,
    "collision_type": None,
    "goal_reached": False,
    "distance_to_goal": 0.0  # Example value only
}
```

Do not unpack the dictionary directly with `state, reward, done, info = env.step(action)`: that retrieves the **dictionary keys**, not their values.

## 8. Reward and Episode Lifecycle

### Reward Rules

| Event | Reward |
|---|---:|
| Regular action | `-1.0` |
| Collision with obstacle or boundary | `-100.0` |
| Reaching the goal region | `+100.0` |

### Episode Termination

An episode ends when the robot collides or reaches the goal region. In either case, the environment sets `done=True` and reports `terminated=True`.

Calling `step()` after termination raises a `RuntimeError` until the environment is reset.

### Reset

`env.reset()` returns the robot to the default starting state and clears the termination flag. Each new scenario selection also creates a fresh environment, effectively starting a new episode.

**Not yet implemented:** automatic training over many episodes, episode-level statistics, and a maximum-step truncation mechanism.

## 9. A* Path Planning

`planning/astar.py` searches a grid with four-directional movement. It uses:

```text
f(n) = g(n) + h(n)
```

Where:

- `g(n)` is the accumulated movement cost.
- `h(n)` is the Manhattan-distance estimate to the goal.
- `f(n)` is the estimated total route cost.

The planner returns a list of coordinates, for example:

```python
path = [(50, 50), (60, 50), (70, 50), (70, 60)]
```

`planning/path_to_actions.py` converts consecutive points into robot commands:

```text
MOVE_FORWARD
MOVE_FORWARD
TURN_LEFT
MOVE_FORWARD
```

A* optimizes **movement distance on the modeled grid**. It does not currently optimize turn count, travel time, energy consumption, or safety clearance.

### Goal Region vs. Goal Center

The environment considers the goal reached when:

```python
def is_goal_reached(self):
    return self.distance_to_goal() <= self.goal_radius
```

The planner currently targets the center `(450, 450)`, but the simulation may terminate as soon as the robot enters the goal region. In our successful terminal runs, the robot stopped at `(440, 450)` with reward `+100.0`.

## 10. Visualization

`RobotVisualizer` uses Matplotlib to display:

- Robot position as a blue circle.
- Robot heading as an arrow.
- Goal marker in green.
- Rectangular obstacles in red.
- Planned A* path as a dashed line.
- Current reward and termination status.

The display updates after each action. It is intended for **interactive inspection and validation**, not high-performance simulation.

## 11. Validation Results

The terminal logs shared during Stage 1 demonstrate:

- **Collision handling:** robot movement was rolled back at the first obstacle and the episode ended with `-100.0` reward.
- **Navigation from start:** after correcting the turning convention, the robot navigated around obstacles and entered the goal region.
- **Navigation between obstacles:** the robot reached the goal region from `(250, 300)`.
- **Automatic A* planning:** the robot reached the goal region from the default start.

These are **manual scenario runs**, not evidence of a comprehensive automated test suite.

To run any existing Pytest tests:

```powershell
python -m pytest tests/ -v
```

## 12. Known Limitations

1. **Point-robot collision model:** planning and collision checks currently use the robot's position, even though visualization draws a circle. Robot radius and obstacle clearance must be incorporated for more realistic geometry.
2. **Goal mismatch:** A* plans to the goal center, while the environment terminates inside `goal_radius`.
3. **Turn cost:** A* minimizes grid movement cost, not the number of rotations. The action converter selects short rotations only after planning.
4. **Episode management:** no automatic multi-episode manager, cumulative statistics, or step-limit truncation yet.
5. **Learning:** no reinforcement learning agent has been trained. A* is a deterministic search algorithm, not a learned policy.

## 13. Stage 1 Completion Checklist

- [x] Robot state and action model
- [x] Forward movement and heading changes
- [x] World boundaries and rectangular obstacles
- [x] Collision detection and movement rollback
- [x] Goal-region detection
- [x] Reward calculation
- [x] Episode termination and reset
- [x] `step()` state/reward/termination/info interface
- [x] A* grid path planning
- [x] Path-to-action conversion
- [x] Matplotlib visualization
- [x] Terminal scenario selection and manual validation

## 14. Planned Next Stages

The following are **future work**, not Stage 1 deliverables:

- Add robot-radius-aware collision detection and safe obstacle margins.
- Align A* termination with the goal region.
- Display the executed robot trail alongside the planned route.
- Track distance, steps, turns, cumulative reward, and success rate.
- Add turn penalties and obstacle-proximity costs to path planning.
- Add maximum episode length and optional truncation reporting.
- Build an automated multi-episode evaluation runner.
- Introduce a reinforcement learning agent and benchmark it against A*.

---


## Stage 2: Synthetic Visual Perception and CNN Policy

**Implementation branch:** `feature/phase-2-cnn-perception`

Stage 2 adds a synthetic top-down RGB renderer, reproducible map-separated imitation dataset generation, a compact PyTorch CNN, training and held-out evaluation scripts. The CNN predicts one of three actions: `MOVE_FORWARD`, `TURN_LEFT`, or `TURN_RIGHT`.

> **Important limitation:** the renderer produces synthetic 2D images. This validates a software perception/training pipeline; it is not evidence of real-camera perception or safe autonomous navigation. Labels are generated from the existing A* path-to-actions expert and therefore teach imitation of that reference policy.

### Install

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -e .
python -m pip install pytest
```

For NVIDIA GPU training, install a PyTorch build compatible with the installed NVIDIA driver using the official PyTorch installation selector. Verify with:

```powershell
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

### Generate dataset

```powershell
python scripts/generate_dataset.py --seed 42 --train-episodes 24 --validation-episodes 6 --test-episodes 6
```

Outputs: `data/processed/train.npz`, `validation.npz`, `test.npz`, and `manifest.json`. Splits use disjoint seed ranges so maps, rather than individual frames, are separated. Dataset files are generated locally and should not be committed if they become large.

### Train and evaluate

```powershell
python scripts/train_policy.py --epochs 20 --batch-size 32 --seed 42
python scripts/evaluate_policy.py
```

The training script automatically selects CUDA when PyTorch reports it available; otherwise it runs on CPU. The best validation checkpoint and training history are written under `models/checkpoints/`. The final test split is evaluated separately and must not be used for model selection.

### Tests

```powershell
python -m pytest -q
```

### Stage 2 deliverables

- `vision/renderer.py`: synthetic RGB camera observation renderer.
- `vision/dataset.py`: reproducible map-level dataset generation and manifest.
- `models/cnn.py`: lightweight CNN with three action logits.
- `training/data.py`: RGB tensor conversion and normalization.
- `scripts/train_policy.py`: supervised training, validation accuracy and confusion matrix.
- `scripts/evaluate_policy.py`: held-out test evaluation.
- `tests/test_vision.py`: renderer and CNN contract tests.

### Known limitations

- The renderer is top-down and synthetic; no camera perspective, depth, occlusion, lens distortion, or real-world domain shift is modeled.
- The expert policy's action labels depend on the A* route and current path-to-actions behavior. The learned model is not guaranteed to generalize to unseen geometry.
- The dataset generator currently samples two rectangular obstacles and retries maps that are not solvable by the current A* grid planner.
- Training and metrics have not been executed in this remote repository-editing session. Do not report accuracy, GPU use, training completion, or test success until the commands above are run locally and their outputs recorded.
- Closed-loop integration, ONNX export, latency benchmarking, quantization, and behavioral validation belong to later project stages.