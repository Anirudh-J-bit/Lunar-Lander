# LunarLander RL: PPO with Reward Shaping and a Cinematic Renderer

Train a neural-network agent to land a spacecraft in Gymnasium's `LunarLander-v3`
using Proximal Policy Optimization (PPO) from Stable-Baselines3, then watch it
land in a custom-built animated scene.

The agent is never given landing rules. It learns a policy purely from rewards
and penalties collected through repeated simulation.

## Features

- **PPO agent** (`MlpPolicy`) trained with Stable-Baselines3 and PyTorch
- **Custom reward shaping** layered on top of the environment's native reward
- **Periodic evaluation** during training, with the best checkpoint saved automatically
- **Cinematic renderer** (render-only, never affects physics or the agent): lunar
  terrain, Earth and stars, Apollo-style lander, engine plume and dust, zooming
  camera, crash explosion, live telemetry HUD, optional MP4 recording

## Requirements

- Python **3.10 or 3.11** (newer versions may fail to build Box2D)
- No GPU required
- Internet connection for the first installation

Dependencies (`requirements.txt`):

```text
gymnasium[box2d]>=1.0.0
stable-baselines3[extra]>=2.4.0
numpy>=1.24
```

The renderer uses OpenCV (installed with `stable-baselines3[extra]`) and pygame
(installed with `gymnasium[box2d]`). No extra packages are needed.

## Installation

**Windows (PowerShell)**

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks activation, use Command Prompt: `.venv\Scripts\activate.bat`

**macOS / Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Usage

### 1. Train

```bash
python train.py
```

| Argument | Default | Description |
|---|---|---|
| `--steps` | `300000` | Total environment steps |
| `--seed` | `42` | Random seed |
| `--run-name` | `ppo_lunar_lander` | Name of the saved model |

Quick smoke test (checks installation only; not expected to land reliably):

```bash
python train.py --steps 10000 --run-name test_run
```

Outputs:

| Path | Content |
|---|---|
| `models/<run-name>.zip` | Final model |
| `models/best/best_model.zip` | Best checkpoint from periodic evaluation |
| `logs/eval/` | Evaluation logs |
| `logs/tensorboard/` | TensorBoard logs (`tensorboard --logdir logs/tensorboard`) |

### 2. Watch the agent

```bash
python evaluate.py --model models/ppo_lunar_lander --episodes 5
```

| Argument | Default | Description |
|---|---|---|
| `--model` | `models/ppo_lunar_lander` | Path to the model (without `.zip`) |
| `--episodes` | `5` | Number of episodes |
| `--no-render` | off | Headless evaluation, no animation |
| `--classic-render` | off | Use Gymnasium's original built-in renderer |
| `--width` | `1000` | Window width in pixels (height follows a 3:2 ratio) |
| `--fps` | `50` | Playback speed (`50` = real time, `0` = unlimited) |
| `--save-video FILE.mp4` | none | Also record the animation to an MP4 file |
| `--no-window` | off | With `--save-video`: record without opening a window |

Window controls: `SPACE` pauses, `ESC` or closing the window quits.

Examples:

```bash
python evaluate.py --model models/best/best_model --episodes 10
python evaluate.py --episodes 20 --no-render            # measure success rate
python evaluate.py --save-video landing.mp4             # watch and record
python evaluate.py --save-video landing.mp4 --no-window # record only
```

Console output per episode:

```text
Episode 1: reward=245.3, safe_landing=True
Safe landings: 1/1
```

The printed reward includes the shaping terms (see below). `safe_landing` is
`True` when the episode terminated with both legs in contact with the ground.

## Environment

- **Environment:** `LunarLander-v3` (discrete actions)
- **Observation (8 values):** x, y, vx, vy, angle, angular velocity, left-leg contact, right-leg contact
- **Actions:** `0` do nothing, `1` left orientation engine, `2` main engine, `3` right orientation engine

## Reward shaping

`RewardShapingWrapper` (`lunar_lander_rl/reward_wrapper.py`) keeps the
environment's original reward and adds, at every step:

| Term | Formula | Effect |
|---|---|---|
| Progress | `+1.5 * (previous_distance - distance)` | Reward for moving horizontally toward the pad |
| Upright | `+0.15 * (1 - |angle| / pi)` | Reward for staying level |
| Speed penalty | `-0.04 * (|vx| + |vy|)` | Discourages fast movement |
| Rotation penalty | `-0.03 * |angular velocity|` | Discourages spinning |
| Action cost | `-0.03` for any engine, `-0.04` extra for the main engine | Discourages wasteful thrusting |
| Terminal bonus | `+100` if terminated with both legs touching, otherwise `-100` | Rewards landing, penalizes crashing |

Notes:

- The terminal bonus is additive to the environment's own landing/crash reward.
- `LunarLander-v3` exposes no fuel reading. The action cost is a proxy for engine
  use, not a fuel simulation.
- Tune the weights in `reward_wrapper.py` if the agent learns unstable behavior.

## PPO configuration

Set in `train.py`:

| Parameter | Value |
|---|---|
| Policy | `MlpPolicy` |
| Learning rate | `3e-4` |
| `n_steps` | `2048` |
| Batch size | `64` |
| Gamma | `0.99` |
| GAE lambda | `0.95` |
| Entropy coefficient | `0.01` |
| Evaluation | every 10,000 steps, 10 episodes, deterministic |

## Renderer

`lunar_lander_rl/renderer.py` reads the simulator state (lander, legs, terrain,
landing pad) and draws the scene with NumPy and OpenCV, displayed through pygame.
It does not modify physics, rewards, observations or actions, so the agent behaves
identically with any renderer.

Shown in the scene:

- Starfield, Earth, distant lunar horizon, lit terrain with craters and rocks
- Landing pad with hazard stripes, flags, beacons and runway lights
- Lander with sun-cast shadow, main-engine plume, thruster jets, dust, touchdown shake
- Camera that zooms in during the final approach
- Crash explosion with debris; outcome banner (safe landing, crash, time limit)
- HUD: altitude, vertical and horizontal speed, attitude, pad offset, engine status, score

HUD units are cosmetic (1 world unit is displayed as 4 m).

## Project structure

```text
lunar_lander_rl/
├── lunar_lander_rl/
│   ├── __init__.py
│   ├── renderer.py          # cinematic renderer (render-only)
│   └── reward_wrapper.py    # reward shaping
├── models/                  # created by train.py
├── logs/                    # created by train.py
├── train.py
├── evaluate.py
├── requirements.txt
└── README.md
```

## Troubleshooting

| Problem | Fix |
|---|---|
| `ModuleNotFoundError: lunar_lander_rl` | Run commands from the folder that directly contains `train.py` and `evaluate.py` |
| `FileNotFoundError` when evaluating | Train first, and make sure `--model` matches a file in `models/` (omit `.zip`) |
| Box2D fails to install | Use Python 3.10 or 3.11 and recreate the virtual environment |
| Window too large for the screen | Lower `--width`, for example `--width 800` |
| No window on a server or remote machine | Use `--no-render`, or `--save-video FILE.mp4 --no-window` |
| Animation runs slowly | Lower `--width`; close other heavy applications |

## Expectations

A 10,000-step run only verifies that installation and training work. Start with
300,000 steps, then 500,000 to 1,000,000 or more if your hardware allows. Learning
speed varies with hardware, random seeds and reward weights, and a successful
landing is not guaranteed within a fixed training time.

## Tools

- [Gymnasium](https://gymnasium.farama.org/) with Box2D: physics simulation
- [Stable-Baselines3](https://stable-baselines3.readthedocs.io/): PPO implementation
- [PyTorch](https://pytorch.org/): neural-network backend
- NumPy, OpenCV, pygame: numerics, rendering, window display
