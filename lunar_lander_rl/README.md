# LunarLander RL — PPO + Reward Shaping

Train a neural-network agent to land a spacecraft in Gymnasium's
`LunarLander-v3` using PPO (Proximal Policy Optimization) from
Stable-Baselines3. The project uses free, open-source Python tools.

## 1. Requirements

- Python 3.10 or 3.11 recommended
- A laptop; a dedicated GPU is not required
- Internet connection for the first package installation

## 2. Create and activate a virtual environment

### Windows (PowerShell)

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks activation, use Command Prompt:

```bat
.venv\Scripts\activate.bat
```

### macOS / Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## 3. Train

```bash
python train.py
```

Default training is 300,000 environment steps. For a quick smoke test:

```bash
python train.py --steps 10000 --run-name test_run
```

The final model is saved under `models/`. The best evaluation checkpoint is
saved under `models/best/`. Evaluation logs are written to `logs/eval/`.

## 4. Watch the trained agent

```bash
python evaluate.py --model models/ppo_lunar_lander --episodes 5
```

The default view is a cinematic renderer (`lunar_lander_rl/renderer.py`). It only
reads the simulator state, so the agent, physics and rewards are unchanged.
Controls: `SPACE` pause, `ESC` quit. Options:

```bash
python evaluate.py --width 1280                  # bigger window (default 1000)
python evaluate.py --save-video landing.mp4      # also record an MP4
python evaluate.py --save-video landing.mp4 --no-window   # record only
python evaluate.py --classic-render              # original Gymnasium view
```

For a headless evaluation:

```bash
python evaluate.py --model models/ppo_lunar_lander --episodes 20 --no-render
```

## Reward shaping

The wrapper preserves the environment's original reward and adds:
- A small positive reward when horizontal distance to the landing pad decreases
- A posture bonus for staying upright
- Penalties for high movement speed and rotation
- A small action-cost proxy for engine use
- An extra terminal bonus for both landing legs contacting the ground, or a
  penalty for an unsuccessful termination

The environment's own reward already contains useful landing-related signals.
The extra terminal bonus is therefore deliberately additive. Tune the weights
in `lunar_lander_rl/reward_wrapper.py` if the agent learns unstable behavior.

**Fuel note:** LunarLander-v3 does not expose a physical fuel tank reading.
The action penalty is a simple proxy for engine use, not a true fuel simulation.

## What to expect

A 10,000-step run only checks that installation and training work. It is not
expected to produce reliable landings. Try 300,000 steps first, then 500,000
to 1,000,000 or more if your laptop can handle it. Learning speed varies with
hardware, random seeds, and reward weights. A successful landing is not
guaranteed in a fixed time.

## Project structure

```text
lunar_lander_rl/
├── lunar_lander_rl/
│   ├── __init__.py
│   ├── renderer.py
│   └── reward_wrapper.py
├── models/
├── logs/
├── train.py
├── evaluate.py
└── requirements.txt
```

## Tools

- Gymnasium + Box2D — open-source physics simulator
- Stable-Baselines3 — open-source PPO implementation
- PyTorch — neural-network backend
- NumPy — numerical operations
