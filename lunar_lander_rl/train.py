from pathlib import Path
import argparse

import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.monitor import Monitor

from lunar_lander_rl.reward_wrapper import RewardShapingWrapper


def make_env(render_mode=None):
    env = gym.make("LunarLander-v3", render_mode=render_mode)
    env = RewardShapingWrapper(env)
    return Monitor(env)


def main():
    parser = argparse.ArgumentParser(description="Train PPO on LunarLander-v3")
    parser.add_argument("--steps", type=int, default=300_000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--run-name", default="ppo_lunar_lander")
    args = parser.parse_args()

    Path("models").mkdir(exist_ok=True)
    Path("logs/eval").mkdir(parents=True, exist_ok=True)

    train_env = make_env()
    eval_env = make_env()

    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path="models/best",
        log_path="logs/eval",
        eval_freq=10_000,
        n_eval_episodes=10,
        deterministic=True,
        render=False,
    )

    # PPO setup: a compact neural policy trained with Proximal Policy Optimization.
    model = PPO(
        "MlpPolicy",
        train_env,
        learning_rate=3e-4,
        n_steps=2048,
        batch_size=64,
        gamma=0.99,
        gae_lambda=0.95,
        ent_coef=0.01,
        verbose=1,
        seed=args.seed,
        tensorboard_log="logs/tensorboard",
    )

    model.learn(
        total_timesteps=args.steps,
        callback=eval_callback,
        progress_bar=True,
    )

    model.save(f"models/{args.run_name}")
    print(f"Training complete. Model saved to models/{args.run_name}.zip")

    train_env.close()
    eval_env.close()


if __name__ == "__main__":
    main()
