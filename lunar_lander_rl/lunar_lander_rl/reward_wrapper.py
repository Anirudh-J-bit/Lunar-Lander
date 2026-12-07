import gymnasium as gym
import numpy as np


class RewardShapingWrapper(gym.Wrapper):
    """Adds small, interpretable shaping rewards to LunarLander.

    Observation layout:
      x, y, vx, vy, angle, angular_velocity, left_leg_contact, right_leg_contact

    The base Gymnasium reward is preserved. Shaping encourages progress toward
    the landing pad, low speed, upright posture, and reduced unnecessary thrust.
    """

    def __init__(self, env):
        super().__init__(env)
        self.previous_distance = None

    def reset(self, **kwargs):
        observation, info = self.env.reset(**kwargs)
        self.previous_distance = abs(float(observation[0]))
        return observation, info

    def step(self, action):
        observation, base_reward, terminated, truncated, info = self.env.step(action)

        x, y, vx, vy, angle, angular_velocity, left_leg, right_leg = observation
        distance = abs(float(x))

        # Positive when the lander moves horizontally closer to the landing pad.
        progress_reward = 1.5 * (self.previous_distance - distance)
        self.previous_distance = distance

        # Encourage an upright, stable lander near the ground.
        upright_reward = 0.15 * (1.0 - min(abs(float(angle)), np.pi) / np.pi)
        stability_penalty = 0.04 * (abs(float(vx)) + abs(float(vy)))
        rotation_penalty = 0.03 * abs(float(angular_velocity))

        # Discrete actions: 0 do nothing, 1 left engine, 2 main engine, 3 right engine.
        # This is a simple action-cost proxy, not a measurement of physical fuel.
        fuel_penalty = 0.03 if int(action) != 0 else 0.0
        if int(action) == 2:
            fuel_penalty += 0.04

        shaping_reward = (
            progress_reward
            + upright_reward
            - stability_penalty
            - rotation_penalty
            - fuel_penalty
        )

        # Extra terminal signal, in addition to LunarLander's native terminal reward.
        if terminated:
            safely_landed = bool(left_leg > 0.5 and right_leg > 0.5)
            shaping_reward += 100.0 if safely_landed else -100.0

        info["base_reward"] = float(base_reward)
        info["shaping_reward"] = float(shaping_reward)
        info["safe_landing"] = bool(
            terminated and left_leg > 0.5 and right_leg > 0.5
        )

        return observation, float(base_reward + shaping_reward), terminated, truncated, info
