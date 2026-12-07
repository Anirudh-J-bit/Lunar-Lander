import argparse
import gymnasium as gym
from stable_baselines3 import PPO

from lunar_lander_rl.reward_wrapper import RewardShapingWrapper


def main():
    parser = argparse.ArgumentParser(description="Watch a trained LunarLander agent")
    parser.add_argument("--model", default="models/ppo_lunar_lander")
    parser.add_argument("--episodes", type=int, default=5)
    parser.add_argument("--no-render", action="store_true")
    # Display options (visual only; they never affect the agent or the physics)
    parser.add_argument("--classic-render", action="store_true",
                        help="use Gymnasium's original built-in renderer")
    parser.add_argument("--width", type=int, default=1000,
                        help="window width in pixels for the cinematic renderer")
    parser.add_argument("--fps", type=int, default=50,
                        help="playback speed (50 = real time, 0 = as fast as possible)")
    parser.add_argument("--save-video", default=None, metavar="FILE.mp4",
                        help="also record the cinematic render to an MP4 file")
    parser.add_argument("--no-window", action="store_true",
                        help="with --save-video: record without opening a window")
    args = parser.parse_args()

    # The cinematic renderer only reads the simulator state, so the environment
    # itself is created without a built-in render mode.
    cinematic = not args.no_render and not args.classic_render
    render_mode = None
    if not args.no_render and args.classic_render:
        render_mode = "human"
    env = gym.make("LunarLander-v3", render_mode=render_mode)
    env = RewardShapingWrapper(env)
    model = PPO.load(args.model)

    renderer = None
    if cinematic:
        from lunar_lander_rl.renderer import LunarRenderer
        renderer = LunarRenderer(width=args.width, fps=args.fps,
                                 show=not args.no_window, video_path=args.save_video)

    successes = 0
    played = 0
    for episode in range(1, args.episodes + 1):
        observation, info = env.reset()
        if renderer:
            renderer.begin_episode(env, episode, args.episodes)
        total_reward = 0.0
        done = False
        window_open = True

        while not done:
            action, _ = model.predict(observation, deterministic=True)
            observation, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            done = terminated or truncated
            if renderer:
                window_open = renderer.draw(action, total_reward, terminated, truncated, info)
                if not window_open:
                    break

        if not window_open:
            break
        if renderer:
            window_open = renderer.outro(2.0)

        landed = bool(info.get("safe_landing", False))
        successes += int(landed)
        played += 1
        print(
            f"Episode {episode}: reward={total_reward:.1f}, "
            f"safe_landing={landed}"
        )
        if not window_open:
            break

    print(f"Safe landings: {successes}/{args.episodes if played == args.episodes else played}")
    if renderer:
        renderer.close()
    env.close()


if __name__ == "__main__":
    main()
