"""Brax PPO で Xgo_lite3 を学習する.

    python rl/train.py [--timesteps 100000000] [--envs 4096]
"""
import argparse
import functools
import pickle
import time
from pathlib import Path

from brax.training.agents.ppo import networks as ppo_networks
from brax.training.agents.ppo import train as ppo
from mujoco_playground import wrapper

from xgo_lite3_env import XgoLite3Joystick

OUT = Path(__file__).resolve().parent / "checkpoints"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--timesteps", type=int, default=100_000_000)
    ap.add_argument("--envs", type=int, default=4096)
    args = ap.parse_args()

    env = XgoLite3Joystick()
    t0 = time.time()

    def progress(step, metrics):
        print(f"[{time.time()-t0:6.0f}s] step={step:>11,} "
              f"reward={metrics['eval/episode_reward']:.2f} "
              f"len={metrics['eval/avg_episode_length']:.0f}", flush=True)

    train_fn = functools.partial(
        ppo.train,
        num_timesteps=args.timesteps,
        num_evals=10,
        episode_length=env._config.episode_length,
        action_repeat=1,
        num_envs=args.envs,
        batch_size=256,
        num_minibatches=32,
        unroll_length=20,
        num_updates_per_batch=4,
        discounting=0.97,
        learning_rate=3e-4,
        entropy_cost=1e-2,
        reward_scaling=1.0,
        normalize_observations=True,
        max_grad_norm=1.0,
        network_factory=functools.partial(
            ppo_networks.make_ppo_networks,
            policy_hidden_layer_sizes=(128,) * 4,
            value_hidden_layer_sizes=(256,) * 4,
            policy_obs_key="state",
            value_obs_key="state",
        ),
        seed=1,
    )
    _, params, _ = train_fn(
        environment=env,
        progress_fn=progress,
        wrap_env_fn=wrapper.wrap_for_brax_training,
    )
    OUT.mkdir(exist_ok=True)
    with open(OUT / "params.pkl", "wb") as f:
        pickle.dump(params, f)
    print("saved:", OUT / "params.pkl")


if __name__ == "__main__":
    main()
