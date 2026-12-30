"""学習済みポリシー(または --random)を実行して MuJoCo ビューアで再生する.

    python rl/play.py --cmd 0.3 0 0
    python rl/play.py --random        # 未学習: ランダム行動
"""
import argparse
import functools
import pickle
import time
from pathlib import Path

import jax
import jax.numpy as jp
import mujoco
import mujoco.viewer
import numpy as np
from brax.training.acme import running_statistics
from brax.training.agents.ppo import networks as ppo_networks

from xgo_lite2_env import XgoLite2Joystick

PARAMS = Path(__file__).resolve().parent / "checkpoints" / "params.pkl"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cmd", type=float, nargs=3, default=[0.3, 0.0, 0.0])
    ap.add_argument("--random", action="store_true")
    ap.add_argument("--steps", type=int, default=1000)
    args = ap.parse_args()

    env = XgoLite2Joystick()
    reset, step = jax.jit(env.reset), jax.jit(env.step)

    if args.random:
        rng = jax.random.PRNGKey(0)
        policy = lambda obs, k: jax.random.uniform(k, (env.action_size,), minval=-1, maxval=1)
    else:
        with open(PARAMS, "rb") as f:
            params = pickle.load(f)
        nets = ppo_networks.make_ppo_networks(
            env.observation_size, env.action_size,
            policy_hidden_layer_sizes=(128,) * 4,
            value_hidden_layer_sizes=(256,) * 4,
            policy_obs_key="state", value_obs_key="state",
            preprocess_observations_fn=running_statistics.normalize,
        )
        make_inference = ppo_networks.make_inference_fn(nets)
        infer = jax.jit(make_inference(params, deterministic=True))
        policy = lambda obs, k: infer(obs, k)[0]

    state = reset(jax.random.PRNGKey(1))
    state.info["command"] = jp.array(args.cmd)
    key = jax.random.PRNGKey(2)
    qpos = []
    for _ in range(args.steps):
        key, k = jax.random.split(key)
        state = step(state, policy(state.obs, k))
        qpos.append(np.asarray(state.data.qpos))
        if float(state.done) > 0:
            break

    model = env.mj_model
    data = mujoco.MjData(model)
    with mujoco.viewer.launch_passive(model, data) as v:
        while v.is_running():
            for q in qpos:
                if not v.is_running():
                    break
                data.qpos[:] = q
                mujoco.mj_forward(model, data)
                v.sync()
                time.sleep(env._dt)


if __name__ == "__main__":
    main()
