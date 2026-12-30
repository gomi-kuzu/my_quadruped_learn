"""クッションを乗り越えられるかを、高さと柔らかさを固定して評価する。

ロボットをクッションの手前に置き、前進のコマンドで走らせて、クッションの向こう側まで進めた割合を出す。

    CUDA_VISIBLE_DEVICES=0 python tools/eval_cushion.py Xgo-Lite-Velocity-Cushion --checkpoint latest
"""
import argparse
import sys
from dataclasses import asdict
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_policy import resolve_checkpoint  # noqa: E402

import xgo_lite.tasks  # noqa: F401,E402
from mjlab.envs import ManagerBasedRlEnv  # noqa: E402
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper  # noqa: E402
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls  # noqa: E402
from xgo_lite import cushion as C  # noqa: E402


def run(task, ckpt, height, tau, speed, num_envs, seconds, device, start_x):
  cfg = load_env_cfg(task, play=True)
  agent_cfg = load_rl_cfg(task)
  cfg.scene.num_envs = num_envs
  tw = cfg.commands["twist"]
  tw.ranges.lin_vel_x, tw.ranges.lin_vel_y, tw.ranges.ang_vel_z = (speed, speed), (0.0, 0.0), (0.0, 0.0)
  tw.rel_standing_envs = 0.0
  cfg.curriculum = {}
  cfg.observations["actor"].enable_corruption = False
  mid = sum(C.TOP_HEIGHT_RANGE) / 2
  cfg.events["reset_base"].params["pose_range"] = {"x": (start_x, start_x), "y": (0, 0), "z": (0.0, 0.0), "yaw": (0, 0)}
  cfg.events["reset_cushion"].params["pose_range"] = {"x": (0, 0), "y": (0, 0), "z": (height - mid, height - mid), "yaw": (0, 0)}
  cfg.events["cushion_softness"].params["ranges"] = (tau, tau)

  env = ManagerBasedRlEnv(cfg=cfg, device=device)
  uenv = env
  env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
  runner = (load_runner_cls(task) or MjlabOnPolicyRunner)(env, asdict(agent_cfg), device=device)
  runner.load(str(ckpt), load_cfg={"actor": True}, strict=True, map_location=device)
  policy = runner.get_inference_policy(device=device)

  robot = uenv.scene["robot"]
  origin = uenv.scene.env_origins
  obs = env.get_observations()
  fell = torch.zeros(uenv.num_envs, dtype=torch.bool, device=device)
  max_x = torch.full((uenv.num_envs,), -9.0, device=device)
  for _ in range(int(seconds / uenv.step_dt)):
    with torch.no_grad():
      act = policy(obs)
    obs, _, dones, _ = env.step(act)
    fell |= dones.bool()
    x = (robot.data.root_link_pos_w[:, 0] - origin[:, 0])
    max_x = torch.maximum(max_x, torch.where(fell, torch.full_like(x, -9.0), x))
  cushion_far = C.CUSHION_X + C.HALF_X
  passed = (~fell) & (x > cushion_far + 0.05)
  stuck = (~fell) & (x < C.CUSHION_X - C.HALF_X)  # クッションの手前で止まっている
  env.close()
  return passed.float().mean().item(), fell.float().mean().item(), stuck.float().mean().item(), x.mean().item()


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("task")
  ap.add_argument("--checkpoint", default="latest")
  ap.add_argument("--heights", type=float, nargs="+", default=[0.01, 0.02, 0.03, 0.04])
  ap.add_argument("--taus", type=float, nargs="+", default=[0.03, 0.12])
  ap.add_argument("--speed", type=float, default=0.2)
  ap.add_argument("--num-envs", type=int, default=32)
  ap.add_argument("--seconds", type=float, default=12.0)
  ap.add_argument("--start-x", type=float, default=-0.06)
  ap.add_argument("--device", default="cuda:0")
  args = ap.parse_args()
  ckpt = resolve_checkpoint(args.task, args.checkpoint)
  print("checkpoint:", ckpt)
  print(f"{'高さ[cm]':>8} {'時定数':>6} | {'完走':>5} {'転倒':>5} {'手前で停止':>8} {'最終x[m]':>8}")
  for h in args.heights:
    for tau in args.taus:
      p, f, s, x = run(args.task, ckpt, h, tau, args.speed, args.num_envs, args.seconds, args.device, args.start_x)
      print(f"{h*100:8.1f} {tau:6.2f} | {p:5.2f} {f:5.2f} {s:8.2f} {x:8.3f}", flush=True)


if __name__ == "__main__":
  main()
