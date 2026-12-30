"""学習済みの方策を固定のコマンドで走らせ、歩き方を数値で評価する (ヘッドレス)。

    CUDA_VISIBLE_DEVICES=0 python tools/eval_policy.py Xgo-Lite-Velocity-Flat --checkpoint latest \
        --cmd 0.2 0 0 --num-envs 64 --seconds 10

出力: 実際の速度とコマンドの差、進行方向のずれ、足の接地割合 (duty)、歩数、胴体の高さと傾き、転倒率。
"""
import argparse
from dataclasses import asdict
from pathlib import Path

import torch

import xgo_lite.tasks  # noqa: F401  (タスク登録)
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
from mjlab.utils.os import get_checkpoint_path


def resolve_checkpoint(task: str, spec: str) -> Path:
  if spec != "latest":
    return Path(spec)
  root = Path("logs/rsl_rl") / load_rl_cfg(task).experiment_name
  return get_checkpoint_path(root, ".*", ".*")


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("task")
  ap.add_argument("--checkpoint", default="latest")
  ap.add_argument("--cmd", type=float, nargs=3, default=[0.2, 0.0, 0.0], metavar=("VX", "VY", "WZ"))
  ap.add_argument("--num-envs", type=int, default=64)
  ap.add_argument("--seconds", type=float, default=10.0)
  ap.add_argument("--device", default="cuda:0")
  args = ap.parse_args()

  env_cfg = load_env_cfg(args.task, play=True)
  agent_cfg = load_rl_cfg(args.task)
  env_cfg.scene.num_envs = args.num_envs
  # コマンドを固定する。
  tw = env_cfg.commands["twist"]
  vx, vy, wz = args.cmd
  tw.ranges.lin_vel_x, tw.ranges.lin_vel_y, tw.ranges.ang_vel_z = (vx, vx), (vy, vy), (wz, wz)
  tw.rel_standing_envs = 0.0
  tw.rel_heading_envs = 0.0
  tw.heading_command = False
  tw.ranges.heading = None
  env_cfg.curriculum = {}
  env_cfg.observations["actor"].enable_corruption = False

  env = ManagerBasedRlEnv(cfg=env_cfg, device=args.device)
  uenv = env
  env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
  ckpt = resolve_checkpoint(args.task, args.checkpoint)
  print("checkpoint:", ckpt)
  runner = (load_runner_cls(args.task) or MjlabOnPolicyRunner)(env, asdict(agent_cfg), device=args.device)
  runner.load(str(ckpt), load_cfg={"actor": True}, strict=True, map_location=args.device)
  policy = runner.get_inference_policy(device=args.device)

  robot = uenv.scene["robot"]
  feet = uenv.scene["feet_ground_contact"]
  dt = uenv.step_dt
  n_steps = int(args.seconds / dt)
  skip = int(1.0 / dt)  # 最初の 1 秒は除く
  obs = env.get_observations()
  acc = {k: [] for k in ("vx", "vy", "wz", "z", "tilt", "contact")}
  falls = torch.zeros(uenv.num_envs, dtype=torch.bool, device=uenv.device)
  yaw0 = None
  for t in range(n_steps):
    with torch.no_grad():
      act = policy(obs)
    obs, _, dones, _ = env.step(act)
    falls |= dones.bool() & (t < n_steps - 1) & (uenv.episode_length_buf < 2)
    if t == skip:
      yaw0 = robot.data.root_link_quat_w.clone()
    if t >= skip:
      lv, av = robot.data.root_link_lin_vel_b, robot.data.root_link_ang_vel_b
      acc["vx"].append(lv[:, 0]); acc["vy"].append(lv[:, 1]); acc["wz"].append(av[:, 2])
      acc["z"].append(robot.data.root_link_pos_w[:, 2])
      g = robot.data.projected_gravity_b
      acc["tilt"].append(torch.rad2deg(torch.acos((-g[:, 2]).clamp(-1, 1))))
      acc["contact"].append((feet.data.found > 0).float())  # [N, 4]
  S = {k: torch.stack(v) for k, v in acc.items()}  # [T, N, ...]
  T = S["vx"].shape[0]
  contact = S["contact"]  # [T, N, 4]
  duty = contact.mean(dim=(0, 1))
  touchdowns = ((contact[1:] > 0.5) & (contact[:-1] < 0.5)).float().sum(dim=0).mean(dim=0) / (T * dt)  # 脚ごとの着地回数/秒
  print(f"\n=== {args.task}  cmd=({vx}, {vy}, {wz})  envs={uenv.num_envs}  {args.seconds}s ===")
  for name, c in (("vx", vx), ("vy", vy), ("wz", wz)):
    m = S[name].mean(); sd = S[name].mean(dim=0).std()
    print(f"{name}: 実測 {m:+.3f}  (コマンド {c:+.3f}, 環境間のばらつき {sd:.3f})")
  print(f"胴体の高さ: {S['z'].mean():.3f} m   傾き: {S['tilt'].mean():.1f}° (最大 {S['tilt'].max():.1f}°)")
  print("足の接地割合 (FR FL RR RL):", " ".join(f"{d:.2f}" for d in duty.tolist()))
  print("足ごとの着地回数/秒    :", " ".join(f"{f:.2f}" for f in touchdowns.tolist()))
  print("同時に接地している足の数の平均:", f"{contact.sum(-1).mean():.2f}")
  print(f"転倒 (途中でリセット) した環境: {int((uenv.episode_length_buf < skip).sum())}/{uenv.num_envs}")
  env.close()


if __name__ == "__main__":
  main()
