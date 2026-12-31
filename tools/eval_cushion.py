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
from xgo_lite.robot import get_xgo_robot_cfg
from xgo_lite import cushion as C
from xgo_lite.mdp import body_floor_contact, on_open_floor
from xgo_lite.tasks.cushion_v3 import BODY_FLOOR, body_floor_sensor  # noqa: E402


def run(task, ckpt, height, tau, speed, num_envs, seconds, device, start_x, hold=False, half_y=C.HALF_Y, body_collision=False, priority=0, jitter=False):
  cfg = load_env_cfg(task, play=True)
  agent_cfg = load_rl_cfg(task)
  cfg.scene.num_envs = num_envs
  cfg.scene.entities["cushion"] = C.get_cushion_cfg(half_y=half_y, priority=priority)
  # 床についた膝・すね・もも・胴体を数えるセンサ (衝突形状があるタスクだけ)。
  has_body = body_collision or "-V2" in task or "-V3" in task
  if has_body and all(x.name != BODY_FLOOR for x in cfg.scene.sensors):
    cfg.scene.sensors = tuple(cfg.scene.sensors) + (body_floor_sensor(),)
  if body_collision:
    cfg.scene.entities["robot"] = get_xgo_robot_cfg(body_collision=True)
  tw = cfg.commands["twist"]
  tw.ranges.lin_vel_x, tw.ranges.lin_vel_y, tw.ranges.ang_vel_z = (speed, speed), (0.0, 0.0), (0.0, 0.0)
  tw.heading_command = hold
  tw.ranges.heading = (0.0, 0.0) if hold else None
  tw.rel_heading_envs = 1.0 if hold else 0.0
  tw.rel_forward_envs = tw.rel_world_envs = 0.0
  if hold:  # 前方を向き続けるように旋回の指令を出す
    tw.heading_control_stiffness = 1.0
    tw.ranges.ang_vel_z = (-0.5, 0.5)
  tw.rel_standing_envs = 0.0
  cfg.curriculum = {}
  cfg.observations["actor"].enable_corruption = False
  mid = sum(C.TOP_HEIGHT_RANGE) / 2
  cfg.events["reset_base"].params["pose_range"] = {"x": (start_x, start_x), "y": (0, 0), "z": (0.0, 0.0), "yaw": (0, 0)}
  if jitter:  # 学習時の開始位置の範囲
    cfg.events["reset_base"].params["pose_range"] = {"x": (-0.12, 0.0), "y": (-0.04, 0.04), "z": (0.0, 0.01), "yaw": (-0.2, 0.2)}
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
  side = torch.zeros_like(fell)  # クッションの横へはみ出した
  far = torch.zeros_like(fell)  # 向こう側に着いた
  knee, height, floor_n = 0.0, 0.0, 0.0  # 平らな床の上にいるときの、膝などの接触と胴体の高さ
  for _ in range(int(seconds / uenv.step_dt)):
    with torch.no_grad():
      act = policy(obs)
    obs, _, dones, _ = env.step(act)
    fell |= dones.bool() & ~far
    pos = robot.data.root_link_pos_w - origin
    x, y = pos[:, 0], pos[:, 1]
    floor = on_open_floor(uenv)
    floor_n += floor.sum().item()
    height += pos[floor, 2].sum().item()
    if has_body:
      knee += (body_floor_contact(uenv, BODY_FLOOR)[floor] > 0).sum().item()
    live = ~far & ~fell
    side |= live & (x > C.CUSHION_X - C.HALF_X) & (y.abs() > half_y)
    far |= live & (x > C.CUSHION_X + C.HALF_X + 0.05)
  over, around, stuck = far & ~side, far & side, ~far & ~fell
  env.close()
  return [t.float().mean().item() for t in (over, around, fell, stuck)] + [
    knee / max(floor_n, 1) if has_body else float("nan"), 100 * height / max(floor_n, 1)]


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
  ap.add_argument("--heading-hold", action="store_true", help="前方を向き続けるように旋回の指令を出す")
  ap.add_argument("--jitter", action="store_true", help="開始位置と向きを、学習時と同じ範囲でばらつかせる")
  ap.add_argument("--half-y", type=float, default=C.HALF_Y, help="クッションの幅の半分 [m]")
  ap.add_argument("--body-collision", action="store_true", help="胴体・もも・すねの衝突も有効にする")
  ap.add_argument("--cushion-priority", type=int, default=2, help="足先の priority は 1。0 だとクッションの柔らかさが無視される (V1 の学習時の設定)")
  ap.add_argument("--device", default="cuda:0")
  args = ap.parse_args()
  ckpt = resolve_checkpoint(args.task, args.checkpoint)
  print("checkpoint:", ckpt)
  print(f"{'高さ[cm]':>8} {'時定数':>6} | {'越えた':>5} {'回り込み':>5} {'転倒':>5} {'未到達':>5} {'床で膝':>5} {'胴体高cm':>6}")
  for h in args.heights:
    for tau in args.taus:
      r = run(args.task, ckpt, h, tau, args.speed, args.num_envs, args.seconds, args.device, args.start_x, args.heading_hold, args.half_y, args.body_collision, args.cushion_priority, args.jitter)
      print(f"{h*100:8.1f} {tau:6.2f} | " + " ".join(f"{v:7.2f}" for v in r), flush=True)


if __name__ == "__main__":
  main()
