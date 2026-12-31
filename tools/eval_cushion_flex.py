"""画像なしの方策を、本物の柔軟体 (flex) のクッションの上で走らせて評価する (sim to sim の検証)。

学習は柔らかい箱で行っているので、変形するクッションでも越えられるかを見る。
flex は Euler・刻み 0.002 s が必要なので、制御周期 0.02 s はそのままに decimation を 10 にする。

    MUJOCO_GL=egl CUDA_VISIBLE_DEVICES=0 python tools/eval_cushion_flex.py Xgo-Lite-Velocity-Cushion \\
        --checkpoint <model.pt> --heights 0.02 0.03 0.04 --youngs 3e3 1e4
"""
import argparse
import sys
from dataclasses import asdict
from pathlib import Path

import mujoco
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_policy import resolve_checkpoint  # noqa: E402

import xgo_lite.tasks  # noqa: F401,E402
from mjlab.envs import ManagerBasedRlEnv  # noqa: E402
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper  # noqa: E402
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls  # noqa: E402
from xgo_lite import cushion as C  # noqa: E402


def make_cfg(task, height, young, speed, num_envs, start_x, contact_tc=0.01, radius=0.008, mass=0.3, dt=0.002, kind="cushion", blanket_side=0.5, blanket_opts=None):
  cfg = load_env_cfg(task, play=True)
  cfg.scene.num_envs = num_envs
  # flex は mocap の下に置けないので、エンティティにせずシーンの worldbody に直接足す。
  # 並列環境はそれぞれ独立した世界なので、全環境のクッションが同じ座標でよい
  # (そのため env_spacing = 0 で、ロボットの原点も全環境で揃える)。
  cfg.scene.entities.pop("cushion")
  cfg.scene.env_spacing = 0.0
  if kind == "blanket":
    mk = lambda: C.get_blanket_spec(**{"side": blanket_side, "young": young, **(blanket_opts or {})})
  else:
    mk = lambda: C.get_flex_spec(height, young, contact_tc=contact_tc, mass=mass)
  cfg.scene.spec_fn = lambda spec: spec.attach(mk(), prefix="cushion/", frame=spec.worldbody.add_frame(pos=(C.CUSHION_X, 0, 0)))
  # 足先の高さのレイキャスト (報酬と critic の観測だけが使う) は flex に未対応でクラッシュするので外す。
  # 方策 (actor) の入力には関係しない。
  cfg.scene.sensors = tuple(x for x in cfg.scene.sensors if x.name != "foot_height_scan")
  cfg.observations["critic"].terms.pop("foot_height", None)
  for r in ("foot_clearance", "foot_swing_height"):
    cfg.rewards.pop(r, None)
  # クッションのエンティティを参照するイベント (色のランダム化など) は外す。
  for k in [k for k, v in cfg.events.items() if "cushion" in k and k != "reset_base"]:
    cfg.events.pop(k)
  cfg.events.pop("cushion_softness", None)
  cfg.events.pop("reset_cushion", None)
  cfg.events["reset_base"].params["pose_range"] = {"x": (start_x, start_x), "y": (0, 0), "z": (0, 0), "yaw": (0, 0)}
  tw = cfg.commands["twist"]
  tw.ranges.lin_vel_x, tw.ranges.lin_vel_y, tw.ranges.ang_vel_z = (speed, speed), (0.0, 0.0), (0.0, 0.0)
  tw.rel_standing_envs = 0.0
  cfg.curriculum = {}
  cfg.observations["actor"].enable_corruption = False
  # flex: Euler + dt 0.002 (制御周期 0.02 s を保つ)
  cfg.sim.mujoco.timestep = dt
  cfg.sim.mujoco.integrator = "euler"
  cfg.decimation = round(0.02 / dt)
  cfg.sim.njmax = 3000  # flex は接触と拘束が多い
  cfg.sim.nconmax = 1500
  return cfg


def run(task, ckpt, height, young, speed, num_envs, seconds, device, start_x, mass, dt):
  cfg = make_cfg(task, height, young, speed, num_envs, start_x, mass=mass, dt=dt)
  agent_cfg = load_rl_cfg(task)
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
  for _ in range(int(seconds / uenv.step_dt)):
    with torch.no_grad():
      act = policy(obs)
    obs, _, dones, _ = env.step(act)
    fell |= dones.bool()
    x = robot.data.root_link_pos_w[:, 0] - origin[:, 0]
  far = C.CUSHION_X + C.HALF_X
  passed = (~fell) & (x > far + 0.05)
  stuck = (~fell) & (x < C.CUSHION_X - C.HALF_X)
  bad = (~torch.isfinite(x)).float().mean().item()
  env.close()
  return passed.float().mean().item(), fell.float().mean().item(), stuck.float().mean().item(), x.mean().item(), bad


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("task")
  ap.add_argument("--checkpoint", default="latest")
  ap.add_argument("--heights", type=float, nargs="+", default=[0.02, 0.03, 0.04])
  ap.add_argument("--youngs", type=float, nargs="+", default=[1e3, 3e3])
  ap.add_argument("--speed", type=float, default=0.2)
  ap.add_argument("--num-envs", type=int, default=16)
  ap.add_argument("--seconds", type=float, default=12.0)
  ap.add_argument("--start-x", type=float, default=-0.06)
  ap.add_argument("--mass", type=float, default=0.3, help="クッションの質量 [kg]")
  ap.add_argument("--dt", type=float, default=0.001, help="シミュレーション刻み [s]。0.002 だとヤング率によっては発散する")
  ap.add_argument("--device", default="cuda:0")
  args = ap.parse_args()
  ckpt = resolve_checkpoint(args.task, args.checkpoint)
  print("checkpoint:", ckpt)
  print(f"{'高さ[cm]':>8} {'ヤング率':>8} | {'完走':>5} {'転倒':>5} {'手前で停止':>8} {'最終x[m]':>8} {'NaN':>4}")
  for h in args.heights:
    for y in args.youngs:
      p, f, s, x, bad = run(args.task, ckpt, h, y, args.speed, args.num_envs, args.seconds, args.device, args.start_x, args.mass, args.dt)
      print(f"{h*100:8.1f} {y:8.0e} | {p:5.2f} {f:5.2f} {s:8.2f} {x:8.3f} {bad:4.2f}", flush=True)


if __name__ == "__main__":
  main()
