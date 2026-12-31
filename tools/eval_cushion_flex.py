"""学習済みの方策を、本物の柔軟体 (flex) のクッションの上で走らせて評価する (sim to sim の検証)。

学習は柔らかい箱で行っているので、変形するクッションでも越えられるかを見る。
flex は Euler・刻み 0.001 s で動かし、制御周期 0.02 s はそのままに decimation を 20 にする。
割合の数え方は tools/eval_cushion.py と同じ (クッションの幅の中で越えたものだけを「越えた」とする)。

    MUJOCO_GL=egl CUDA_VISIBLE_DEVICES=0 python tools/eval_cushion_flex.py Xgo-Lite-Velocity-Cushion-Camera-V3 \\
        --checkpoint <model.pt> --heights 0.04 0.05 --youngs 3e3 1e4 --heading-hold --jitter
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
from xgo_lite.mdp import body_floor_contact, on_open_floor  # noqa: E402
from xgo_lite.tasks.cushion_v3 import BODY_FLOOR, body_floor_sensor  # noqa: E402


def set_heading_hold(tw):
  """前方を向き続けるように旋回の指令を出す。"""
  tw.heading_command, tw.ranges.heading, tw.rel_heading_envs = True, (0.0, 0.0), 1.0
  tw.rel_forward_envs = tw.rel_world_envs = 0.0
  tw.heading_control_stiffness, tw.ranges.ang_vel_z = 1.0, (-0.5, 0.5)


JITTER = {"x": (-0.12, 0.0), "y": (-0.04, 0.04), "z": (0.0, 0.01), "yaw": (-0.2, 0.2)}  # 学習時の開始位置の範囲


def geometry(kind):
  """クッションの中心 x と、前後・左右の幅の半分 [m]。"""
  return (C.ZABUTON_X, C.ZABUTON_HALF, C.ZABUTON_HALF) if kind == "zabuton" else (C.CUSHION_X, C.HALF_X, C.HALF_Y)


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
  elif kind == "zabuton":
    mk = lambda: C.get_zabuton_spec(height, young)
  else:
    mk = lambda: C.get_flex_spec(height, young, contact_tc=contact_tc, mass=mass)
  cfg.scene.spec_fn = lambda spec: spec.attach(mk(), prefix="cushion/", frame=spec.worldbody.add_frame(pos=(geometry(kind)[0], 0, 0)))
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
  if kind == "zabuton":
    C.use_discrete(cfg)
  cfg.sim.njmax = 3000  # flex は接触と拘束が多い
  cfg.sim.nconmax = 1500
  return cfg


def run(task, ckpt, height, young, speed, num_envs, seconds, device, start_x, mass, dt, hold=False, jitter=False, seed=None, kind="cushion"):
  cx, hx, hy = geometry(kind)
  cfg = make_cfg(task, height, young, speed, num_envs, start_x, mass=mass, dt=dt, kind=kind)
  if seed is not None:
    cfg.seed = seed
  if hold:
    set_heading_hold(cfg.commands["twist"])
  if jitter:
    cfg.events["reset_base"].params["pose_range"] = dict(JITTER)
  has_body = "-V2" in task or "-V3" in task  # すね・胴体の衝突形状があるタスク
  if has_body and all(x.name != BODY_FLOOR for x in cfg.scene.sensors):
    cfg.scene.sensors = tuple(cfg.scene.sensors) + (body_floor_sensor(),)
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
  side, far, nan = torch.zeros_like(fell), torch.zeros_like(fell), torch.zeros_like(fell)
  knee, floor_n = 0.0, 0.0
  for _ in range(int(seconds / uenv.step_dt)):
    with torch.no_grad():
      act = policy(obs)
    obs, _, dones, _ = env.step(act)
    pos = robot.data.root_link_pos_w - origin
    x, y = pos[:, 0], pos[:, 1]
    # 発散した環境は、転倒や未到達に混ぜず、別に数える
    nan |= ~far & ~fell & ~(torch.isfinite(pos).all(dim=1) & torch.isfinite(act).all(dim=1))
    fell |= dones.bool() & ~far & ~nan
    live = ~far & ~fell & ~nan
    side |= live & (x > cx - hx) & (y.abs() > hy)
    far |= live & (x > cx + hx + 0.05)
    floor = on_open_floor(uenv, center=cx, half_x=hx)
    floor_n += floor.sum().item()
    if has_body:
      knee += (body_floor_contact(uenv, BODY_FLOOR)[floor] > 0).sum().item()
  over, around, stuck = far & ~side, far & side, ~far & ~fell & ~nan
  env.close()
  return [t.float().mean().item() for t in (over, around, fell, stuck, nan)] + [
    knee / max(floor_n, 1) if has_body else float("nan")]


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
  ap.add_argument("--heading-hold", action="store_true", help="前方を向き続けるように旋回の指令を出す")
  ap.add_argument("--jitter", action="store_true", help="開始位置と向きを、学習時と同じ範囲でばらつかせる")
  ap.add_argument("--seed", type=int, default=None)
  ap.add_argument("--zabuton", action="store_true", help="座布団 (dof=full、discrete 積分器) を使う。--mass と --dt は無視する")
  ap.add_argument("--device", default="cuda:0")
  args = ap.parse_args()
  ckpt = resolve_checkpoint(args.task, args.checkpoint)
  print("checkpoint:", ckpt)
  print(f"{'高さ[cm]':>8} {'ヤング率':>8} | {'越えた':>5} {'回り込み':>5} {'転倒':>5} {'未到達':>5} {'NaN':>5} {'床で膝':>5}")
  for h in args.heights:
    for y in args.youngs:
      r = run(args.task, ckpt, h, y, args.speed, args.num_envs, args.seconds, args.device, args.start_x, args.mass, args.dt, args.heading_hold, args.jitter, args.seed, "zabuton" if args.zabuton else "cushion")
      print(f"{h*100:8.1f} {y:8.0e} | " + " ".join(f"{v:7.2f}" for v in r), flush=True)


if __name__ == "__main__":
  main()
