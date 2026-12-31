"""クッションの高さを固定して方策を走らせ、横から見た動画 (mp4) を作る。

    MUJOCO_GL=egl CUDA_VISIBLE_DEVICES=1 python tools/render_cushion.py Xgo-Lite-Velocity-Cushion-Camera \
        --checkpoint <model.pt> --height 0.04 --label camera --out outputs/video/camera_4cm.mp4
左上にラベルを焼き込む。カメラ付きのタスクでは、方策に入力している画像 (64x48) を右上に重ねる。
複数本の並べ方は docs/mjlab/04-headless-tools.md。
"""
import argparse
import sys
from dataclasses import asdict
from pathlib import Path

import imageio.v2 as imageio
import numpy as np
import torch
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eval_policy import resolve_checkpoint  # noqa: E402
from eval_cushion_flex import JITTER, make_cfg as make_flex_cfg, set_heading_hold  # noqa: E402

import xgo_lite.tasks  # noqa: F401,E402
from mjlab.envs import ManagerBasedRlEnv  # noqa: E402
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper  # noqa: E402
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls  # noqa: E402
from xgo_lite import cushion as C  # noqa: E402


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("task")
  ap.add_argument("--checkpoint", default="latest")
  ap.add_argument("--height", type=float, default=0.04)
  ap.add_argument("--tau", type=float, default=0.06)
  ap.add_argument("--speed", type=float, default=0.2)
  ap.add_argument("--seconds", type=float, default=12.0)
  ap.add_argument("--start-x", type=float, default=-0.06)
  ap.add_argument("--flex", action="store_true", help="柔軟体 (flex) のクッションにする。--height は頂点の面の高さ")
  ap.add_argument("--young", type=float, default=3e3, help="flex のヤング率 [Pa]")
  ap.add_argument("--seed", type=int, default=None, help="乱数の種。--jitter と組み合わせて、毎回違う条件で撮る")
  ap.add_argument("--jitter", action="store_true", help="ロボットの開始位置と向きを、学習時と同じ範囲でばらつかせる")
  ap.add_argument("--blanket", action="store_true", help="クッションの代わりに毛布 (2D 柔軟体) を床に広げる (--flex と併用)")
  ap.add_argument("--zabuton", action="store_true", help="座布団 (dof=full) にする (--flex と併用)")
  ap.add_argument("--opts", nargs="*", default=[], help="毛布のパラメータ key=value (thickness= mass= side= damping= drop_height= tilt_deg=)")
  ap.add_argument("--heading-hold", action="store_true", help="前方を向き続けるように旋回の指令を出す")
  ap.add_argument("--label", default="")
  ap.add_argument("--azimuth", type=float, default=90.0)
  ap.add_argument("--distance", type=float, default=0.9)
  ap.add_argument("--elevation", type=float, default=-12.0)
  ap.add_argument("--size", type=int, nargs=2, default=[480, 360])
  ap.add_argument("--out", required=True)
  ap.add_argument("--device", default="cuda:0")
  args = ap.parse_args()

  ckpt = resolve_checkpoint(args.task, args.checkpoint)
  if args.flex:
    cfg = make_flex_cfg(args.task, args.height, args.young, args.speed, 1, args.start_x, dt=0.001, kind="blanket" if args.blanket else "zabuton" if args.zabuton else "cushion", blanket_opts={k: float(v) for k, v in (kv.split("=") for kv in args.opts)})
  else:
    cfg = load_env_cfg(args.task, play=True)
  agent_cfg = load_rl_cfg(args.task)
  cfg.scene.num_envs = 1
  tw = cfg.commands["twist"]
  tw.ranges.lin_vel_x, tw.ranges.lin_vel_y, tw.ranges.ang_vel_z = (args.speed,) * 2, (0.0, 0.0), (0.0, 0.0)
  if args.heading_hold:  # 前方を向き続けるように旋回の指令を出す
    set_heading_hold(tw)
  tw.rel_standing_envs = 0.0
  cfg.curriculum = {}
  cfg.observations["actor"].enable_corruption = False
  if not args.flex:  # flex は make_flex_cfg が配置まで済ませている
    mid = sum(C.TOP_HEIGHT_RANGE) / 2
    dz = args.height - mid
    cfg.events["reset_base"].params["pose_range"] = {"x": (args.start_x,) * 2, "y": (0, 0), "z": (0.0, 0.0), "yaw": (0, 0)}
    cfg.events["reset_cushion"].params["pose_range"] = {"x": (0, 0), "y": (0, 0), "z": (dz, dz), "yaw": (0, 0)}
    cfg.events["cushion_softness"].params["ranges"] = (args.tau, args.tau)
  if args.jitter:
    cfg.events["reset_base"].params["pose_range"] = dict(JITTER)
  if args.seed is not None:
    cfg.seed = args.seed
  cfg.viewer.height, cfg.viewer.width = args.size[1], args.size[0]
  cfg.viewer.azimuth, cfg.viewer.distance, cfg.viewer.elevation = args.azimuth, args.distance, args.elevation

  env = ManagerBasedRlEnv(cfg=cfg, device=args.device, render_mode="rgb_array")
  uenv = env
  env = RslRlVecEnvWrapper(env, clip_actions=agent_cfg.clip_actions)
  runner = (load_runner_cls(args.task) or MjlabOnPolicyRunner)(env, asdict(agent_cfg), device=args.device)
  runner.load(str(ckpt), load_cfg={"actor": True}, strict=True, map_location=args.device)
  policy = runner.get_inference_policy(device=args.device)

  robot = uenv.scene["robot"]
  obs = env.get_observations()
  frames = []
  fell = False
  for _ in range(int(args.seconds / uenv.step_dt)):
    with torch.no_grad():
      act = policy(obs)
    obs, _, dones, _ = env.step(act)
    fell |= bool(dones.any())
    x = float(robot.data.root_link_pos_w[0, 0] - uenv.scene.env_origins[0, 0])
    img = Image.fromarray(uenv.render())
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, 250, 36], fill=(0, 0, 0))
    d.text((6, 4), (f"{args.label}  blanket" if args.blanket else f"{args.label}  cushion {args.height*100:.0f} cm"), fill=(255, 255, 255))
    d.text((6, 20), f"x = {x:+.2f} m", fill=(255, 220, 120))
    if fell:  # 転倒すると環境が開始位置に戻るので、そのあとの映像と区別できるようにする
      d.rectangle([0, img.height - 20, 200, img.height], fill=(180, 0, 0))
      d.text((6, img.height - 16), "FELL (restarted)", fill=(255, 255, 255))
    if "front_cam" in uenv.scene.sensors:
      cam = uenv.scene["front_cam"].data.rgb[0].cpu().numpy().astype(np.uint8)
      inset = Image.fromarray(cam).resize((128, 96), Image.NEAREST)
      img.paste(inset, (img.width - 132, 4))
      d.rectangle([img.width - 133, 3, img.width - 4, 100], outline=(255, 255, 255))
    frames.append(np.asarray(img))
  env.close()
  Path(args.out).parent.mkdir(parents=True, exist_ok=True)
  imageio.mimsave(args.out, frames, fps=int(round(1 / uenv.step_dt)), macro_block_size=1)
  print(f"saved {args.out} ({len(frames)} frames) fell={fell} final_x={x:.3f}")


if __name__ == "__main__":
  main()
