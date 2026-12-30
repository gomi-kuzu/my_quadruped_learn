"""前面カメラの画像をシミュレータ上で取得できるか確認する。

胴体の前面にカメラを付け、クッションのタスクで数ステップ進めて、各環境の画像を PNG に保存する。

    CUDA_VISIBLE_DEVICES=0 python tools/camera_check.py OUT_DIR [--num-envs 4] [--depth]
"""
import argparse
import struct
import zlib
from pathlib import Path

import mujoco
import numpy as np
import torch

import xgo_lite.tasks  # noqa: F401  (タスク登録)
from mjlab.envs import ManagerBasedRlEnv
from mjlab.sensor import CameraSensorCfg
from mjlab.tasks.registry import load_env_cfg


def write_png(path: Path, img: np.ndarray) -> None:
  h, w, _ = img.shape
  raw = b"".join(b"\x00" + img[y].tobytes() for y in range(h))

  def chunk(tag: bytes, data: bytes) -> bytes:
    c = struct.pack(">I", len(data)) + tag + data
    return c + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

  path.write_bytes(
    b"\x89PNG\r\n\x1a\n"
    + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
    + chunk(b"IDAT", zlib.compress(raw, 6))
    + chunk(b"IEND", b"")
  )


def forward_camera_quat() -> tuple[float, float, float, float]:
  """胴体の +x (前) を向き、+z が上になるカメラの向き。MuJoCo のカメラは -z を見て +y が上。"""
  x_cam = (0.0, -1.0, 0.0)  # 画像の右 = 胴体の -y
  y_cam = (0.0, 0.0, 1.0)  # 画像の上 = 胴体の +z
  z_cam = (-1.0, 0.0, 0.0)  # 視線の逆向き
  mat = np.array([x_cam, y_cam, z_cam]).T.flatten()
  quat = np.zeros(4)
  mujoco.mju_mat2Quat(quat, mat)
  return tuple(float(q) for q in quat)


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("out_dir", type=Path)
  ap.add_argument("--num-envs", type=int, default=4)
  ap.add_argument("--steps", type=int, default=50)
  ap.add_argument("--depth", action="store_true")
  ap.add_argument("--pos", type=float, nargs=3, default=(0.105, 0.0, 0.027), help="胴体座標でのカメラ位置 [m]。実機: 立位で床から 125 mm、基板の表面から 5 mm 奥")
  ap.add_argument("--fovy", type=float, default=41.4, help="垂直の視野角 [deg] (Raspberry Pi カメラ v1 / OV5647: 41.4)")
  args = ap.parse_args()

  cfg = load_env_cfg("Xgo-Lite-Velocity-Cushion", play=True)
  cfg.scene.num_envs = args.num_envs
  types = ("rgb", "depth") if args.depth else ("rgb",)
  cfg.scene.sensors = (cfg.scene.sensors or ()) + (
    CameraSensorCfg(
      name="front_cam",
      parent_body="robot/body",
      pos=tuple(args.pos),
      quat=forward_camera_quat(),
      fovy=args.fovy,
      width=320,
      height=240,
      data_types=types,
    ),
  )
  env = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
  env.reset()
  action = torch.zeros(env.num_envs, env.action_manager.total_action_dim, device=env.device)
  for _ in range(args.steps):
    env.step(action)

  data = env.scene["front_cam"].data
  args.out_dir.mkdir(parents=True, exist_ok=True)
  rgb = data.rgb.cpu().numpy()
  print("rgb", rgb.shape, rgb.dtype)
  for i in range(rgb.shape[0]):
    write_png(args.out_dir / f"rgb_env{i}.png", rgb[i])
  if args.depth:
    depth = data.depth.cpu().numpy()[..., 0]
    print("depth", depth.shape, "min/max", float(depth.min()), float(depth.max()))
    d = np.clip(depth / max(float(np.percentile(depth, 99)), 1e-6), 0, 1)
    for i in range(depth.shape[0]):
      write_png(args.out_dir / f"depth_env{i}.png", np.repeat((255 * (1 - d[i]))[..., None].astype(np.uint8), 3, axis=2))
  print("saved to", args.out_dir)


if __name__ == "__main__":
  main()
