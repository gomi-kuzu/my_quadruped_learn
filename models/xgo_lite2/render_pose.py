"""Render Xgo_lite2 at a given joint pose from several viewpoints (headless).

SSH 環境向け: EGL でオフスクリーン描画し PNG を書き出す。
脚は色分けする: FR=赤, FL=緑, RR=青, RL=黄 (胴体・アームは元の色)。

使い方:
    MUJOCO_GL=egl python models/xgo_lite2/render_pose.py OUT_DIR
    MUJOCO_GL=egl python models/xgo_lite2/render_pose.py OUT_DIR --set FR_thigh_joint=20 --deg
    MUJOCO_GL=egl python models/xgo_lite2/render_pose.py OUT_DIR --all thigh=20 --deg
"""
from __future__ import annotations

import argparse
import math
import os
import struct
import zlib
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")

import mujoco  # noqa: E402
import numpy as np  # noqa: E402

XML = Path(__file__).resolve().parent / "xmls" / "scene_xgo_lite2.xml"

LEG_COLORS = {
  "FR": (0.9, 0.2, 0.2, 1.0),
  "FL": (0.2, 0.8, 0.2, 1.0),
  "RR": (0.2, 0.4, 0.95, 1.0),
  "RL": (0.95, 0.85, 0.1, 1.0),
}

# name: (azimuth, elevation)  MuJoCo: azimuth 0 = +x 方向を見る (=後ろから見る)
VIEWS = {
  "front": (180.0, -5.0),  # 前(+x)側から後ろを見る
  "left": (-90.0, -5.0),  # 左(+y)側から
  "right": (90.0, -5.0),  # 右(-y)側から
  "rear": (0.0, -5.0),
  "top": (90.0, -89.0),
  "iso": (150.0, -25.0),
}


def write_png(path: Path, img: np.ndarray) -> None:
  h, w, _ = img.shape
  raw = b"".join(b"\x00" + img[y].tobytes() for y in range(h))

  def chunk(tag: bytes, data: bytes) -> bytes:
    c = struct.pack(">I", len(data)) + tag + data
    return c + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF)

  png = b"\x89PNG\r\n\x1a\n"
  png += chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
  png += chunk(b"IDAT", zlib.compress(raw, 6))
  png += chunk(b"IEND", b"")
  path.write_bytes(png)


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("out_dir", type=Path)
  ap.add_argument("--set", nargs="*", default=[], help="JOINT=VALUE")
  ap.add_argument("--all", nargs="*", default=[],
                  help="hip|thigh|shank=VALUE を4脚すべてに適用")
  ap.add_argument("--deg", action="store_true", help="VALUE を度で解釈")
  ap.add_argument("--size", type=int, default=640)
  ap.add_argument("--prefix", default="pose")
  args = ap.parse_args()

  model = mujoco.MjModel.from_xml_path(str(XML))
  data = mujoco.MjData(model)

  for g in range(model.ngeom):
    name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
    for leg, rgba in LEG_COLORS.items():
      if name.startswith(leg + "_"):
        model.geom_rgba[g] = rgba

  conv = math.radians if args.deg else float
  targets: dict[str, float] = {}
  for kv in args.all:
    part, v = kv.split("=")
    for leg in LEG_COLORS:
      targets[f"{leg}_{part}_joint"] = conv(float(v))
  for kv in args.set:
    j, v = kv.split("=")
    targets[j] = conv(float(v))

  data.qpos[:] = 0.0
  data.qpos[3] = 1.0  # 単位クォータニオン
  for j, v in targets.items():
    jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, j)
    if jid < 0:
      raise SystemExit(f"unknown joint: {j}")
    data.qpos[model.jnt_qposadr[jid]] = v

  # 一番低い頂点が床 (z=0) に乗るように胴体を持ち上げる
  mujoco.mj_forward(model, data)
  zmin = math.inf
  for g in range(model.ngeom):
    if model.geom_bodyid[g] == 0:
      continue
    mid = model.geom_dataid[g]
    if model.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH or mid < 0:
      continue
    a, n = model.mesh_vertadr[mid], model.mesh_vertnum[mid]
    v = model.mesh_vert[a:a + n]
    world = data.geom_xpos[g] + v @ data.geom_xmat[g].reshape(3, 3).T
    zmin = min(zmin, world[:, 2].min())
  data.qpos[2] = -zmin + 0.002
  mujoco.mj_forward(model, data)

  args.out_dir.mkdir(parents=True, exist_ok=True)
  model.vis.global_.offwidth = max(model.vis.global_.offwidth, args.size)
  model.vis.global_.offheight = max(model.vis.global_.offheight, args.size)
  renderer = mujoco.Renderer(model, args.size, args.size)
  cam = mujoco.MjvCamera()
  cam.type = mujoco.mjtCamera.mjCAMERA_FREE
  cam.lookat[:] = data.qpos[:3] + np.array([0.0, 0.0, -0.02])
  cam.distance = 0.55

  tiles = []
  for name, (az, el) in VIEWS.items():
    cam.azimuth, cam.elevation = az, el
    renderer.update_scene(data, camera=cam)
    img = renderer.render()
    write_png(args.out_dir / f"{args.prefix}_{name}.png", img)
    tiles.append(img)
  grid = np.concatenate(
    [np.concatenate(tiles[:3], axis=1), np.concatenate(tiles[3:], axis=1)], axis=0)
  write_png(args.out_dir / f"{args.prefix}_grid.png", grid)
  print(f"wrote {len(tiles)} views + grid to {args.out_dir}")
  print("grid order: front, left, right / rear, top, iso")


if __name__ == "__main__":
  main()
