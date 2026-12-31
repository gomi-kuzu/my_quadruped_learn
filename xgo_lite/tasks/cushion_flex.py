"""柔軟体 (flex、trilinear) のクッションの上で、V2・V3 の方策を追加学習 (ファインチューニング) するタスク。

箱のクッションで学習した checkpoint から始める (tools/finetune_flex.py)。観測・行動・ネットワークは元のタスクと同じ。
元のタスク (箱) から変えているのは次のとおり。
- クッションを flex にする。形は**コンパイル時に決まる**ので、高さと硬さは全環境で共通 (既定は 5 cm、3e3 Pa)。
  高さのカリキュラムは使わない。
- 積分器は Euler、刻み 0.001 s、decimation 20 (制御周期 0.02 s は同じ)。
- 足の高さのレイキャストは flex があると落ちるので、足とクッションの位置から計算する FlexFootHeightSensor に替える。
- 1 エピソードを 20 → 10 秒にする。越えたあとに平地を歩く時間を減らし、クッションの上の経験を増やすため。
- クッションの色は固定 (flex の色は環境ごとに変えられない)。
play (評価・動画) の設定は、元のタスクと同じ。評価は tools/eval_cushion_flex.py と tools/eval_cushion.py を使う。
"""

from dataclasses import dataclass
from types import SimpleNamespace

import mujoco
import torch
import warp as wp

from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.sensor import TerrainHeightSensorCfg
from mjlab.sensor.terrain_height_sensor import TerrainHeightSensor
from mjlab.tasks.registry import register_mjlab_task
from mjlab.tasks.velocity.rl import VelocityOnPolicyRunner

from xgo_lite import cushion as C
from xgo_lite.tasks.cushion_v2 import (
  xgo_lite_cushion_v2_camera_env_cfg,
  xgo_lite_cushion_v2_camera_ppo_runner_cfg,
)
from xgo_lite.tasks.cushion_v3 import xgo_lite_cushion_v3_camera_env_cfg

FLEX_TOP = 0.05
FLEX_YOUNG = 3e3


def _torch(x) -> torch.Tensor:
  return wp.to_torch(x) if isinstance(x, wp.array) else x[:]  # mjlab の TorchArray は [:] で Tensor になる


@dataclass
class FlexFootHeightSensorCfg(TerrainHeightSensorCfg):
  top: float = FLEX_TOP
  radius: float = 0.02  # 元のレイキャストと同じ、足のまわりの 4 点

  def build(self):
    return FlexFootHeightSensor(self)


class FlexFootHeightSensor(TerrainHeightSensor):
  """足の高さ (真下の床またはクッションの上面まで)。レイキャストを使わずに計算する。

  クッションは変形前の直方体とみなし、水平の位置だけ頂点の平均に追従させる。上面より下に沈んだ足は 0。
  """

  requires_sensor_context = False

  def __init__(self, cfg):
    super().__init__(cfg)
    self._sites = None

  def edit_spec(self, scene_spec, entities):
    pass

  def initialize(self, mj_model, model, data, device):
    self._d = data
    names = [f"{f.entity}/{f.name}" if f.entity else f.name for f in self.cfg.frame]
    ids = [mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_SITE, n) for n in names]
    assert min(ids) >= 0, names
    self._sites = torch.tensor(ids, device=device)
    a = torch.arange(4, device=device) * torch.pi / 2
    self._ring = self.cfg.radius * torch.stack([a.cos(), a.sin()], dim=-1)

  @property
  def num_frames(self):
    return len(self.cfg.frame)

  def reset(self, env_ids=None):
    self._invalidate_cache()

  def update(self, dt):
    self._invalidate_cache()

  def _compute_data(self):
    foot = _torch(self._d.site_xpos)[:, self._sites]  # [B, F, 3]
    center = _torch(self._d.flexvert_xpos)[..., :2].mean(dim=1)  # [B, 2]
    rel = foot[:, :, None, :2] + self._ring - center[:, None, None]  # [B, F, 4, 2]
    on = ((rel[..., 0].abs() < C.HALF_X) & (rel[..., 1].abs() < C.HALF_Y)).any(dim=-1)
    return SimpleNamespace(heights=(foot[..., 2] - on * self.cfg.top).clamp(min=0.0))


def flex_result(env, env_ids) -> dict[str, torch.Tensor]:
  """記録用: 終わったエピソードのうち、クッションの幅の中で向こう側にいる割合。"""
  ids = env_ids if isinstance(env_ids, torch.Tensor) else torch.arange(env.num_envs, device=env.device)
  ids = ids[env.episode_length_buf[ids] > 1]
  if not hasattr(env, "_flex_success"):
    env._flex_success = torch.tensor(0.0, device=env.device)
  if len(ids):
    pos = env.scene["robot"].data.root_link_pos_w[ids] - env.scene.env_origins[ids]
    ok = (pos[:, 0] > C.CUSHION_X + C.HALF_X + 0.05) & (pos[:, 1].abs() < C.HALF_Y)
    k = 0.998 ** len(ids)
    env._flex_success = k * env._flex_success + (1 - k) * ok.float().mean()
  return {"success": env._flex_success}


def make_flex(cfg, top: float = FLEX_TOP, young: float = FLEX_YOUNG):
  """箱のクッションの学習用の設定を、flex のクッションに置き換える。"""
  cfg.scene.entities.pop("cushion")
  cfg.scene.env_spacing = 0.0  # flex は全環境で同じ座標に置く
  cfg.scene.spec_fn = lambda spec: spec.attach(
    C.get_flex_spec(top, young), prefix="cushion/", frame=spec.worldbody.add_frame(pos=(C.CUSHION_X, 0, 0))
  )
  cfg.scene.sensors = tuple(
    FlexFootHeightSensorCfg(name=s.name, frame=s.frame, top=top) if s.name == "foot_height_scan" else s
    for s in cfg.scene.sensors
  )
  for k in ("reset_cushion", "cushion_softness", "cushion_color"):
    cfg.events.pop(k, None)
  cfg.curriculum.pop("cushion_levels", None)
  cfg.curriculum["flex"] = CurriculumTermCfg(func=flex_result)
  cfg.sim.mujoco.timestep = 0.001
  cfg.sim.mujoco.integrator = "euler"
  cfg.decimation = 20
  cfg.sim.njmax, cfg.sim.nconmax = 3000, 1500
  cfg.episode_length_s = 10.0
  return cfg


def _runner(name: str):
  cfg = xgo_lite_cushion_v2_camera_ppo_runner_cfg()
  cfg.experiment_name = name
  return cfg


for _v, _env in (("V2", xgo_lite_cushion_v2_camera_env_cfg), ("V3", xgo_lite_cushion_v3_camera_env_cfg)):
  register_mjlab_task(
    task_id=f"Xgo-Lite-Velocity-Cushion-Camera-{_v}-Flex",
    env_cfg=make_flex(_env()),
    play_env_cfg=_env(play=True),
    rl_cfg=_runner(f"xgo_lite_velocity_cushion_{_v.lower()}_camera_flex"),
    runner_cls=VelocityOnPolicyRunner,
  )
