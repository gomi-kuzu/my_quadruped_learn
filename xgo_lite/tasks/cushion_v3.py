"""クッション踏破タスクの V3。平らな床では足先で歩き、クッションでは膝も使ってよいことにする。

V2 では膝・すねの衝突を有効にした結果、平らな床でも膝をついて歩く方策になった (胴体の高さ 5.6 cm)。
V2 からの変更:
- 膝・すね・もも・胴体が**床に**触れたら減点する。クッションとの接触は減点しない。
  (どちらに触れたかはシミュレータの情報で、方策の入力には無い。報酬だけに使う。)
- 平らな床の上 (クッションの縁から 15 cm 以上離れた所) で胴体が低いと減点する。
- 方策 (actor) の入力を過去 5 回分 (0.1 秒) にする。指令した角度と実際の角度のずれや、傾きの変化から、
  段差に当たったこと・沈み込みを推定できるようにするため。画像は現在の 1 枚だけ。
- 4 割の環境では、レベルによらず硬い段差 (時定数 0.03 s 以下) にする。
"""

from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.tasks.registry import register_mjlab_task
from mjlab.tasks.velocity.rl import VelocityOnPolicyRunner

from xgo_lite import mdp as xgo_mdp
from xgo_lite.tasks.cushion_camera import xgo_lite_cushion_camera_env_cfg
from xgo_lite.tasks.cushion_v2 import (
  xgo_lite_cushion_v2_camera_ppo_runner_cfg,
  xgo_lite_cushion_v2_env_cfg,
  xgo_lite_cushion_v2_ppo_runner_cfg,
)

BODY_FLOOR = "body_floor_contact"
HISTORY = 5
HARD_PROB = 0.4


def body_floor_sensor() -> ContactSensorCfg:
  return ContactSensorCfg(
    name=BODY_FLOOR,
    primary=ContactMatch(
      mode="geom", pattern=(r".*_(knee|shin|thigh)_collision", "trunk_collision"), entity="robot"
    ),
    secondary=ContactMatch(mode="body", pattern="terrain"),
    fields=("found",),
    reduce="mindist",
    num_slots=1,
  )


def xgo_lite_cushion_v3_env_cfg(play: bool = False):
  cfg = xgo_lite_cushion_v2_env_cfg(play=play)
  cfg.scene.sensors = tuple(cfg.scene.sensors or ()) + (body_floor_sensor(),)
  cfg.rewards["body_floor_contact"] = RewardTermCfg(
    func=xgo_mdp.body_floor_contact, weight=-0.5, params={"sensor_name": BODY_FLOOR}
  )
  cfg.rewards["low_body_on_floor"] = RewardTermCfg(func=xgo_mdp.low_body_on_floor, weight=-1.0, params={})
  cfg.observations["actor"].history_length = HISTORY
  if not play:
    cfg.events["cushion_softness"].params["hard_prob"] = HARD_PROB
  return cfg


def xgo_lite_cushion_v3_camera_env_cfg(play: bool = False):
  return xgo_lite_cushion_camera_env_cfg(play=play, base=xgo_lite_cushion_v3_env_cfg)


def _runner(cfg, name: str):
  cfg.experiment_name = name
  return cfg


register_mjlab_task(
  task_id="Xgo-Lite-Velocity-Cushion-V3",
  env_cfg=xgo_lite_cushion_v3_env_cfg(),
  play_env_cfg=xgo_lite_cushion_v3_env_cfg(play=True),
  rl_cfg=_runner(xgo_lite_cushion_v2_ppo_runner_cfg(), "xgo_lite_velocity_cushion_v3"),
  runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
  task_id="Xgo-Lite-Velocity-Cushion-Camera-V3",
  env_cfg=xgo_lite_cushion_v3_camera_env_cfg(),
  play_env_cfg=xgo_lite_cushion_v3_camera_env_cfg(play=True),
  rl_cfg=_runner(xgo_lite_cushion_v2_camera_ppo_runner_cfg(), "xgo_lite_velocity_cushion_v3_camera"),
  runner_cls=VelocityOnPolicyRunner,
)
