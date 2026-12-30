"""クッション (柔らかい段差) を乗り越えて進む速度追従タスク。"""

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs import mdp as envs_mdp
from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import ContactSensorCfg
from mjlab.tasks.registry import register_mjlab_task
from mjlab.tasks.velocity.mdp import UniformVelocityCommandCfg
from mjlab.tasks.velocity.rl import VelocityOnPolicyRunner

from xgo_lite import cushion as cushion_mod
from xgo_lite import mdp as xgo_mdp
from xgo_lite.tasks.velocity import xgo_lite_flat_env_cfg, xgo_lite_ppo_runner_cfg


def xgo_lite_cushion_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  cfg = xgo_lite_flat_env_cfg(play=play)

  cfg.scene.entities["cushion"] = cushion_mod.get_cushion_cfg()

  # 足の接地はクッションとの接触も数える (相手を限定しない)。
  for s in cfg.scene.sensors or ():
    if s.name == "feet_ground_contact":
      assert isinstance(s, ContactSensorCfg)
      s.secondary = None

  # ロボットはクッションの手前から始め、まっすぐ前に進む。
  cfg.events["reset_base"].params["pose_range"] = {
    "x": (-0.12, 0.0),
    "y": (-0.04, 0.04),
    "z": (0.0, 0.01),
    "yaw": (-0.2, 0.2),
  }
  # クッションの位置・高さ・柔らかさを毎回ばらつかせる。
  lo, hi = cushion_mod.TOP_HEIGHT_RANGE
  mid = (lo + hi) / 2
  cfg.events["reset_cushion"] = EventTermCfg(
    func=envs_mdp.reset_root_state_uniform,
    mode="reset",
    params={
      "asset_cfg": SceneEntityCfg("cushion"),
      "pose_range": {
        "x": (-0.03, 0.05),
        "y": (-0.04, 0.04),
        "z": (lo - mid, hi - mid),
        "yaw": (-0.15, 0.15),
      },
    },
  )
  cfg.events["cushion_softness"] = EventTermCfg(
    func=xgo_mdp.geom_solref,
    mode="reset",
    params={
      "asset_cfg": SceneEntityCfg("cushion", geom_names=("cushion_box",)),
      "ranges": cushion_mod.SOLREF_TIMECONST_RANGE,
      "operation": "abs",
    },
  )

  # クッションの高さは低いところから始めて、学習の進みに合わせて 4 cm まで上げる。
  # (最初から 1〜4 cm だと、段差で止まるだけで報酬の手がかりがなく学習が進まなかった。)
  # step は env.step の回数 (1 iteration = 24)。
  if not play:
    cfg.curriculum["cushion_height"] = CurriculumTermCfg(
      func=xgo_mdp.cushion_height_stages,
      params={
        "stages": [
          {"step": 0, "top": (0.0, 0.01)},
          {"step": 300 * 24, "top": (0.0, 0.02)},
          {"step": 700 * 24, "top": (0.005, 0.03)},
          {"step": 1100 * 24, "top": (0.01, 0.04)},
        ]
      },
    )

  # コマンドは前進が中心。
  twist = cfg.commands["twist"]
  assert isinstance(twist, UniformVelocityCommandCfg)
  twist.rel_standing_envs = 0.0
  twist.heading_command = False
  twist.ranges.heading = None
  twist.rel_heading_envs = 0.0
  twist.ranges.lin_vel_x = (0.1, 0.25)
  twist.ranges.lin_vel_y = (-0.05, 0.05)
  twist.ranges.ang_vel_z = (-0.3, 0.3)
  if "command_vel" in cfg.curriculum:  # play 用の設定では空になっている
    cfg.curriculum["command_vel"].params["velocity_stages"] = [
      {"step": 0, "lin_vel_x": (0.1, 0.25), "ang_vel_z": (-0.3, 0.3)},
    ]

  # 最大 4 cm の段差を越えるので、遊脚の目標高さを少し上げる。
  cfg.rewards["foot_clearance"].params["target_height"] = 0.05
  cfg.rewards["foot_swing_height"].params["target_height"] = 0.05

  # 足を交互に上げる動きへの誘導 (コマンドの閾値が 0.5 m/s だと効かないので下げる)。
  cfg.rewards["air_time"].weight = 0.5
  cfg.rewards["air_time"].params["command_threshold"] = 0.05
  return cfg


def xgo_lite_cushion_ppo_runner_cfg():
  cfg = xgo_lite_ppo_runner_cfg()
  cfg.experiment_name = "xgo_lite_velocity_cushion"
  return cfg


register_mjlab_task(
  task_id="Xgo-Lite-Velocity-Cushion",
  env_cfg=xgo_lite_cushion_env_cfg(),
  play_env_cfg=xgo_lite_cushion_env_cfg(play=True),
  rl_cfg=xgo_lite_cushion_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)
