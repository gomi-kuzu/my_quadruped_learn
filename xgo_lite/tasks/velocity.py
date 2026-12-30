"""XGO-Lite 平地速度追従タスク (mjlab の Go1 平地タスクを元にしている)."""

import math

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers import TerminationTermCfg
from mjlab.rl import RslRlModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg
from mjlab.sensor import (
  ContactMatch,
  ContactSensorCfg,
  ObjRef,
  RingPatternCfg,
  TerrainHeightSensorCfg,
)
from mjlab.tasks.registry import register_mjlab_task
from mjlab.tasks.velocity import mdp
from mjlab.tasks.velocity.mdp import UniformVelocityCommandCfg
from mjlab.tasks.velocity.rl import VelocityOnPolicyRunner
from mjlab.tasks.velocity.velocity_env_cfg import make_velocity_env_cfg

from xgo_lite.robot import XGO_ACTION_SCALE, get_xgo_robot_cfg

FEET = ("FR", "FL", "RR", "RL")
ROOT = "body"


def xgo_lite_flat_env_cfg(play: bool = False) -> ManagerBasedRlEnvCfg:
  cfg = make_velocity_env_cfg()

  cfg.sim.njmax = 300
  cfg.sim.nconmax = None
  cfg.sim.contact_sensor_maxmatch = 64
  cfg.sim.mujoco.impratio = 10
  cfg.sim.mujoco.cone = "elliptic"
  cfg.sim.mujoco.ccd_iterations = 50

  cfg.scene.entities = {"robot": get_xgo_robot_cfg()}
  assert cfg.scene.terrain is not None
  cfg.scene.terrain.terrain_type = "plane"
  cfg.scene.terrain.terrain_generator = None

  geom_names = tuple(f"{leg}_foot_collision" for leg in FEET)

  # 高さスキャンは足先サイトだけ。地形スキャンは平地なので不要。
  sensors = []
  for s in cfg.scene.sensors or ():
    if s.name == "terrain_scan":
      continue
    if s.name == "foot_height_scan":
      assert isinstance(s, TerrainHeightSensorCfg)
      s.frame = tuple(ObjRef(type="site", name=n, entity="robot") for n in FEET)
      s.pattern = RingPatternCfg.single_ring(radius=0.02, num_samples=4)
    sensors.append(s)
  sensors.append(
    ContactSensorCfg(
      name="feet_ground_contact",
      primary=ContactMatch(mode="geom", pattern=geom_names, entity="robot"),
      secondary=ContactMatch(mode="body", pattern="terrain"),
      fields=("found", "force"),
      reduce="netforce",
      num_slots=1,
      track_air_time=True,
    )
  )
  cfg.scene.sensors = tuple(sensors)
  del cfg.observations["actor"].terms["height_scan"]
  del cfg.observations["critic"].terms["height_scan"]

  joint_pos_action = cfg.actions["joint_pos"]
  assert isinstance(joint_pos_action, JointPositionActionCfg)
  joint_pos_action.scale = XGO_ACTION_SCALE

  cfg.viewer.body_name = ROOT
  cfg.viewer.distance = 0.6
  cfg.viewer.elevation = -15.0

  # 足先の摩擦。
  cfg.events["foot_friction"].params["asset_cfg"].geom_names = geom_names
  cfg.events["base_com"].params["asset_cfg"].body_names = (ROOT,)
  # 小型ロボット向けに押す力・初期位置を小さくする。
  cfg.events["reset_base"].params["pose_range"]["z"] = (0.0, 0.01)
  cfg.events["push_robot"].params["velocity_range"] = {
    "x": (-0.15, 0.15),
    "y": (-0.15, 0.15),
    "yaw": (-0.3, 0.3),
  }
  cfg.events["base_com"].params["ranges"] = {
    0: (-0.01, 0.01),
    1: (-0.01, 0.01),
    2: (-0.01, 0.01),
  }

  # コマンド範囲: Lite2 は最大 約0.25 m/s (xgolib VX_LIMIT=25cm/s)。
  twist = cfg.commands["twist"]
  assert isinstance(twist, UniformVelocityCommandCfg)
  twist.ranges.lin_vel_x = (-0.2, 0.25)
  twist.ranges.lin_vel_y = (-0.15, 0.15)
  twist.ranges.ang_vel_z = (-1.0, 1.0)

  # 速度コマンドのカリキュラム (元は大型ロボット向けの 1〜3 m/s 刻み)。
  cfg.curriculum["command_vel"].params["velocity_stages"] = [
    {"step": 0, "lin_vel_x": (-0.1, 0.15), "lin_vel_y": (-0.05, 0.05), "ang_vel_z": (-0.5, 0.5)},
    # step は env.step の回数 (1 iteration = 24)。以前は 3000 iteration 目に設定していて、学習の最後まで 2 段目に入らなかった。
    {"step": 500 * 24, "lin_vel_x": (-0.2, 0.25), "lin_vel_y": (-0.15, 0.15), "ang_vel_z": (-1.0, 1.0)},
  ]
  # 速度追従報酬の許容幅も 0.25 m/s 程度の速度に合わせて絞る。
  cfg.rewards["track_linear_velocity"].params["std"] = 0.1
  cfg.rewards["track_angular_velocity"].params["std"] = 0.3

  # 姿勢報酬の許容幅。
  std = {
    r".*(FR|FL|RR|RL)_hip_joint.*": 0.05,
    r".*(FR|FL|RR|RL)_thigh_joint.*": 0.1,
    r".*(FR|FL|RR|RL)_shank_joint.*": 0.1,
  }
  std_move = {k: v * 3 for k, v in std.items()}
  cfg.rewards["pose"].params["std_standing"] = std
  cfg.rewards["pose"].params["std_walking"] = std_move
  cfg.rewards["pose"].params["std_running"] = std_move
  cfg.rewards["pose"].params["running_threshold"] = 0.4
  cfg.rewards["upright"].params["asset_cfg"].body_names = (ROOT,)
  cfg.rewards["body_ang_vel"].params["asset_cfg"].body_names = (ROOT,)
  for name in ("foot_clearance", "foot_slip"):
    cfg.rewards[name].params["asset_cfg"].site_names = FEET
  # 遊脚の目標高さ。元は Go1 向けの 0.1 m で、Lite2 は脚の長さ自体が約 0.1 m なので届かない。
  cfg.rewards["foot_clearance"].params["target_height"] = 0.03
  cfg.rewards["foot_swing_height"].params["target_height"] = 0.03
  cfg.rewards["body_ang_vel"].weight = 0.0
  cfg.rewards["angular_momentum"].weight = 0.0
  cfg.rewards["air_time"].weight = 0.0

  cfg.terminations.pop("out_of_terrain_bounds", None)
  cfg.terminations["fell_over"] = TerminationTermCfg(
    func=mdp.bad_orientation,
    params={"limit_angle": math.radians(70.0)},
  )
  cfg.curriculum.pop("terrain_levels", None)

  if play:
    cfg.episode_length_s = int(1e9)
    cfg.observations["actor"].enable_corruption = False
    cfg.events.pop("push_robot", None)
    cfg.curriculum = {}

  return cfg


def xgo_lite_ppo_runner_cfg() -> RslRlOnPolicyRunnerCfg:
  return RslRlOnPolicyRunnerCfg(
    actor=RslRlModelCfg(
      hidden_dims=(256, 128, 64),
      activation="elu",
      obs_normalization=True,
      distribution_cfg={
        "class_name": "GaussianDistribution",
        "init_std": 1.0,
        "std_type": "scalar",
      },
    ),
    critic=RslRlModelCfg(
      hidden_dims=(256, 128, 64),
      activation="elu",
      obs_normalization=True,
    ),
    algorithm=RslRlPpoAlgorithmCfg(
      value_loss_coef=1.0,
      use_clipped_value_loss=True,
      clip_param=0.2,
      entropy_coef=0.01,
      num_learning_epochs=5,
      num_mini_batches=4,
      learning_rate=1.0e-3,
      schedule="adaptive",
      gamma=0.99,
      lam=0.95,
      desired_kl=0.01,
      max_grad_norm=1.0,
    ),
    experiment_name="xgo_lite_velocity_flat",
    save_interval=50,
    num_steps_per_env=24,
    max_iterations=3_000,
  )


register_mjlab_task(
  task_id="Xgo-Lite-Velocity-Flat",
  env_cfg=xgo_lite_flat_env_cfg(),
  play_env_cfg=xgo_lite_flat_env_cfg(play=True),
  rl_cfg=xgo_lite_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)
