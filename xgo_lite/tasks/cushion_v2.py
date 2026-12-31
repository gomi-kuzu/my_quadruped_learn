"""クッション踏破タスクの V2。

V1 (`Xgo-Lite-Velocity-Cushion*`) からの変更:
- 最大の段差を 5 cm に上げる。
- 環境ごとの難易度 (レベル) で、成功したら上げ、失敗したら下げる。各レベルで高さは 0〜上限の混合 (平地を含む)。
  レベルが上がると、段差の上限が高くなり、クッションが硬いものから柔らかいものまで混ざる (xgo_lite/mdp.py の CUSHION_LEVELS)。
- 学習中のクッションは幅 3 m にして、脇へ回り込めないようにする (幅 40 cm だと、越えずに回り込む方策になった)。
  評価 (play) では V1 と同じ幅 40 cm を使う。
- 旋回の指令は、前方 (+x) を向き続けるように方位の誤差から作る (実機で操縦者が向きを直すのに相当)。
- 速度追従の報酬を世界座標の前方 (+x) で測り、前進の割合の報酬を足す
  (胴体座標だと、縁で横を向き、縁に沿って歩くだけで報酬が得られた)。
- クッションの接触の優先度を足先より高くする (priority=2)。V1 は足先 (priority=1) の設定だけが使われ、
  柔らかさ (solref) のばらつきが効いていなかった。
- 胴体・もも・すねの衝突も有効にする (V1 は足先の球だけ)。
- 方策 (actor) の入力から `base_lin_vel` を外す。実機に並進速度のセンサが無いため。critic には残す。
- `joint_vel` のノイズを ±1.5 → ±0.5 rad/s に下げる。
- 遊脚の目標高さを 0.05 → 0.06 m に上げる。

V1 の checkpoint は入力の次元が違うので読み込めない。V1 のタスクと評価は、そのまま使える。
play (評価・動画) 用の設定は V1 と同じイベントを残すので、tools/eval_cushion.py などがそのまま使える。
"""

from mjlab.managers.curriculum_manager import CurriculumTermCfg
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.tasks.registry import register_mjlab_task
from mjlab.tasks.velocity.rl import VelocityOnPolicyRunner
from mjlab.utils.noise import UniformNoiseCfg as Unoise

from xgo_lite import cushion as cushion_mod
from xgo_lite import mdp as xgo_mdp
from xgo_lite.robot import get_xgo_robot_cfg
from xgo_lite.tasks.cushion import xgo_lite_cushion_env_cfg, xgo_lite_cushion_ppo_runner_cfg
from xgo_lite.tasks.cushion_camera import (
  xgo_lite_cushion_camera_env_cfg,
  xgo_lite_cushion_camera_ppo_runner_cfg,
)


CUSHION_PRIORITY = 2  # 足先の球 (1) より高くして、クッション側の柔らかさを使わせる
TRAIN_HALF_Y = 1.5  # 学習中のクッションの幅の半分 [m]


def xgo_lite_cushion_v2_env_cfg(play: bool = False):
  cfg = xgo_lite_cushion_env_cfg(play=play)

  cfg.scene.entities["robot"] = get_xgo_robot_cfg(body_collision=True)
  cfg.scene.entities["cushion"] = cushion_mod.get_cushion_cfg(priority=CUSHION_PRIORITY)

  actor = cfg.observations["actor"]
  actor.terms.pop("base_lin_vel")
  actor.terms["joint_vel"].noise = Unoise(n_min=-0.5, n_max=0.5)

  cfg.rewards["foot_clearance"].params["target_height"] = 0.06
  cfg.rewards["foot_swing_height"].params["target_height"] = 0.06

  # 前方を向き続ける指令。胴体座標の速度報酬だけだと、横を向いて歩いても減点されない。
  twist = cfg.commands["twist"]
  twist.heading_command = True
  twist.ranges.heading = (0.0, 0.0)
  twist.rel_heading_envs = 1.0
  twist.heading_control_stiffness = 1.0
  twist.rel_forward_envs = 0.0
  twist.rel_world_envs = 0.0
  twist.ranges.ang_vel_z = (-0.5, 0.5)

  cfg.rewards["track_linear_velocity"].func = xgo_mdp.track_linear_velocity_world
  cfg.rewards["forward_progress"] = RewardTermCfg(
    func=xgo_mdp.forward_progress, weight=1.0, params={"command_name": "twist"}
  )

  if not play:
    cfg.scene.entities["cushion"] = cushion_mod.get_cushion_cfg(half_y=TRAIN_HALF_Y, priority=CUSHION_PRIORITY)
    cfg.curriculum["command_vel"].params["velocity_stages"] = [
      {"step": 0, "lin_vel_x": (0.1, 0.25), "ang_vel_z": (-0.5, 0.5)},
    ]
    # V1 の「固定の iteration で段階を進める」イベントを、環境ごとのレベルに置き換える。
    pose_range = cfg.events["reset_cushion"].params["pose_range"]
    cushion = SceneEntityCfg("cushion")
    cfg.events.pop("reset_cushion")
    cfg.events.pop("cushion_softness")
    cfg.curriculum.pop("cushion_height", None)
    cfg.events["reset_cushion"] = EventTermCfg(
      func=xgo_mdp.reset_cushion_level,
      mode="reset",
      params={"asset_cfg": cushion, "pose_range": {k: v for k, v in pose_range.items() if k != "z"}},
    )
    cfg.events["cushion_softness"] = EventTermCfg(
      func=xgo_mdp.cushion_softness_level,
      mode="reset",
      params={"asset_cfg": SceneEntityCfg("cushion", geom_names=("cushion_box",))},
    )
    cfg.curriculum["cushion_levels"] = CurriculumTermCfg(func=xgo_mdp.cushion_levels, params={"half_y": TRAIN_HALF_Y})
  return cfg


def xgo_lite_cushion_v2_camera_env_cfg(play: bool = False):
  return xgo_lite_cushion_camera_env_cfg(play=play, base=xgo_lite_cushion_v2_env_cfg)


def xgo_lite_cushion_v2_ppo_runner_cfg():
  cfg = xgo_lite_cushion_ppo_runner_cfg()
  cfg.experiment_name = "xgo_lite_velocity_cushion_v2"
  return cfg


def xgo_lite_cushion_v2_camera_ppo_runner_cfg():
  cfg = xgo_lite_cushion_camera_ppo_runner_cfg()
  cfg.experiment_name = "xgo_lite_velocity_cushion_v2_camera"
  return cfg


register_mjlab_task(
  task_id="Xgo-Lite-Velocity-Cushion-V2",
  env_cfg=xgo_lite_cushion_v2_env_cfg(),
  play_env_cfg=xgo_lite_cushion_v2_env_cfg(play=True),
  rl_cfg=xgo_lite_cushion_v2_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)

register_mjlab_task(
  task_id="Xgo-Lite-Velocity-Cushion-Camera-V2",
  env_cfg=xgo_lite_cushion_v2_camera_env_cfg(),
  play_env_cfg=xgo_lite_cushion_v2_camera_env_cfg(play=True),
  rl_cfg=xgo_lite_cushion_v2_camera_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)
