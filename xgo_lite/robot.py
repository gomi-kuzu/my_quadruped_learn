"""XGO-Lite (Lite3 流用モデル、Lite2 実機に合わせ済み) の mjlab ロボット設定."""

import math
from dataclasses import replace
from pathlib import Path

import mujoco

from mjlab.actuator import BuiltinPositionActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.utils.spec_config import CollisionCfg

XGO_XML: Path = (
  Path(__file__).resolve().parent.parent / "models" / "xgo_lite2" / "xmls" / "xgo_lite2.xml"
)
assert XGO_XML.exists()

LEGS = ("FR", "FL", "RR", "RL")
# アームは歩行では使わず、畳んだ姿勢で固定する (mainarm を後ろへ倒し、forearm を前へ折る)。
# 値は MJCF の関節角 [rad] (軸は y)。実機の畳み姿勢の値が分かればここを合わせる。
ARM_FOLD = {"mainarm": -1.5, "forearm": 1.3}

# shank body 座標系での足先 (q=0 で shank は +x 向き。メッシュ先端から算出)。
# 左脚 (FL/RL) のメッシュは y が反転しているので符号を変える。
FOOT_POS = (0.0668, 0.0188, 0.0)
FOOT_Y_SIGN = {"FR": 1.0, "RR": 1.0, "FL": -1.0, "RL": -1.0}
FOOT_RADIUS = 0.009
# 胴体 (body) 座標系での IMU 位置 ≒ 重心。
IMU_POS = (0.009, 0.0, 0.002)


def _add_body_collision(spec: mujoco.MjSpec) -> None:
  """胴体・もも・すねに、メッシュの形に合わせた簡単な衝突形状を足す (寸法はメッシュの断面から)。"""
  common = dict(contype=0, conaffinity=1, condim=3, friction=[0.5, 0.02, 0.01], group=3, rgba=[0.3, 0.6, 1, 0.4], density=0)
  capsule = mujoco.mjtGeom.mjGEOM_CAPSULE
  for leg in LEGS:
    s = FOOT_Y_SIGN[leg]
    y = FOOT_POS[1] * s
    shank, thigh = spec.body(f"{leg}_shank"), spec.body(f"{leg}_thigh")
    shank.add_geom(name=f"{leg}_knee_collision", type=capsule, size=[0.008, 0, 0],
                   fromto=[0.006, y, -0.010, 0.018, y, -0.012], **common)
    shank.add_geom(name=f"{leg}_shin_collision", type=capsule, size=[0.0047, 0, 0],
                   fromto=[0.024, y, -0.0095, 0.058, y, -0.001], **common)
    thigh.add_geom(name=f"{leg}_thigh_collision", type=capsule, size=[0.007, 0, 0],
                   fromto=[0.0, 0.017 * s, -0.058, 0.0, 0.017 * s, 0.0], **common)
  spec.body("body").add_geom(name="trunk_collision", type=mujoco.mjtGeom.mjGEOM_BOX,
                             size=[0.101, 0.034, 0.031], pos=[0.0087, 0, 0.009], **common)


def get_spec(body_collision: bool = False) -> mujoco.MjSpec:
  spec = mujoco.MjSpec.from_file(str(XGO_XML))

  # メッシュはすべて見た目専用にする。衝突は足先の球だけ。
  for g in spec.geoms:
    g.contype = 0
    g.conaffinity = 0

  # アクチュエータは mjlab 側 (XGO_ARTICULATION) で作り直すので MJCF のものは消す。
  for act in list(spec.actuators):
    spec.delete(act)
  # アームの関節は消し、ARM_FOLD の角度だけ親から回した位置に固定する。
  for j in list(spec.joints):
    if j.name in ("mainarm_joint", "forearm_joint"):
      spec.delete(j)
  for name, angle in ARM_FOLD.items():
    spec.body(name).quat = [math.cos(angle / 2), 0.0, math.sin(angle / 2), 0.0]

  for leg in LEGS:
    shank = spec.body(f"{leg}_shank")
    foot_pos = [FOOT_POS[0], FOOT_POS[1] * FOOT_Y_SIGN[leg], FOOT_POS[2]]
    shank.add_geom(
      name=f"{leg}_foot_collision",
      type=mujoco.mjtGeom.mjGEOM_SPHERE,
      size=[FOOT_RADIUS, 0, 0],
      pos=foot_pos,
      rgba=[1, 0.3, 0.3, 1],
      group=3,
    )
    shank.add_site(name=leg, pos=foot_pos, size=[0.004, 0, 0], group=5)

  if body_collision:
    _add_body_collision(spec)

  body = spec.body("body")
  body.add_site(name="imu", pos=list(IMU_POS), size=[0.005, 0, 0], group=5)
  S = mujoco.mjtSensor
  O = mujoco.mjtObj
  spec.add_sensor(name="imu_ang_vel", type=S.mjSENS_GYRO,
                  objtype=O.mjOBJ_SITE, objname="imu")
  spec.add_sensor(name="imu_lin_vel", type=S.mjSENS_VELOCIMETER,
                  objtype=O.mjOBJ_SITE, objname="imu")
  spec.add_sensor(name="imu_lin_acc", type=S.mjSENS_ACCELEROMETER,
                  objtype=O.mjOBJ_SITE, objname="imu")
  spec.add_sensor(name="imu_upvector", type=S.mjSENS_FRAMEZAXIS,
                  objtype=O.mjOBJ_BODY, objname="world",
                  reftype=O.mjOBJ_SITE, refname="imu")
  spec.add_sensor(name="root_angmom", type=S.mjSENS_SUBTREEANGMOM,
                  objtype=O.mjOBJ_BODY, objname="body")
  return spec


# 実機 Lite2 の基本立位 (実測 [rad])。lf=FL, rf=FR, rr=RR, lr=RL。
# lower=shank, middle=thigh, upper=hip。z は足先の球が床に触れる高さ。
INIT_STATE = EntityCfg.InitialStateCfg(
  pos=(0.0, 0.0, 0.1),
  joint_pos={
    "FL_hip_joint": 0.0061, "FL_thigh_joint": 0.6728, "FL_shank_joint": 0.0595,
    "FR_hip_joint": 0.0103, "FR_thigh_joint": 0.6728, "FR_shank_joint": 0.0759,
    "RR_hip_joint": 0.0103, "RR_thigh_joint": 0.8042, "RR_shank_joint": 0.0595,
    "RL_hip_joint": 0.0061, "RL_thigh_joint": 0.8042, "RL_shank_joint": 0.0595,
  },
  joint_vel={".*": 0.0},
)

_foot_regex = "^[FR][LR]_foot_collision$"

# 足先の球だけが床と接触する。
FEET_ONLY_COLLISION = CollisionCfg(
  geom_names_expr=(_foot_regex,),
  contype=0,
  conaffinity=1,
  condim=3,
  priority=1,
  friction=(0.8,),
)

XGO_ARTICULATION = EntityArticulationInfoCfg(
  # 値は MJCF の position アクチュエータ (kp=1.2, kv=0.04, ±0.5 Nm) と同じ。
  # TODO: 実機のステップ応答から kp/kv/トルク上限を同定する。
  actuators=(
    BuiltinPositionActuatorCfg(
      target_names_expr=(".*_hip_joint", ".*_thigh_joint", ".*_shank_joint"),
      stiffness=1.2,
      damping=0.04,
      effort_limit=0.5,
      armature=0.002,
      frictionloss=0.001,
    ),
  ),
  soft_joint_pos_limit_factor=0.9,
)

# 初期姿勢からの action スケール [rad]。
XGO_ACTION_SCALE = 0.3


def get_xgo_robot_cfg(body_collision: bool = False) -> EntityCfg:
  return EntityCfg(
    init_state=INIT_STATE,
    # 既定では他の geom の衝突が無効にされるので、body_collision のときは残す。
    collisions=(replace(FEET_ONLY_COLLISION, disable_other_geoms=not body_collision),),
    spec_fn=lambda: get_spec(body_collision),
    articulation=XGO_ARTICULATION,
  )


if __name__ == "__main__":
  from mjlab.entity.entity import Entity

  robot = Entity(get_xgo_robot_cfg())
  m = robot.spec.compile()
  print("nq", m.nq, "nu", m.nu, "mass", m.body_subtreemass[1])
