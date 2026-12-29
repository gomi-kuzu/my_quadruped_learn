"""XGO-Lite (Lite3 流用モデル、Lite2 実機に合わせ済み) の mjlab ロボット設定."""

from pathlib import Path

import mujoco

from mjlab.actuator import BuiltinPositionActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.utils.spec_config import CollisionCfg

XGO_XML: Path = (
  Path(__file__).resolve().parent.parent / "models" / "xgo_lite3" / "xmls" / "xgo_lite3.xml"
)
assert XGO_XML.exists()

LEGS = ("FR", "FL", "RR", "RL")
ARM_JOINTS = ("mainarm_joint", "forearm_joint")

# shank body 座標系での足先 (q=0 で shank は +x 向き。メッシュ先端から算出)。
FOOT_POS = (0.0668, 0.0188, 0.0)
FOOT_RADIUS = 0.009
# 胴体 (body) 座標系での IMU 位置 ≒ 重心。
IMU_POS = (0.009, 0.0, 0.002)


def get_spec() -> mujoco.MjSpec:
  spec = mujoco.MjSpec.from_file(str(XGO_XML))

  # メッシュはすべて見た目専用にする。衝突は足先の球だけ。
  for g in spec.geoms:
    g.contype = 0
    g.conaffinity = 0

  # アクチュエータは mjlab 側 (XGO_ARTICULATION) で作り直すので MJCF のものは消す。
  for act in list(spec.actuators):
    spec.delete(act)
  # アーム (mainarm/forearm) は歩行では使わないので 0 rad で固定する。
  for j in list(spec.joints):
    if j.name in ARM_JOINTS:
      spec.delete(j)

  for leg in LEGS:
    shank = spec.body(f"{leg}_shank")
    shank.add_geom(
      name=f"{leg}_foot_collision",
      type=mujoco.mjtGeom.mjGEOM_SPHERE,
      size=[FOOT_RADIUS, 0, 0],
      pos=list(FOOT_POS),
      rgba=[1, 0.3, 0.3, 1],
      group=3,
    )
    shank.add_site(name=leg, pos=list(FOOT_POS), size=[0.004, 0, 0], group=5)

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


# 実機 Lite2 の立位に近い姿勢 [rad]。thigh +0.7 (≒40°) は実機の立位値、
# shank は足先がほぼ真下に来る値 (要実機照合)。
INIT_STATE = EntityCfg.InitialStateCfg(
  pos=(0.0, 0.0, 0.125),
  joint_pos={
    ".*_hip_joint": 0.0,
    ".*_thigh_joint": 0.7,
    ".*_shank_joint": 0.7,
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


def get_xgo_robot_cfg() -> EntityCfg:
  return EntityCfg(
    init_state=INIT_STATE,
    collisions=(FEET_ONLY_COLLISION,),
    spec_fn=get_spec,
    articulation=XGO_ARTICULATION,
  )


if __name__ == "__main__":
  from mjlab.entity.entity import Entity

  robot = Entity(get_xgo_robot_cfg())
  m = robot.spec.compile()
  print("nq", m.nq, "nu", m.nu, "mass", m.body_subtreemass[1])
