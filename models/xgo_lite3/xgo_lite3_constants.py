"""Xgo_lite3 constants."""

from pathlib import Path

import mujoco

from src import SRC_PATH
from mjlab.actuator import XmlPositionActuatorCfg
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg
from mjlab.utils.os import update_assets

##
# MJCF and assets.
##

XGO_LITE3_XML: Path = (
  SRC_PATH / "assets" / "robots" / "xgo_lite3" / "xmls" / "xgo_lite3.xml"
)
assert XGO_LITE3_XML.exists()


def get_assets(meshdir: str) -> dict[str, bytes]:
  """Load mesh assets for Xgo_lite3 from the mesh directory referenced by meshdir."""
  assets: dict[str, bytes] = {}
  meshdir_clean = meshdir.rstrip("/")
  mesh_path = (XGO_LITE3_XML.parent / meshdir_clean).resolve()
  update_assets(assets, mesh_path, meshdir_clean)
  return assets


def get_spec() -> mujoco.MjSpec:
  spec = mujoco.MjSpec.from_file(str(XGO_LITE3_XML))
  spec.assets = get_assets(spec.meshdir)
  return spec


##
# Actuator config.
##

XGO_LITE3_XML_ACTUATOR = XmlPositionActuatorCfg(
  target_names_expr=(".*",),
)

##
# Keyframes.
##

INIT_STATE = EntityCfg.InitialStateCfg(
  pos=(0.0, 0.0, 0.0),
  joint_pos={
    "mainarm_joint": 0.0,
    "forearm_joint": 0.0,
    "FR_hip_joint": 0.0,
    "FR_thigh_joint": 0.0,
    "FR_shank_joint": 0.0,
    "FL_hip_joint": 0.0,
    "FL_thigh_joint": 0.0,
    "FL_shank_joint": 0.0,
    "RR_hip_joint": 0.0,
    "RR_thigh_joint": 0.0,
    "RR_shank_joint": 0.0,
    "RL_hip_joint": 0.0,
    "RL_thigh_joint": 0.0,
    "RL_shank_joint": 0.0,
  },
  joint_vel={".*": 0.0},
)

##
# Final config.
##

XGO_LITE3_ARTICULATION = EntityArticulationInfoCfg(
  actuators=(XGO_LITE3_XML_ACTUATOR,),
  soft_joint_pos_limit_factor=0.9,
)


def get_XGO_LITE3_robot_cfg() -> EntityCfg:
  return EntityCfg(
    init_state=INIT_STATE,
    collisions=(),
    spec_fn=get_spec,
    articulation=XGO_LITE3_ARTICULATION,
  )


def get_xgo_lite3_robot_cfg() -> EntityCfg:
  return get_XGO_LITE3_robot_cfg()
