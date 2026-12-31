"""クッションのタスクに、胴体の前面カメラの画像 (RGB) を方策の入力として加えたもの。

実機の Raspberry Pi カメラ (OV5647、4:3、垂直の視野角 約 41°) を想定している。
画像は小さく (64×48) して CNN (spatial softmax) で特徴にし、固有感覚の入力と合わせて PPO で学習する。
"""

import numpy as np
import mujoco

from mjlab.envs import ManagerBasedRlEnvCfg
from mjlab.envs.mdp import dr
from mjlab.managers.event_manager import EventTermCfg
from mjlab.managers.observation_manager import ObservationGroupCfg, ObservationTermCfg
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.rl import RslRlModelCfg
from mjlab.sensor import CameraSensorCfg
from mjlab.tasks.manipulation import mdp as manip_mdp
from mjlab.tasks.registry import register_mjlab_task
from mjlab.tasks.velocity.rl import VelocityOnPolicyRunner

from xgo_lite.tasks.cushion import xgo_lite_cushion_env_cfg, xgo_lite_cushion_ppo_runner_cfg

# 実機: 立位で床から 125 mm、基板の表面から 5 mm 奥。胴体の座標では (0.105, 0, 0.027)。
CAMERA_POS = (0.105, 0.0, 0.027)
CAMERA_FOVY = 41.4  # 度。OV5647 の標準レンズ (垂直)
IMAGE_SIZE = (48, 64)  # (高さ, 幅)

_CNN_CFG = {
  "output_channels": [16, 32],
  "kernel_size": [5, 3],
  "stride": [2, 2],
  "padding": "zeros",
  "activation": "elu",
  "max_pool": False,
  "global_pool": "none",
  "spatial_softmax": True,
  "spatial_softmax_temperature": 1.0,
}
_CNN_MODEL = "mjlab.rl.spatial_softmax:SpatialSoftmaxCNNModel"


def forward_camera_quat() -> tuple[float, float, float, float]:
  """胴体の +x (前) を向き、+z が上になるカメラの向き。MuJoCo のカメラは -z を見て +y が上。"""
  mat = np.array([(0.0, -1.0, 0.0), (0.0, 0.0, 1.0), (-1.0, 0.0, 0.0)]).T.flatten()
  quat = np.zeros(4)
  mujoco.mju_mat2Quat(quat, mat)
  return tuple(float(q) for q in quat)


def xgo_lite_cushion_camera_env_cfg(play: bool = False, base=xgo_lite_cushion_env_cfg) -> ManagerBasedRlEnvCfg:
  cfg = base(play=play)

  cam = CameraSensorCfg(
    name="front_cam",
    parent_body="robot/body",
    pos=CAMERA_POS,
    quat=forward_camera_quat(),
    fovy=CAMERA_FOVY,
    height=IMAGE_SIZE[0],
    width=IMAGE_SIZE[1],
    data_types=("rgb",),
    enabled_geom_groups=(0, 1, 2),
    use_shadows=False,
    use_textures=True,
  )
  cfg.scene.sensors = (cfg.scene.sensors or ()) + (cam,)
  cfg.observations["camera"] = ObservationGroupCfg(
    terms={
      "front_rgb": ObservationTermCfg(func=manip_mdp.camera_rgb, params={"sensor_name": "front_cam"})
    },
    concatenate_terms=True,
    enable_corruption=False,
  )

  # 見た目への依存を減らすため、クッションの色を毎回ランダムにする。
  cfg.events["cushion_color"] = EventTermCfg(
    func=dr.geom_rgba,
    mode="reset",
    params={
      "asset_cfg": SceneEntityCfg("cushion", geom_names=("cushion_box",)),
      "operation": "abs",
      "distribution": "uniform",
      "axes": [0, 1, 2],
      "ranges": (0.0, 1.0),
    },
  )
  return cfg


def xgo_lite_cushion_camera_ppo_runner_cfg():
  cfg = xgo_lite_cushion_ppo_runner_cfg()
  cfg.experiment_name = "xgo_lite_velocity_cushion_camera"
  cfg.actor = RslRlModelCfg(
    hidden_dims=(256, 128, 64),
    activation="elu",
    obs_normalization=True,
    cnn_cfg=_CNN_CFG,
    class_name=_CNN_MODEL,
    distribution_cfg={"class_name": "GaussianDistribution", "init_std": 1.0, "std_type": "scalar"},
  )
  cfg.critic = RslRlModelCfg(
    hidden_dims=(256, 128, 64),
    activation="elu",
    obs_normalization=True,
    cnn_cfg=_CNN_CFG,
    class_name=_CNN_MODEL,
  )
  cfg.obs_groups = {"actor": ("actor", "camera"), "critic": ("critic", "camera")}
  return cfg


register_mjlab_task(
  task_id="Xgo-Lite-Velocity-Cushion-Camera",
  env_cfg=xgo_lite_cushion_camera_env_cfg(),
  play_env_cfg=xgo_lite_cushion_camera_env_cfg(play=True),
  rl_cfg=xgo_lite_cushion_camera_ppo_runner_cfg(),
  runner_cls=VelocityOnPolicyRunner,
)
