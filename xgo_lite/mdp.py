"""XGO-Lite タスク用の追加イベント (mjlab 標準に無いもの)."""

import torch

from mjlab.envs.mdp.dr._core import (
  _DEFAULT_ASSET_CFG,
  Ranges,
  _randomize_model_field,
)
from mjlab.envs.mdp.dr._types import Distribution, Operation
from mjlab.managers.event_manager import requires_model_fields
from mjlab.managers.scene_entity_config import SceneEntityCfg


@requires_model_fields("geom_solref")
def geom_solref(
  env,
  env_ids: torch.Tensor | None,
  ranges: Ranges,
  asset_cfg: SceneEntityCfg = _DEFAULT_ASSET_CFG,
  distribution: Distribution | str = "uniform",
  operation: Operation | str = "abs",
  axes: list[int] | None = None,
  shared_random: bool = False,
) -> None:
  """geom の接触の solref を環境ごとに変える。既定は軸 0 (時定数)。"""
  _randomize_model_field(
    env,
    env_ids,
    "geom_solref",
    entity_type="geom",
    ranges=ranges,
    distribution=distribution,
    operation=operation,
    asset_cfg=asset_cfg,
    axes=axes,
    shared_random=shared_random,
    default_axes=[0],
    valid_axes=[0, 1],
  )


def cushion_height_stages(env, env_ids, stages: list[dict]) -> dict[str, torch.Tensor]:
  """クッションの上面の高さの範囲を、学習の進み具合 (env.step の回数) に応じて広げる。

  stages: [{"step": 0, "top": (最小, 最大)}, ...]。reset_cushion イベントの z の範囲を書き換える。
  """
  del env_ids
  from xgo_lite import cushion as cushion_mod

  mid = sum(cushion_mod.TOP_HEIGHT_RANGE) / 2
  top = stages[0]["top"]
  for st in stages:
    if env.common_step_counter >= st["step"]:
      top = st["top"]
  term = env.event_manager.get_term_cfg("reset_cushion")
  term.params["pose_range"]["z"] = (top[0] - mid, top[1] - mid)
  return {"top_min": torch.tensor(top[0]), "top_max": torch.tensor(top[1])}
