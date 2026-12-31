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


# ---------------------------------------------------------------------------
# 環境ごとの難易度 (レベル) によるクッションのカリキュラム (V2 タスク用)
# ---------------------------------------------------------------------------
# (上面の高さの上限 [m], 接触の時定数の上限 [s])。高さは毎回 0〜上限、時定数は TAU_MIN〜上限から選ぶ。
# 高さの下限は常に 0 (平地を含む)。時定数が小さいほど硬く、最初のレベルでは剛体に近い。
CUSHION_LEVELS = [
  (0.01, 0.02),
  (0.02, 0.03),
  (0.03, 0.04),
  (0.04, 0.06),
  (0.05, 0.08),
  (0.05, 0.10),
  (0.05, 0.12),
]
HARD_TAU = 0.03  # 時定数がこれ以下なら「硬い段差」と数える [s]
CUSHION_TAU_MIN = 0.01  # 刻み 0.005 s の 2 倍。これより小さくしても MuJoCo が丸める


def _level_tensor(env) -> torch.Tensor:
  if not hasattr(env, "_cushion_level"):
    env._cushion_level = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
    env._cushion_top = torch.zeros(env.num_envs, device=env.device)
    env._cushion_tau = torch.zeros(env.num_envs, device=env.device)
    env._cushion_success = {}  # 4 cm 以上の段差の成功率の移動平均 (硬い / 柔らかい)
  return env._cushion_level


def reset_cushion_level(
  env,
  env_ids: torch.Tensor | None,
  asset_cfg: SceneEntityCfg,
  levels: list[tuple[float, float]] = CUSHION_LEVELS,
  pose_range: dict[str, tuple[float, float]] | None = None,
) -> None:
  """環境ごとのレベルに応じて、クッションの上面の高さ (0〜上限) を選び、位置を置く。"""
  from mjlab.envs.mdp.events import _sample_se3_range, resolve_env_ids
  from mjlab.utils.lab_api.math import quat_from_euler_xyz, quat_mul
  from xgo_lite import cushion as cushion_mod

  env_ids = resolve_env_ids(env, env_ids)
  lv = _level_tensor(env)[env_ids]
  max_top = torch.tensor([l[0] for l in levels], device=env.device)[lv]
  top = torch.rand(len(env_ids), device=env.device) * max_top
  env._cushion_top[env_ids] = top
  mid = sum(cushion_mod.TOP_HEIGHT_RANGE) / 2
  pose = _sample_se3_range(pose_range or {}, (len(env_ids), 6), env.device)
  pose[:, 2] = top - mid
  asset = env.scene[asset_cfg.name]
  root = asset.data.default_root_state[env_ids].clone()
  pos = root[:, 0:3] + pose[:, 0:3] + env.scene.env_origins[env_ids]
  quat = quat_mul(root[:, 3:7], quat_from_euler_xyz(pose[:, 3], pose[:, 4], pose[:, 5]))
  asset.write_mocap_pose_to_sim(torch.cat([pos, quat], dim=-1), env_ids=env_ids)


@requires_model_fields("geom_solref")
def cushion_softness_level(
  env,
  env_ids: torch.Tensor | None,
  asset_cfg: SceneEntityCfg,
  levels: list[tuple[float, float]] = CUSHION_LEVELS,
  tau_min: float = CUSHION_TAU_MIN,
  hard_prob: float = 0.0,
) -> None:
  """環境ごとのレベルに応じて、クッションの接触の時定数 (tau_min〜上限) を選ぶ。

  hard_prob の割合の環境では、レベルによらず硬い範囲 (HARD_TAU 以下) から選ぶ。
  """
  from mjlab.envs.mdp.dr._core import _get_entity_indices
  from mjlab.envs.mdp.events import resolve_env_ids

  env_ids = resolve_env_ids(env, env_ids)
  lv = _level_tensor(env)[env_ids]
  tau_max = torch.tensor([l[1] for l in levels], device=env.device)[lv]
  force_hard = torch.rand(len(env_ids), device=env.device) < hard_prob
  tau_max = torch.where(force_hard, tau_max.clamp(max=HARD_TAU), tau_max)
  tau = tau_min + torch.rand(len(env_ids), device=env.device) * (tau_max - tau_min)
  env._cushion_tau[env_ids] = tau
  asset = env.scene[asset_cfg.name]
  idx = _get_entity_indices(asset.indexing, asset_cfg, "geom", False)
  env_grid, geom_grid = torch.meshgrid(env_ids.to(torch.int), idx, indexing="ij")
  env.sim.model.geom_solref[env_grid, geom_grid, 0] = tau[:, None].expand(-1, len(idx))


def cushion_levels(
  env,
  env_ids: torch.Tensor,
  levels: list[tuple[float, float]] = CUSHION_LEVELS,
  hard_fraction: float = 0.6,
  margin: float = 0.05,
  half_y: float = 0.2,
) -> dict[str, torch.Tensor]:
  """終わったエピソードの結果で、環境ごとのレベルを上げ下げする。

  - 成功: クッションの幅 (±half_y) の中で、向こう側の縁 + margin を越えた (転倒していても、越えたあとなら成功)。
    横の位置を見ないと、クッションの脇へ回り込む方策でもレベルが上がってしまう
  - 失敗: それより手前で終わった (転倒、または手前で停止)
  - 判定に使うのは、そのレベルの上限の hard_fraction 以上の高さだったエピソードだけ
    (低い高さを越えただけで上がったり、低い高さで失敗して下がったりしないようにする)
  - 成功で +1、失敗で -1 (最低 0)
  """
  from xgo_lite import cushion as cushion_mod

  lv_all = _level_tensor(env)
  ids = env_ids if isinstance(env_ids, torch.Tensor) else torch.arange(env.num_envs, device=env.device)
  done = env.episode_length_buf[ids] > 1  # リセット直後 (最初の reset) は判定しない
  lv = lv_all[ids]
  max_top = torch.tensor([l[0] for l in levels], device=env.device)[lv]
  hard = env._cushion_top[ids] >= hard_fraction * max_top
  x = env.scene["robot"].data.root_link_pos_w[ids, 0] - env.scene.env_origins[ids, 0]
  y = env.scene["robot"].data.root_link_pos_w[ids, 1] - env.scene.env_origins[ids, 1]
  success = (x > cushion_mod.CUSHION_X + cushion_mod.HALF_X + margin) & (y.abs() < half_y)
  up = done & hard & success
  down = done & hard & ~success
  new = torch.where(up, lv + 1, torch.where(down, lv - 1, lv)).clamp(0, len(levels) - 1)
  lv_all[ids] = new
  # 硬い段差と柔らかい段差の成功率を分けて記録する (4 cm 以上だけ)。
  is_hard = env._cushion_tau[ids] <= HARD_TAU
  for name, sel in (("hard", is_hard), ("soft", ~is_hard)):
    sel = sel & done & (env._cushion_top[ids] >= 0.04)
    if sel.any():
      k = 0.98 ** int(sel.sum())
      new_rate = success[sel].float().mean()
      env._cushion_success[name] = k * env._cushion_success.get(name, new_rate) + (1 - k) * new_rate
  return {
    **{f"success_4cm_{n}": env._cushion_success.get(n, torch.tensor(0.0)) for n in ("hard", "soft")},
    "mean_level": lv_all.float().mean(),
    "frac_top_level": (lv_all == len(levels) - 1).float().mean(),
    "success_rate": (success[done & hard].float().mean() if (done & hard).any() else torch.tensor(0.0, device=env.device)),
  }


def track_linear_velocity_world(env, std: float, command_name: str) -> torch.Tensor:
  """速度コマンドへの追従を、胴体座標ではなく世界座標 (前方 = +x) で測る報酬。

  胴体座標で測ると、段差の縁で横を向き、縁に沿って歩くだけで満点に近くなる。
  """
  cmd = env.command_manager.get_command(command_name)
  vel = env.scene["robot"].data.root_link_lin_vel_w
  err = torch.sum(torch.square(cmd[:, :2] - vel[:, :2]), dim=1) + torch.square(vel[:, 2])
  return torch.exp(-err / std**2)


def forward_progress(env, command_name: str) -> torch.Tensor:
  """世界座標の前進速度 / 指令 (0〜1)。止まっているときにも、前に進む手がかりを与える。"""
  cmd = env.command_manager.get_command(command_name)[:, 0].clamp(min=0.05)
  return (env.scene["robot"].data.root_link_lin_vel_w[:, 0] / cmd).clamp(0.0, 1.0)


# ---------------------------------------------------------------------------
# V3 タスク用: 平らな床では足先だけで歩かせる
# ---------------------------------------------------------------------------
def body_floor_contact(env, sensor_name: str) -> torch.Tensor:
  """膝・すね・もも・胴体のうち、床に触れている部位の数。クッションとの接触は数えない。"""
  return (env.scene[sensor_name].data.found > 0).float().sum(dim=1)


def on_open_floor(env, clearance: float = 0.15, center: float | None = None, half_x: float | None = None) -> torch.Tensor:
  """胴体がクッションの前後の縁から clearance 以上離れた、平らな床の上にいるか。"""
  from xgo_lite import cushion as cushion_mod

  x = env.scene["robot"].data.root_link_pos_w[:, 0] - env.scene.env_origins[:, 0]
  center = cushion_mod.CUSHION_X if center is None else center
  half_x = cushion_mod.HALF_X if half_x is None else half_x
  return (x - center).abs() > half_x + clearance


def low_body_on_floor(env, min_height: float = 0.085, scale: float = 0.03) -> torch.Tensor:
  """平らな床の上で、胴体が min_height [m] より低い分 (scale で割り、0〜1)。縁の近くでは 0。"""
  z = env.scene["robot"].data.root_link_pos_w[:, 2] - env.scene.env_origins[:, 2]
  return ((min_height - z) / scale).clamp(0.0, 1.0) * on_open_floor(env)
