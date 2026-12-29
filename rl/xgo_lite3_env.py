"""MuJoCo Playground 用 Xgo_lite3 ジョイスティック環境 (既存の mjlab コードは不使用)."""
from pathlib import Path
from typing import Any, Dict, Optional

import jax
import jax.numpy as jp
import mujoco
from ml_collections import config_dict
from mujoco import mjx
from mujoco.mjx._src import math
from mujoco_playground._src import mjx_env

SCENE_XML = (
    Path(__file__).resolve().parent.parent
    / "models" / "xgo_lite3" / "xmls" / "scene_xgo_lite3.xml"
)
LEGS = ("FR", "FL", "RR", "RL")
# shank メッシュ先端付近 (shank body 座標系)
FOOT_POS = (0.0055, 0.0, -0.026)
FOOT_RADIUS = 0.0075


def default_config() -> config_dict.ConfigDict:
    return config_dict.create(
        ctrl_dt=0.02,
        sim_dt=0.004,
        episode_length=1000,
        action_scale=0.3,
        init_height_margin=0.005,
        min_upright=0.5,
        command_range=[0.5, 0.3, 1.0],  # |vx|, |vy|, |yaw rate| の上限
        reward_scales=config_dict.create(
            tracking_lin_vel=1.0,
            tracking_ang_vel=0.5,
            lin_vel_z=-2.0,
            ang_vel_xy=-0.05,
            orientation=-2.0,
            action_rate=-0.01,
            joint_pose=-0.1,
            feet_air_time=1.0,
            termination=-10.0,
        ),
        tracking_sigma=0.25,
    )


def _build_model(cfg) -> mujoco.MjModel:
    spec = mujoco.MjSpec.from_file(str(SCENE_XML))
    # メッシュ同士の衝突は MJX で重いので、足先の球と床だけ衝突させる
    for g in spec.geoms:
        if g.name != "floor":
            g.contype = 0
            g.conaffinity = 0
    for leg in LEGS:
        body = spec.body(f"{leg}_shank")
        body.add_geom(
            name=f"{leg}_foot",
            type=mujoco.mjtGeom.mjGEOM_SPHERE,
            size=[FOOT_RADIUS, 0, 0],
            pos=list(FOOT_POS),
            contype=1,
            conaffinity=0,
            condim=3,
            friction=[0.8, 0.02, 0.01],
            rgba=[1, 0.3, 0.3, 1],
        )
        body.add_site(name=f"{leg}_foot", pos=list(FOOT_POS), size=[0.004, 0, 0])
    model = spec.compile()
    model.opt.timestep = cfg.sim_dt
    model.opt.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    model.opt.iterations = 10
    model.opt.ls_iterations = 10
    return model


class XgoLite3Joystick(mjx_env.MjxEnv):
    def __init__(
        self,
        config: Optional[config_dict.ConfigDict] = None,
        config_overrides: Optional[Dict[str, Any]] = None,
    ):
        super().__init__(config or default_config(), config_overrides)
        cfg = self._config
        self._mj_model = _build_model(cfg)
        self._mjx_model = mjx.put_model(self._mj_model)
        self._xml_path = str(SCENE_XML)
        self._n_substeps = int(round(cfg.ctrl_dt / cfg.sim_dt))
        self._dt = cfg.ctrl_dt

        m = self._mj_model
        self._lo = jp.array(m.actuator_ctrlrange[:, 0])
        self._hi = jp.array(m.actuator_ctrlrange[:, 1])
        self._default_q = jp.array(m.qpos0[7:])  # アクチュエータ順 == 関節順
        self._feet_sites = jp.array([m.site(f"{l}_foot").id for l in LEGS])

        # 初期姿勢: 足先が地面すれすれになる高さを自動算出
        d = mujoco.MjData(m)
        mujoco.mj_forward(m, d)
        foot_z = d.site_xpos[[int(i) for i in self._feet_sites], 2]
        z0 = float(-foot_z.min() + FOOT_RADIUS + cfg.init_height_margin)
        self._init_qpos = jp.array(m.qpos0).at[2].set(z0)

    # ---- MjxEnv 必須プロパティ ----
    @property
    def xml_path(self) -> str:
        return self._xml_path

    @property
    def action_size(self) -> int:
        return self._mj_model.nu

    @property
    def mj_model(self) -> mujoco.MjModel:
        return self._mj_model

    @property
    def mjx_model(self) -> mjx.Model:
        return self._mjx_model

    # ---- 内部ヘルパ ----
    def _sample_command(self, rng: jax.Array) -> jax.Array:
        k1, k2 = jax.random.split(rng)
        r = jp.array(self._config.command_range)
        cmd = jax.random.uniform(k1, (3,), minval=-1.0, maxval=1.0) * r
        zero = jax.random.uniform(k2) < 0.2  # 20% は静止指令
        return jp.where(zero, jp.zeros(3), cmd)

    def _get_obs(self, data, info) -> Dict[str, jax.Array]:
        q = data.qpos[3:7]
        inv = math.quat_inv(q)
        linvel = math.rotate(data.qvel[0:3], inv)
        gyro = data.qvel[3:6]
        gravity = math.rotate(jp.array([0.0, 0.0, -1.0]), inv)
        state = jp.concatenate([
            linvel, gyro, gravity,
            data.qpos[7:] - self._default_q,
            info["last_act"],
            info["command"],
        ])
        return {"state": state}

    # ---- reset / step ----
    def reset(self, rng: jax.Array) -> mjx_env.State:
        rng, key = jax.random.split(rng)
        data = mjx_env.make_data(
            self._mj_model,
            qpos=self._init_qpos,
            qvel=jp.zeros(self._mjx_model.nv),
            ctrl=self._default_q,
        )
        data = mjx.forward(self._mjx_model, data)
        info = {
            "rng": rng,
            "command": self._sample_command(key),
            "last_act": jp.zeros(self.action_size),
            "feet_air_time": jp.zeros(4),
            "last_contact": jp.zeros(4, dtype=bool),
        }
        metrics = {f"reward/{k}": jp.zeros(()) for k in self._config.reward_scales.keys()}
        obs = self._get_obs(data, info)
        return mjx_env.State(data, obs, jp.zeros(()), jp.zeros(()), metrics, info)

    def step(self, state: mjx_env.State, action: jax.Array) -> mjx_env.State:
        cfg = self._config
        ctrl = jp.clip(self._default_q + cfg.action_scale * action, self._lo, self._hi)
        data = mjx_env.step(self._mjx_model, state.data, ctrl, self._n_substeps)

        info = dict(state.info)
        inv = math.quat_inv(data.qpos[3:7])
        gravity = math.rotate(jp.array([0.0, 0.0, -1.0]), inv)
        upright = -gravity[2]
        done = (upright < cfg.min_upright).astype(jp.float32)

        # 足接地・滞空時間
        contact = data.site_xpos[self._feet_sites, 2] < (FOOT_RADIUS + 0.004)
        contact_filt = contact | info["last_contact"]
        first_contact = (info["feet_air_time"] > 0) & contact_filt
        air = info["feet_air_time"] + self._dt
        r_air = jp.sum((air - 0.1) * first_contact) * (jp.linalg.norm(info["command"]) > 0.05)
        info["feet_air_time"] = air * ~contact_filt
        info["last_contact"] = contact

        linvel = math.rotate(data.qvel[0:3], inv)
        gyro = data.qvel[3:6]
        cmd = info["command"]
        s = cfg.tracking_sigma
        rewards = {
            "tracking_lin_vel": jp.exp(-jp.sum((cmd[:2] - linvel[:2]) ** 2) / s),
            "tracking_ang_vel": jp.exp(-((cmd[2] - gyro[2]) ** 2) / s),
            "lin_vel_z": linvel[2] ** 2,
            "ang_vel_xy": jp.sum(gyro[:2] ** 2),
            "orientation": jp.sum(gravity[:2] ** 2),
            "action_rate": jp.sum((action - info["last_act"]) ** 2),
            "joint_pose": jp.sum((data.qpos[7:] - self._default_q) ** 2),
            "feet_air_time": r_air,
            "termination": done,
        }
        scaled = {k: v * cfg.reward_scales[k] for k, v in rewards.items()}
        reward = jp.clip(sum(scaled.values()) * self._dt, 0.0, 10000.0)
        for k, v in scaled.items():
            state.metrics[f"reward/{k}"] = v

        info["last_act"] = action
        obs = self._get_obs(data, info)
        return state.replace(data=data, obs=obs, reward=reward, done=done, info=info)
