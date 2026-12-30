"""Xgo + クッション (flex / 柔らかい箱) のシーンを作る (柔軟物の実現性確認用).

使い方: python tools/cushion_feasibility/build.py [flex|soft]
"""
import math, mujoco
from xgo_lite.robot import get_spec, INIT_STATE

KP, KV = 1.2, 0.04
DT = 0.002
def robot_spec():
    sp = get_spec()
    # position actuators (same as training cfg)
    for j in [j.name for j in sp.joints if j.name.endswith(("hip_joint","thigh_joint","shank_joint"))]:
        a = sp.add_actuator(name=j.replace("_joint","_act"), target=j, trntype=mujoco.mjtTrn.mjTRN_JOINT)
        a.gaintype = mujoco.mjtGain.mjGAIN_FIXED; a.biastype = mujoco.mjtBias.mjBIAS_AFFINE
        a.gainprm[0] = KP; a.biasprm[:3] = [0, -KP, -KV]; a.forcerange=[-0.5,0.5]; a.forcelimited=1
    return sp

FLEX = """
<mujoco>
  <option timestep="{dt}" integrator="Euler"/>
  <worldbody>
    <geom name="floor" type="plane" size="0 0 0.05" contype="1" conaffinity="1" friction="0.8 0.02 0.01"/>
    <light pos="0 0 2" dir="0 0 -1"/>
    {cushion}
  </worldbody>
</mujoco>
"""
FLEXCOMP = """
    <flexcomp name="cushion" type="grid" count="{nx} {ny} {nz}" spacing="{sx} {sy} {sz}" pos="{x} 0 {z}"
              radius="0.001" dim="3" mass="{mass}" rgba="0.9 0.5 0.3 1">
      <contact condim="3" friction="0.8 0.02 0.01" solref="0.01 1" selfcollide="none"/>
      <elasticity young="{young}" poisson="0.2" damping="{damp}"/>
    </flexcomp>"""
SOFTBOX = """
    <geom name="cushion" type="box" size="{hx} {hy} {hz}" pos="{x} 0 {hz}" rgba="0.9 0.5 0.3 1"
          contype="1" conaffinity="1" solref="{tc} {dr}" solimp="0.5 0.9 0.01" friction="0.8 0.02 0.01"/>"""

def build(kind="flex", young=1e4, x=0.18, thick=0.03, n=7, nz=2, mass=0.3, dt=None, damp=0.0):
    if kind == "flex":
        sz=thick/(nz-1); sp_=0.27/(n-1)
        c = FLEXCOMP.format(nx=n,ny=n,nz=nz,sx=sp_,sy=sp_,sz=sz,x=x,z=thick/2,mass=mass,young=young,damp=damp)
        scene = mujoco.MjSpec.from_string(FLEX.format(cushion=c, dt=dt or DT))
    else:
        c = SOFTBOX.format(hx=0.15,hy=0.15,hz=thick/2,x=x,tc=0.05,dr=1.0)
        scene = mujoco.MjSpec.from_string(FLEX.format(cushion=c, dt=dt or DT))
    robot = robot_spec()
    frame = scene.worldbody.add_frame(pos=[0,0,0.10])
    frame.attach_body(robot.body("body"), "", "")
    return scene

def init_qpos(m):
    import numpy as np
    d = mujoco.MjData(m)
    for name, v in INIT_STATE.joint_pos.items():
        d.qpos[m.jnt_qposadr[m.joint(name).id]] = v
    return d

if __name__ == "__main__":
    import sys, numpy as np
    kind = sys.argv[1] if len(sys.argv) > 1 else "flex"
    sp = build(kind); m = sp.compile(); print(kind, "nq", m.nq, "nv", m.nv, "nflex", m.nflex, "nu", m.nu)
