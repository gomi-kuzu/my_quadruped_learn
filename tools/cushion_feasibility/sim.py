import os
import sys, time, numpy as np, mujoco
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import build as B
from xgo_lite.robot import INIT_STATE
kind = sys.argv[1]; nworld = int(sys.argv[2]); secs = float(sys.argv[3])
import json; kw = json.loads(sys.argv[4]) if len(sys.argv)>4 else {}
sp = B.build(kind, **kw); m = sp.compile()
d = mujoco.MjData(m)
d.qpos[:] = m.qpos0
RA = m.jnt_qposadr[m.joint("root").id]
# freejoint is first joint
d.qpos[RA:RA+3] = [0.18, 0.0, 0.10 + 0.03 + 0.005]
d.qpos[RA+3:RA+7] = [1,0,0,0]
tgt = {}
for i in range(m.nu):
    jn = m.joint(m.actuator_trnid[i,0]).name; v = INIT_STATE.joint_pos[jn]
    d.ctrl[i] = v; d.qpos[m.jnt_qposadr[m.joint(jn).id]] = v
mujoco.mj_forward(m, d)
nstep = int(secs / m.opt.timestep)
# ---- CPU reference
t0 = time.time(); zs=[]
for k in range(nstep):
    mujoco.mj_step(m, d)
    if k % 100 == 0: zs.append(d.qpos[RA+2])
print(f"[CPU] {nstep} steps {time.time()-t0:.1f}s root z: start {zs[0]:.4f} end {d.qpos[RA+2]:.4f} nan={np.isnan(d.qpos).any()}")
if m.nflex:
    fz = d.flexvert_xpos[:, 2]; print(f"[CPU] cushion vertex z min {fz.min():.4f} max {fz.max():.4f} (initial top 0.03)")
# ---- Warp
import mujoco_warp as mjw, warp as wp
d0 = mujoco.MjData(m); d0.qpos[:] = m.qpos0; d0.qpos[RA:RA+3]=[0.18,0,0.135]; d0.qpos[RA+3:RA+7]=[1,0,0,0]
for i in range(m.nu):
    jn = m.joint(m.actuator_trnid[i,0]).name; d0.qpos[m.jnt_qposadr[m.joint(jn).id]] = INIT_STATE.joint_pos[jn]; d0.ctrl[i]=INIT_STATE.joint_pos[jn]
mujoco.mj_forward(m, d0)
with wp.ScopedDevice("cuda:0"):
    mw = mjw.put_model(m)
    dw = mjw.put_data(m, d0, nworld=nworld, nconmax=int(__import__("os").environ.get("NCON","150")), njmax=int(__import__("os").environ.get("NJ","500")))
    for _ in range(3): mjw.step(mw, dw)
    wp.synchronize(); t0 = time.time(); n = 250
    for _ in range(n): mjw.step(mw, dw)
    wp.synchronize(); dt = time.time() - t0
    q = dw.qpos.numpy(); print(f"[Warp] nworld={nworld}: {n} steps {dt:.2f}s -> {nworld*n/dt:,.0f} world-steps/s, nan={np.isnan(q).any()}, root z mean {q[:,RA+2].mean():.4f}")
