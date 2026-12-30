import os
import sys, numpy as np, mujoco, warnings, os
warnings.filterwarnings("ignore"); os.environ["MUJOCO_GL"]="egl"
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import build as B
from xgo_lite.robot import INIT_STATE
m = B.build("flex", young=3e3).compile(); d = mujoco.MjData(m)
RA = m.jnt_qposadr[m.joint("root").id]
d.qpos[:] = m.qpos0; d.qpos[RA:RA+3]=[0.18,0,0.135]; d.qpos[RA+3:RA+7]=[1,0,0,0]
for i in range(m.nu):
    jn=m.joint(m.actuator_trnid[i,0]).name; d.qpos[m.jnt_qposadr[m.joint(jn).id]]=INIT_STATE.joint_pos[jn]; d.ctrl[i]=INIT_STATE.joint_pos[jn]
mujoco.mj_forward(m,d)
for k in range(1000): mujoco.mj_step(m,d)
foot=[m.geom(f"{l}_foot_collision").id for l in ("FR","FL","RR","RL")]
print("root z", round(d.qpos[RA+2],4), "foot z", [round(d.geom_xpos[g][2],4) for g in foot])
m.vis.global_.offwidth=960; m.vis.global_.offheight=480
r = mujoco.Renderer(m, 480, 960)
cam = mujoco.MjvCamera(); cam.lookat[:] = [0.18,0,0.06]; cam.distance=0.7
imgs=[]
for az,el in ((90,-10),(135,-30)):
    cam.azimuth, cam.elevation = az, el; r.update_scene(d, camera=cam); imgs.append(r.render().copy())
import zlib, struct
def png(path, img):
    h,w,_=img.shape; raw=b"".join(b"\x00"+img[y].tobytes() for y in range(h))
    ch=lambda t,dt: struct.pack(">I",len(dt))+t+dt+struct.pack(">I",zlib.crc32(t+dt)&0xffffffff)
    open(path,"wb").write(b"\x89PNG\r\n\x1a\n"+ch(b"IHDR",struct.pack(">IIBBBBB",w,h,8,2,0,0,0))+ch(b"IDAT",zlib.compress(raw))+ch(b"IEND",b""))
png(os.path.dirname(os.path.abspath(__file__))+"/cushion.png", np.concatenate(imgs,axis=0))
