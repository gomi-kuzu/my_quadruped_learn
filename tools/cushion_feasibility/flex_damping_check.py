import os
import sys, numpy as np, mujoco, warnings
warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import build as B
def run(label, body, dt=0.002, secs=1.0, opt='', gravity=True):
    xml=f'''<mujoco><option timestep="{dt}" integrator="Euler" {opt}/>
    <worldbody><geom name="floor" type="plane" size="0 0 0.05"/>{body}</worldbody></mujoco>'''
    m=mujoco.MjModel.from_xml_string(xml); d=mujoco.MjData(m)
    for k in range(int(secs/dt)): mujoco.mj_step(m,d)
    v=d.flexvert_xpos; print(f"{label}: t={d.time:.3f}/{secs} z[{v[:,2].min():.4f},{v[:,2].max():.4f}]",flush=True)
base='''<flexcomp name="c" type="grid" count="7 7 2" spacing="0.045 0.045 0.03" pos="0.18 0 0.015" radius="0.001" dim="3" mass="0.3">
 {inner}</flexcomp>'''
run("elasticity only", base.format(inner='<elasticity young="1e4" poisson="0.2"/>'))
run("elast+damping", base.format(inner='<elasticity young="1e4" poisson="0.2" damping="0.1"/>'))
run("elast+contact", base.format(inner='<contact condim="3" solref="0.01 1" selfcollide="none"/><elasticity young="1e4" poisson="0.2"/>'))
run("elast+contact default", base.format(inner='<contact selfcollide="none"/><elasticity young="1e4" poisson="0.2"/>'))
run("zero gravity elast", base.format(inner='<elasticity young="1e4" poisson="0.2"/>'), opt='gravity="0 0 0"')
run("pos z 0.05 (no floor contact)", base.replace('0.015"','0.1"').format(inner='<elasticity young="1e4" poisson="0.2"/>'))
