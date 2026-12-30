"""クッション (座布団) を表す静止した箱。接触を柔らかくして沈み込みを再現する。

形は剛体の箱のまま (変形はしない)。接触の柔らかさ (solref の timeconst) と高さを
環境ごとに変えて、足が沈む不安定な足場を作る。本物の柔軟体 (flex) は約 30 倍遅いので学習には使わない
(tools/cushion_feasibility/ に検証スクリプトがある)。
"""

import mujoco

from mjlab.entity import EntityCfg

# 箱の大きさ (半分の長さ [m])。高さは地面に埋めて、上面の高さだけを環境ごとに変える。
HALF_X, HALF_Y, HALF_Z = 0.15, 0.20, 0.05
# 上面の高さ = 初期位置 z + HALF_Z。reset で z をずらして 1〜4 cm にする。
TOP_HEIGHT_RANGE = (0.01, 0.04)
# ロボット (原点) からクッションの中心までの距離 [m]。前足 (原点から約 0.08 m 前) が、
# 手前に 0.2 m 前後の余裕を持ってクッションの前縁に届くようにする。
CUSHION_X = 0.45
# 接触の時定数 [s]。大きいほど柔らかい (足が深く沈む)。
SOLREF_TIMECONST_RANGE = (0.03, 0.12)


def get_spec() -> mujoco.MjSpec:
  # solmix は MjSpec の Python API に無いので XML で書く。
  # solmix を大きくすると、足先 (solmix=1) との接触でクッション側の柔らかさが支配的になる。
  return mujoco.MjSpec.from_string(f"""
<mujoco>
  <worldbody>
    <body name="cushion">
      <geom name="cushion_box" type="box" size="{HALF_X} {HALF_Y} {HALF_Z}"
            rgba="0.9 0.5 0.3 1" contype="1" conaffinity="0" condim="3"
            friction="0.8 0.02 0.01" solref="0.06 1" solimp="0.5 0.9 0.01 0.5 2" solmix="100"/>
    </body>
  </worldbody>
</mujoco>
""")


def get_cushion_cfg() -> EntityCfg:
  top = sum(TOP_HEIGHT_RANGE) / 2
  return EntityCfg(
    # 初期位置: ロボット (原点) の 0.18 m 前。z は上面が平均の高さになるようにする。
    init_state=EntityCfg.InitialStateCfg(pos=(CUSHION_X, 0.0, top - HALF_Z)),
    spec_fn=get_spec,
  )
