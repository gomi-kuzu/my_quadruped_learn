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


def get_spec(half_y: float = HALF_Y, priority: int = 0) -> mujoco.MjSpec:
  # solmix は MjSpec の Python API に無いので XML で書く。
  # solmix を大きくすると、足先 (solmix=1) との接触でクッション側の柔らかさが支配的になる。
  return mujoco.MjSpec.from_string(f"""
<mujoco>
  <worldbody>
    <body name="cushion">
      <geom name="cushion_box" type="box" size="{HALF_X} {half_y} {HALF_Z}"
            rgba="0.9 0.5 0.3 1" contype="1" conaffinity="0" condim="3"
            friction="0.8 0.02 0.01" solref="0.06 1" solimp="0.5 0.9 0.01 0.5 2" solmix="100" priority="{priority}"/>
    </body>
  </worldbody>
</mujoco>
""")


def get_cushion_cfg(half_y: float = HALF_Y, priority: int = 0) -> EntityCfg:
  top = sum(TOP_HEIGHT_RANGE) / 2
  return EntityCfg(
    # 初期位置: ロボット (原点) の 0.18 m 前。z は上面が平均の高さになるようにする。
    init_state=EntityCfg.InitialStateCfg(pos=(CUSHION_X, 0.0, top - HALF_Z)),
    spec_fn=lambda: get_spec(half_y, priority),
  )


def get_flex_spec(
  thickness: float,
  young: float = 3e3,
  mass: float = 0.3,
  nx: int = 13,
  ny: int = 17,
  contact_tc: float = 0.01,
  radius: float = 0.008,
  damping: float = 0.01,
  friction: float = 3.0,
) -> mujoco.MjSpec:
  """本物の柔軟体 (flexcomp, dof="trilinear") のクッション。検証用 (学習には使わない)。

  MuJoCo 公式サンプル model/flex/trilinear.xml と同じ書き方。頂点ごとに自由にした場合より、
  自由度が少なく (nv=54) 安定し、弾性の減衰も指定できる。

  3D の flex は頂点の球 (radius) だけで接触するので、radius が小さいと足先 (半径 9 mm) が
  頂点の間をすり抜けて床まで落ちる。頂点の間隔 (約 2.5 cm) に対して radius を 8 mm 以上にする (5 mm だと足先が落ちた)。
  表面は頂点の面から radius だけ外にずれるので、上面が thickness になるように頂点の面を内側に寄せている。
  """
  nz = 2
  z_bottom = radius
  z_top = max(thickness - radius, z_bottom + 2.2 * radius)  # 頂点の間隔は radius より大きくする必要がある
  return mujoco.MjSpec.from_string(f"""
<mujoco>
  <worldbody>
    <body name="cushion">
      <flexcomp name="cushion_flex" type="grid" count="{nx} {ny} {nz}"
                spacing="{2 * HALF_X / (nx - 1)} {2 * HALF_Y / (ny - 1)} {z_top - z_bottom}"
                pos="0 0 {(z_top + z_bottom) / 2}" radius="{radius}" dim="3" mass="{mass}"
                dof="trilinear" rgba="0.9 0.5 0.3 1">
        <contact condim="3" friction="{friction} 0.02 0.01" solref="{contact_tc} 1" selfcollide="none"/>
        <elasticity young="{young}" poisson="0.2" damping="{damping}"/>
      </flexcomp>
    </body>
  </worldbody>
</mujoco>
""")


# 座布団 (get_zabuton_spec) の寸法。手前の縁は箱のクッションと同じ x = 0.30 m に揃える。
ZABUTON_HALF = 0.28
ZABUTON_X = CUSHION_X - HALF_X + ZABUTON_HALF


def get_zabuton_spec(top: float = 0.05, young: float = 3e3, side: float = 2 * ZABUTON_HALF, n: int = 9, nz: int = 3,
                     mass: float = 1.2, radius: float = 0.005, damping: float = 0.08, friction: float = 0.8,
                     solref_tc: float = 0.01, solimp: str = "0.99 0.999 0.001", priority: int = 2) -> mujoco.MjSpec:
  """座布団 (3D の flex、dof="full")。足の下だけがへこむ。積分器は discrete、刻み 0.005 s で使う。

  - get_flex_spec (trilinear) は全体を少ない自由度で変形させるので、足の下だけのへこみを表せず、硬い。
  - 格子の間隔は 7 cm。細かく (3 cm) すると、300 g の足先が底まで抜けた。
  - 接触は硬めにする。柔らかい接触 (solimp 0.9) だと、沈みの大半が接触のめり込みになり、ヤング率が効かない。
  - young の標準は 3e3 Pa (しっかりめ)、柔らかめは 2e3 Pa。特定の実物ではなく、一般的な綿・ウレタンの座布団を想定した値。
    足先 1 本の沈みは 3e3 Pa で 2〜4 mm (150 g)、4〜17 mm (300 g)。格子が粗いので、場所によって差がある。
    1e3 Pa では、軽い荷重でも要素が潰れきる場所があり、使えない。
  - priority は足先の球 (1) より高くして、座布団側の摩擦と solref を使わせる。
  """
  sp, sz = side / (n - 1), (top - 2 * radius) / (nz - 1)
  return mujoco.MjSpec.from_string(f"""
<mujoco>
  <worldbody>
    <body name="cushion">
      <flexcomp name="cushion_flex" type="grid" dim="3" count="{n} {n} {nz}" spacing="{sp} {sp} {sz}"
                pos="0 0 {top / 2}" radius="{radius}" mass="{mass}" dof="full" rgba="0.65 0.18 0.18 1">
        <elasticity young="{young}" poisson="0.15" damping="{damping}"/>
        <contact condim="3" selfcollide="none" priority="{priority}" friction="{friction} 0.005 0.0001"
                 solref="{solref_tc} 1" solimp="{solimp}"/>
      </flexcomp>
    </body>
  </worldbody>
</mujoco>
""")


def use_discrete(cfg, timestep: float = 0.005) -> None:
  """env の設定を discrete 積分器にする (制御周期 0.02 s は保つ)。mjlab の選択肢に無いので、対応表に足す。"""
  from mjlab.sim import sim as mjlab_sim

  mjlab_sim._INTEGRATOR_MAP["discrete"] = mujoco.mjtIntegrator.mjINT_DISCRETE
  cfg.sim.mujoco.integrator = "discrete"
  cfg.sim.mujoco.timestep = timestep
  cfg.decimation = round(0.02 / timestep)
  # 柔軟体の弾性もソルバーで解くので、反復の上限を増やす
  cfg.sim.mujoco.iterations, cfg.sim.mujoco.ls_iterations = 100, 50


def get_blanket_spec(side: float = 0.5, n: int = 16, young: float = 5e4, thickness: float = 0.003,
                     mass: float = 0.8, radius: float = 0.006, damping: float = 0.02,
                     solref_tc: float = 0.005, solimp: str = "0.99 0.999 0.003",
                     drop_height: float = 0.0, tilt_deg: float = 0.0, folds: int = 1,
                     friction: float = 1.0) -> mujoco.MjSpec:
  """毛布 (2D シェルの flex) を、床に広げた状態で置く spec。

  - dim=2 の flex は MJWarp でも CPU と同じ結果になる。
  - drop_height / tilt_deg を指定すると、斜めに落として、しわの寄った状態で床に着地する。
  - 頂点どうしの間隔は 2*radius より大きくする必要がある (side/(n-1) > 2*radius)。
  - 軽い布 (0.3 kg 以下) だと、足先 (半径 9 mm・約 0.15 kg 相当) が布を押し抜けて床に届く。
    布の質量 0.8 kg と、硬めの solimp/solref でようやく足先が布の上に乗る。
  """
  n = max(n, round(side / 0.033) + 1)  # 間隔を約 3.3 cm に保つ
  folds = max(int(folds), 1)  # 1 = 広げた状態、2 以上 = 蛇腹に折りたたんだ層の数
  if folds > 1:
    n = ((n - 1 + folds - 1) // folds) * folds + 1  # 折り返しの位置が格子点に乗るようにする
  sp = side / (n - 1)
  assert sp > 2 * radius, "spacing must be larger than 2*radius"
  contact = f"""<contact condim="3" friction="{friction} 0.02 0.01" solref="{solref_tc} 1" solimp="{solimp}" selfcollide="auto"/>"""
  elast = f"""<elasticity young="{young}" poisson="0.3" thickness="{thickness}" damping="{damping}"/>"""
  if folds == 1:
    comp = f"""<flexcomp name="blanket_flex" type="grid" count="{n} {n} 1" spacing="{sp} {sp} {2.2 * radius}"
             pos="0 0 {2.1 * radius + drop_height}" euler="{tilt_deg} {tilt_deg * 0.6} 0" radius="{radius}" dim="2" mass="{mass}" rgba="0.85 0.75 0.6 1">
    {elast}{contact}</flexcomp>"""
  else:
    # 蛇腹: u 方向に folds 枚の層へ折りたたみ、層ごとに 2.2*radius ずつ高くして積む
    seg = side / folds
    pts = []
    for i in range(n):
      u = i * sp
      k = min(int(u / seg + 1e-9), folds - 1)
      t = u - k * seg
      x = (t if k % 2 == 0 else seg - t) - seg / 2
      for j in range(n):
        pts.append(f"{x:.5f} {j * sp - side / 2:.5f} {radius * 1.05 + k * 2.2 * radius:.5f}")
    tri = []
    for i in range(n - 1):
      for j in range(n - 1):
        a, b, c, d = i * n + j, i * n + j + 1, (i + 1) * n + j, (i + 1) * n + j + 1
        tri += [f"{a} {b} {c}", f"{b} {d} {c}"]
    comp = f"""<flexcomp name="blanket_flex" type="direct" dim="2" radius="{radius}" mass="{mass}" rgba="0.85 0.75 0.6 1"
             point="{' '.join(pts)}" element="{' '.join(tri)}">
    {elast}{contact}</flexcomp>"""
  xml = f"""
<mujoco>
 <worldbody>
  <body name="blanket">
   {comp}
  </body>
 </worldbody>
</mujoco>"""
  return mujoco.MjSpec.from_string(xml)
