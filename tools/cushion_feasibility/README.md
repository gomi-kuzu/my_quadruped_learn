# 柔軟物 (クッション) の実現性確認

MuJoCo Warp でクッションのような柔軟物を並列シミュレーションできるかの検証スクリプト。
学習には使っていない (学習用は `xgo_lite/cushion.py`)。結果の要点は [docs/mjlab/05-soft-objects.md](../../docs/mjlab/05-soft-objects.md)。

| ファイル | 内容 |
|---|---|
| `build.py` | Xgo (立位) + クッションのシーンを作る。`flex` は `flexcomp` の柔軟体、`soft` は接触を柔らかくした剛体の箱 |
| `sim.py` | CPU の MuJoCo と MJWarp の両方で動かし、安定性と速度を測る。`python sim.py flex 1024 1.5 '{"young":1e4}'` |
| `render.py` | CPU で数秒シミュレーションし、クッションの上に立つ様子を `cushion.png` に出力する |
| `flex_damping_check.py` | 柔軟体が発散する原因 (弾性の減衰) を切り分けたスクリプト |

実行は `my_quadruped_warp` 環境で、リポジトリのルートから行う。
