# my_quadruped

犬型ロボット **XGO-Lite2** の強化学習と Sim2Real に取り組むためのリポジトリ。
XGO-Lite3 のモデルファイルを流用し、関節の向きとリミットを手元の Lite2 実機に合わせている。

## ディレクトリ構成

```
models/xgo_lite2/
  xmls/
    xgo_lite2.xml          MJCF モデル (Lite2 向けに修正済み)
    scene_xgo_lite2.xml    床・ライト付きのシーン
    xgo_lite2.urdf         URDF モデル (MJCF と同じ修正を反映)
    assets/                メッシュ (STL)
  view.py                  MuJoCo ビューアで表示
  render_pose.py           指定姿勢を複数視点から PNG に描画 (ssh 環境向け)
  random_cmd.py
xgo_lite/                  mjlab 用のロボット設定とタスク (MuJoCo Warp + RSL-RL)
  robot.py                 ロボット・アクチュエータ・初期姿勢・センサの定義
  cushion.py               クッション (柔らかい箱・flex の柔軟体) と毛布 (2D 柔軟体) の定義
  mdp.py                   クッションのカリキュラムと、追加の報酬 (mjlab 標準に無いもの)
  tasks/velocity.py        平地の速度追従タスク `Xgo-Lite-Velocity-Flat`
  tasks/cushion.py         クッションを乗り越えるタスク `Xgo-Lite-Velocity-Cushion`
  tasks/cushion_camera.py  上に前面カメラ画像 (64x48 RGB) を入力に足した `Xgo-Lite-Velocity-Cushion-Camera`
  tasks/cushion_v2.py      最大 5 cm、環境ごとの難易度、すね・胴体の衝突あり `…-Cushion-V2` / `…-Cushion-Camera-V2`
  tasks/cushion_v3.py      V2 に、床で膝をつかせない報酬と入力の履歴を追加 `…-Cushion-V3` / `…-Cushion-Camera-V3`
tools/                     評価・描画スクリプト (eval_policy / eval_cushion / eval_cushion_flex / render_cushion / camera_check)
tools/cushion_feasibility/ 柔軟物 (flex) の最初の実現性確認スクリプト
outputs/                   実験で作った動画 (video/)・画像 (image/)。git 管理外
rl/                        MuJoCo Playground (JAX/Brax) による学習コード (旧版)
docs/                      メモ。docs/mjlab/ が現行 (mjlab 版)、docs/*.md は旧 JAX 版
```

## Lite2 実機との対応

関節名の対応 (ドライバ: `xgo_lite2_ros2`)

| 実機 (足先 → 肩) | モデル | リミット [deg] |
|---|---|---|
| lower  | `*_shank_joint` | -70 ～ +50 |
| middle | `*_thigh_joint` | -70 ～ +90 |
| upper  | `*_hip_joint`   | -30 ～ +30 |

- 実機で全軸 0° にした姿勢と、モデルの qpos=0 の姿勢が一致することを確認済み。
- 回転方向も実機と一致させてある (Lite3 元モデルから shank の軸 `0 -1 0` → `0 1 0` に反転)。
- そのため **モデルの関節角 [rad] = 実機ドライバの関節角 [deg] をラジアンにしたもの** で、
  Sim2Real で符号やオフセットの変換は不要。

## 使い方

```bash
# ビューアで表示 (GUI 環境)
python models/xgo_lite2/view.py

# ssh 環境: 姿勢を画像に描画 (脚の色: FR=赤, FL=緑, RR=青, RL=黄)
MUJOCO_GL=egl python models/xgo_lite2/render_pose.py out/ --prefix zero
MUJOCO_GL=egl python models/xgo_lite2/render_pose.py out/ --all thigh=20 --deg --prefix thigh_p20
```

### 学習 (mjlab / MuJoCo Warp)

```bash
conda create -n my_quadruped_warp python=3.12 && conda activate my_quadruped_warp
pip install -r requirements.txt && pip install -e . --no-deps
# GPU を 1 枚に固定して学習 (4096 並列でも VRAM は約 1 GB 未満)
CUDA_VISIBLE_DEVICES=0 python -m mjlab.scripts.train Xgo-Lite-Velocity-Flat --env.scene.num-envs 4096
python -m mjlab.scripts.play Xgo-Lite-Velocity-Flat --checkpoint-file <path>
```

mjlab は PyPI 版が MuJoCo 3.11 固定のため、MuJoCo 4.x 対応の main を commit 固定で使っている。

環境構築・モデル・学習の詳細は [docs/mjlab/](docs/mjlab/README.md) を参照。旧 JAX 版は [docs/setup.md](docs/setup.md)、[docs/training.md](docs/training.md)。

## 現状

- 平地の速度追従: 前進・横移動は追従できる。後退と旋回は追従が弱い ([docs/mjlab/03](docs/mjlab/03-task-and-training.md))。
- 柔らかい箱のクッション (5 cm): カメラ画像ありの方策 (V2・V3) は、最も硬い条件で 81〜92%、それ以外で 93〜98% が越える。
  画像なし (V3) は、柔らかければ 98〜100% 越えるが、硬いと 2〜19% ([docs/mjlab/05](docs/mjlab/05-soft-objects.md))。
- 柔軟体 (flex) のクッション (5 cm) での sim-to-sim 確認: カメラ画像ありの V2 は 86〜91%、V3 は 61〜77% が越える。毛布は挙動を見るところまで ([docs/mjlab/07](docs/mjlab/07-flex-and-blanket.md))。

## 今後

- 平地歩行の改善 (後退、旋回)。足上げの報酬の見直し
- 柔軟体のクッションでの転倒を減らす
- カメラ画像のランダマイズ (明るさ・色・ノイズ・遅延)
- アクチュエータ (kp, kv, トルク上限) を実機のステップ応答から同定する
- 実機の畳みアーム姿勢の測定、ドメインランダマイズと遅延の設定、実機へのデプロイ (Sim2Real)
