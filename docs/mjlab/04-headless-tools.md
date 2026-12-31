# 04. ssh 環境での確認方法

GUI が使えない環境でも、EGL でオフスクリーン描画して画像や動画で確認できる。

## 姿勢を複数の視点から画像にする

[models/xgo_lite2/render_pose.py](../../models/xgo_lite2/render_pose.py)。
関節を指定した姿勢で、前・左・右・背面・真上・斜めの 6 視点と、それらを並べた `*_grid.png` を出力する。
脚は FR=赤、FL=緑、RR=青、RL=黄に色分けしてある。

```bash
# 全関節 0 rad
MUJOCO_GL=egl python models/xgo_lite2/render_pose.py out/ --prefix zero

# 4 脚すべての thigh を +20°
MUJOCO_GL=egl python models/xgo_lite2/render_pose.py out/ --all thigh=20 --deg --prefix thigh_p20

# 関節を名前で指定 (rad)
MUJOCO_GL=egl python models/xgo_lite2/render_pose.py out/ --set FR_thigh_joint=0.67 FR_shank_joint=0.07
```

実機とモデルで、0 点や回転方向が合っているかを確かめるときに使った。

## 学習済みの方策を動画にする

```bash
MUJOCO_GL=egl python -m mjlab.scripts.play Xgo-Lite-Velocity-Flat \
  --checkpoint-file latest --num-envs 1 --video True --video-length 500
```

動画は `logs/rsl_rl/.../videos/play/` に出る (50 fps なので 500 ステップで 10 秒)。
ディスプレイが無い環境では、録画のあとに viser (Web) ビューアが起動し続けるので、動画ができたら手動で止める。

## 動画から静止画の並びを作る

mjlab に同梱の ffmpeg を使うと、1 秒おきの静止画を 1 枚にまとめられる。

```bash
FF=$(python -c "import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())")
$FF -y -i <動画>.mp4 -vf "fps=1,scale=480:-1,tile=4x3" -frames:v 1 grid.png
```

静止画だけでは、足を交互に上げて歩いているのか、引きずっているのかは分からない。
歩き方を確認するときは動画そのものを見る。

## 方策を数値で評価する

動画だけでは歩き方が分からないので、固定のコマンドで走らせて数値を出すスクリプトを使う
([tools/eval_policy.py](../../tools/eval_policy.py))。

```bash
CUDA_VISIBLE_DEVICES=0 python tools/eval_policy.py Xgo-Lite-Velocity-Flat --checkpoint latest \
  --cmd 0.2 0 0 --num-envs 64 --seconds 10
```

コマンドと実測の速度 (前後・左右・旋回)、胴体の高さと傾き、足ごとの接地割合と着地回数、転倒した環境の数が出る。
`--cmd` の値を変えて、前進・後退・横・旋回それぞれの追従を確認する。

## クッション・柔軟体の評価と動画

固定した条件で走らせて数値や動画にするスクリプト。動画と画像は `outputs/video/`、`outputs/image/` に置く (git 管理外)。

| スクリプト | 内容 |
|---|---|
| [tools/eval_cushion.py](../../tools/eval_cushion.py) | 箱のクッション。高さ × 柔らかさ (時定数) ごとに、越えた/回り込み/転倒/未到達の割合と、床での膝つき・胴体の高さ |
| [tools/eval_cushion_flex.py](../../tools/eval_cushion_flex.py) | 柔軟体のクッション (高さ × ヤング率)。割合の数え方は同じ。発散 (NaN) は別に数える |
| [tools/render_cushion.py](../../tools/render_cushion.py) | 横から見た動画。箱・柔軟体 (`--flex`)・毛布 (`--flex --blanket`)。乱数 `--seed`。カメラ付きのタスクでは、方策に入力している画像を右上に重ねる |

3 つに共通のオプション:

- `--heading-hold`: 前方を向き続けるように旋回の指令を出す。**V2・V3 はこの指令で学習しているので、付けて評価する**
  (付けないと旋回の指令が 0 になり、向きのずれが直らない)。
- `--jitter`: 開始位置と向きを、学習時と同じ範囲でばらつかせる。付けないと、全環境が同じ位置から始まる。

「越えた」は、クッションの幅の中を通って向こう側に着いたものだけを数える。脇を通ったものは「回り込み」に分ける。

詳細は [05-soft-objects.md](05-soft-objects.md)、[07-flex-and-blanket.md](07-flex-and-blanket.md)。
複数の動画を並べるときは、同梱の ffmpeg の `xstack` で 1 本にまとめた。

```bash
$FF -y -i a.mp4 -i b.mp4 -filter_complex "[0][1]xstack=inputs=2:layout=0_0|480_0" -c:v libx264 -pix_fmt yuv420p out.mp4
```

実行の注意:

- `conda run` は出力をためこむので、`$(conda info --base)/envs/my_quadruped_warp/bin/python -u` を直接呼ぶ。
- 長い描画は `setsid nohup ... &` で切り離して起動する。
- 同じ乱数でも、GPU の計算順序の違いで結果が変わることがある。
- `--checkpoint latest` が `UnpicklingError` で失敗したことがある (原因は未調査)。そのときは `model_N.pt` を直接指定する。

## カメラ画像の確認

[tools/camera_check.py](../../tools/camera_check.py) で、前面カメラの RGB と深度を PNG に保存できる。詳細は [06-camera.md](06-camera.md)。
