> **旧版 (JAX / Brax / MuJoCo Playground) の記録。** 現行の環境は mjlab + MuJoCo Warp で、[mjlab/README.md](mjlab/README.md) を参照。
> 旧版のコード (`rl/`) と conda 環境 `my_quadruped` は、そのまま残してある。

# 強化学習の学習・実行 Tips (xgo_lite2 / MuJoCo Playground)

環境構築は [setup.md](./setup.md) を参照。ここでは学習・再生 (`rl/train.py` /
`rl/play.py`) の実行方法と、動作確認で分かったことをまとめる。

## ファイル構成

- [rl/xgo_lite2_env.py](../rl/xgo_lite2_env.py): Playground 形式のジョイスティック環境 (独自実装)
- [rl/train.py](../rl/train.py): Brax PPO で学習し `rl/checkpoints/params.pkl` に保存
- [rl/play.py](../rl/play.py): 学習済みパラメータ (または `--random`) を MuJoCo ビューアで再生

## 実行コマンド

```bash
conda activate my_quadruped
cd rl

# 複数GPU環境では学習に使うGPUを1枚に固定する (setup.md 参照)
CUDA_VISIBLE_DEVICES=0 python train.py --timesteps 20000000 --envs 4096

# 学習前のランダム行動を確認する場合
python play.py --random

# 学習後、前進指令 (vx=0.3, vy=0, yaw=0) で再生
python play.py --cmd 0.3 0 0
```

`--timesteps` は小さすぎると (例: 200) `num_envs × unroll_length` に満たず
実質的な学習にならない。動作確認レベルでも 100万ステップ程度は指定する。

## 動作確認結果

- `--timesteps 20000000 --envs 4096` で学習が完了し、`rl/checkpoints/params.pkl` が生成されることを確認。
- `play.py` で学習後ポリシーを再生し、前進指令に対して歩行動作が出ることを確認。

## 既知の課題: 膝をついた伏せ姿勢で歩く

学習は成功するが、**足先ではなく膝 (shank) をついた低い姿勢で歩く**挙動になっている。
想定される原因:

1. **`FOOT_POS` (接地点) の精度不足**
   [rl/xgo_lite2_env.py](../rl/xgo_lite2_env.py) 内の `FOOT_POS = (0.0055, 0.0, -0.026)` は
   shank メッシュの頂点から機械的に拾った概算値であり、実際の脚配置・爪の形状と
   ずれている可能性がある。CAD上の足先座標で再調整するか、実機の脚接地点に合わせて
   微調整が必要。

2. **初期高さ `init_height_margin` が低すぎる**
   初期姿勢の計算 (`_build_model` 内、`z0 = -foot_z.min() + FOOT_RADIUS + init_height_margin`)
   の余裕(マージン)が小さいため、学習初期から脚が深く曲がった姿勢からスタートしやすい。
   `init_height_margin` を大きくして、より高い初期姿勢から学習させると改善する可能性がある。

3. **報酬設計 (`reward_scales`) のバランス**
   `orientation` (姿勢の水平度) や `joint_pose` (初期関節角への回帰) の重みが相対的に弱く、
   膝立ちでも `tracking_lin_vel` 等の報酬を稼げてしまっている可能性がある。
   `feet_air_time` の閾値 (`0.1`) や `orientation` の重み (`-2.0`) を強める、
   または膝 (shank) が接地すると負の報酬を与える項を追加することが改善案として考えられる。

4. **関節可動域・トルク上限 (`forcerange="-0.5 0.5"`) の制約**
   xgo_lite2.xml の `position` アクチュエータは `forcerange="-0.5 0.5"` と小さめに
   設定されている。脚を伸ばして体重を支えるのに必要なトルクが不足し、
   結果的に膝で支える姿勢に逃げている可能性がある。

## 次に試すべきこと (未実施)

- [ ] 足先の接地点 (`FOOT_POS`) をCADまたは実機計測で正確に合わせる
- [ ] `init_height_margin` を上げて、立った状態から学習を開始する
- [ ] 膝 (shank本体) が接地した場合にペナルティを与える報酬項を追加する
- [ ] `forcerange` を緩めて脚が体重を支えられるか検証する
- [ ] `--timesteps` をさらに伸ばして収束するか確認する
