# 03. タスクと学習

前のタスクを土台に重ねている。

| タスク ID | 内容 | 詳細 |
|---|---|---|
| `Xgo-Lite-Velocity-Flat` | 平地の速度追従 | この文書 |
| `Xgo-Lite-Velocity-Cushion` | 上に、柔らかい箱のクッションを置く | [05-soft-objects.md](05-soft-objects.md) |
| `Xgo-Lite-Velocity-Cushion-Camera` | 上に、前面カメラの画像を入力に足す | [06-camera.md](06-camera.md) |
| `Xgo-Lite-Velocity-Cushion-V2`、`…-Cushion-Camera-V2` | 最大 5 cm、環境ごとの難易度、すね・胴体の衝突あり | [05-soft-objects.md](05-soft-objects.md) |
| `Xgo-Lite-Velocity-Cushion-V3`、`…-Cushion-Camera-V3` | V2 に、床で膝をつかせない報酬と、過去 5 回分の入力を追加 | [05-soft-objects.md](05-soft-objects.md) |

## 平地タスク `Xgo-Lite-Velocity-Flat`

[xgo_lite/tasks/velocity.py](../../xgo_lite/tasks/velocity.py)。mjlab の Go1 平地タスクを元に、Lite2 向けに次を変えている。

| 項目 | 設定 |
|---|---|
| 地形 | 平地 (plane) |
| 行動 | 初期姿勢からの関節角のずれ。スケール 0.3 rad |
| シミュレーション | 刻み 0.005 s、decimation 4 (制御周期 0.02 s) |
| 速度コマンドの範囲 | 前後 -0.2〜+0.25 m/s、左右 ±0.15 m/s、旋回 ±1.0 rad/s (実機の最大 約 0.25 m/s に合わせた) |
| コマンドのカリキュラム | 最初は前後 -0.1〜+0.15 m/s、左右 ±0.05 m/s、旋回 ±0.5 rad/s。500 iteration (= env.step 12000 回) で上の範囲に広げる |
| 速度追従報酬の許容幅 | 並進 0.1、旋回 0.3 (大型ロボット用の値は広すぎるので絞った) |
| 遊脚の目標高さ | 0.03 m (`foot_clearance`、`foot_swing_height`)。元は Go1 向けの 0.1 m で、Lite2 は脚の長さ自体が約 0.1 m なので届かない |
| 外乱 | 1〜3 秒ごとに速度を押す (±0.15 m/s、旋回 ±0.3 rad/s) |
| 終了条件 | 胴体の傾きが 70° を超えたら転倒 |
| 足上げの報酬 (`air_time`) | 重み 0 (無効)。クッションのタスクでは 0.5 に上げている |
| ネットワーク | actor/critic とも隠れ層 (256, 128, 64)、PPO、学習率 1e-3 (adaptive)、24 ステップ/iteration |

カリキュラムの `step` は **env.step の回数**で、1 iteration = 24 step。以前は 2 段目を 3000 iteration 目 (学習の最後) に置いていて、
2 段目にほとんど入らなかった。いまは 500 iteration に直してある。

## 学習の実行

```bash
cd <リポジトリのルート>
CUDA_VISIBLE_DEVICES=0 python -m mjlab.scripts.train Xgo-Lite-Velocity-Flat \
  --env.scene.num-envs 8192 --agent.max-iterations 3000 --agent.logger tensorboard
```

- ログと checkpoint は `logs/rsl_rl/<experiment_name>/<日時>/` に出る (`.gitignore` で除外済み)。
  `experiment_name` は、平地が `xgo_lite_velocity_flat`、クッションが `xgo_lite_velocity_cushion`、カメラが `xgo_lite_velocity_cushion_camera`。V2・V3 は `_v2`、`_v2_camera`、`_v3`、`_v3_camera` が付く。
- 8192 並列で 3000 iteration は約 40 分。カメラ付きは 2048 並列までで、約 2 時間 (V1、1500 iteration)。カメラ付き V3 は 2500 iteration で約 3 時間 20 分。
- 動作確認だけなら `--agent.max-iterations 10` 程度で回す。
- 長く回すときは `setsid nohup ... &` で切り離して起動する (起動したセッションが終わっても止まらないようにするため)。

### 再生

```bash
python -m mjlab.scripts.play Xgo-Lite-Velocity-Flat --checkpoint-file <model_N.pt> --num-envs 1
```

ssh 環境では動画にする。[04-headless-tools.md](04-headless-tools.md) を参照。

## 平地タスクの学習結果 (3000 iteration、8192 並列)

最新の学習 (カリキュラムを直したあと) を、`tools/eval_policy.py` で 64 環境・10 秒、固定コマンドで測った。転倒は全コマンドで 0/64。

| コマンド | 実測 | 胴体の高さ | 備考 |
|---|---|---|---|
| 前進 +0.2 m/s | vx +0.215 | 0.099 m | 追従できている |
| 後退 -0.15 m/s | vx -0.063 | 0.096 m | **追従が弱い** (環境間のばらつき 0.125) |
| 左 +0.1 m/s | vy +0.078 | 0.097 m | ほぼ追従 |
| 旋回 +0.5 rad/s | wz +0.364 | 0.097 m | やや不足 |

- 足の接地割合は 0.58〜0.75、同時に接地している足は平均 2.4〜2.9 本。着地は 1 本あたり 2.4〜3.6 回/秒で、足を交互に使ってはいる。
- 最初の学習 (カリキュラムが 2 段目に入らなかったもの) も同じ条件で測った。左 vy +0.066、旋回 wz +0.393、足の接地割合など、
  vy・wz・接地の数値はほぼ同じだった (vx は記録していない)。カリキュラムの修正が効いたかは、この比較からは言えない。
- 最初の動画 (10 秒) では、横歩きしながら回っているだけに見えた。JAX 版 (旧 `rl/`) では、膝をついた歩き方で速度コマンドに追従していた。

### 考えられる課題 (未検証)

- 後退と旋回が弱い。コマンドの範囲が非対称 (後退は前進より狭い) で、訓練の頻度も少ない可能性がある。
- `air_time` が 0 で、足を交互に上げる動きへの誘導がない (クッションのタスクでは 0.5 にした)。
- 行動スケール 0.3 rad、アクチュエータの値 (kp=1.2、±0.5 Nm) が歩行に十分でない可能性がある。
- 歩き方 (足を上げているか、引きずっているか) は動画を見ないと分からない。

### 次にやること

1. 後退・旋回の追従を改善する (コマンドの範囲と頻度、報酬の重みを見直す)。
2. `air_time` などの報酬を有効にして、報酬の重みを調整し直す。
3. アクチュエータを実機のステップ応答から同定する。
4. ドメインランダマイズと遅延を入れて、実機にデプロイする。
