# 03. 速度追従タスクと学習

## タスク

`Xgo-Lite-Velocity-Flat` ([xgo_lite/tasks/velocity.py](../../xgo_lite/tasks/velocity.py))。
mjlab の Go1 平地タスクを元に、Lite2 向けに次を変えている。

| 項目 | 設定 |
|---|---|
| 地形 | 平地 (plane) |
| 行動 | 初期姿勢からの関節角のずれ。スケール 0.3 rad |
| 速度コマンドの範囲 | 前後 -0.2〜+0.25 m/s、左右 ±0.15 m/s、旋回 ±1.0 rad/s (実機の最大 約 0.25 m/s に合わせた) |
| コマンドのカリキュラム | 最初は前後 -0.1〜+0.15 m/s、旋回 ±0.5 rad/s。学習ステップが 3000 iteration × 24 = 72000 に達したら上の範囲に広げる |
| 速度追従報酬の許容幅 | 並進 0.1、旋回 0.3 (大型ロボット用の値は広すぎるので絞った) |
| 外乱 | 1〜3 秒ごとに速度を押す (±0.15 m/s、旋回 ±0.3 rad/s) |
| 終了条件 | 胴体の傾きが 70° を超えたら転倒 |
| 足上げの報酬 (`air_time`) | 重み 0 (無効) |
| ネットワーク | actor/critic とも隠れ層 (256, 128, 64)、PPO、学習率 1e-3 (adaptive)、24 ステップ/iteration |

## 学習の実行

```bash
cd <リポジトリのルート>
CUDA_VISIBLE_DEVICES=0 python -m mjlab.scripts.train Xgo-Lite-Velocity-Flat \
  --env.scene.num-envs 8192 --agent.max-iterations 3000 --agent.logger tensorboard
```

- ログと checkpoint は `logs/rsl_rl/xgo_lite_velocity_flat/<日時>/` に出る (`.gitignore` で除外済み)。
- 8192 並列で 3000 iteration は約 40 分。
- 動作確認だけなら `--agent.max-iterations 10` 程度で回す。

### 再生

```bash
python -m mjlab.scripts.play Xgo-Lite-Velocity-Flat --checkpoint-file latest --num-envs 1
```

ssh 環境では動画にする。[04-headless-tools.md](04-headless-tools.md) を参照。

## 最初の学習結果 (8192 並列、3000 iteration)

| 指標 | 値 |
|---|---|
| エピソード長 | 1000 / 1000 (転倒なし) |
| 並進速度の誤差 (`error_vel_xy`) | 0.064 m/s |
| 旋回速度の誤差 (`error_vel_yaw`) | 0.27 rad/s |
| カリキュラムの前後速度の上限 | 0.154 m/s (2 段目にはほぼ入っていない) |

動画 (10 秒) では、**4 脚で安定して立ち、横歩きしながら回っている**だけで、速度コマンドにはうまく追従できていなかった。
同じロボットを JAX 版で学習したときは、膝歩きで速度コマンドに追従できていた。

### 考えられる原因 (未検証)

- `air_time` の報酬が 0 で、足を交互に上げる動きへの誘導がない。
- 報酬の重みやカリキュラムが、Go1 向けの設定のままで合っていない可能性がある。
- 行動スケール 0.3 rad や、アクチュエータの値 (kp=1.2、±0.5 Nm) が歩行に十分でない可能性がある。
- 学習が足りない (3000 iteration は最初の目安)。カリキュラムの 2 段目はほとんど使われていない。

### 次にやること

1. 足の接地パターンや速度の追従を数値で見られる指標を入れる。
2. `air_time` などの報酬を有効にして、報酬の重みを調整し直す。
3. 長く学習する。カリキュラムの切り替えのタイミングも見直す。
4. アクチュエータを実機のステップ応答から同定する。
5. ドメインランダマイズと遅延を入れて、実機にデプロイする。
