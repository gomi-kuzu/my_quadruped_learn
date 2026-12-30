# mjlab (MuJoCo Warp) 版の学習環境

XGO-Lite2 の強化学習と Sim2Real のために、旧 JAX/Brax 版 (`rl/`, [../setup.md](../setup.md)) から
**mjlab + MuJoCo Warp + RSL-RL (PyTorch)** に移行した記録。

| 項目 | 内容 |
|---|---|
| [01-environment.md](01-environment.md) | conda 環境の作り方、バージョン固定の理由、GPU の使い方、ハマりどころ |
| [02-model.md](02-model.md) | Lite3 のモデルを Lite2 に合わせた修正 (リミット・軸・質量・足先・初期姿勢) |
| [03-task-and-training.md](03-task-and-training.md) | 速度追従タスクの設定、学習の実行方法、最初の学習結果 |
| [04-headless-tools.md](04-headless-tools.md) | ssh 環境で姿勢や動画を確認する方法 |
| [05-soft-objects.md](05-soft-objects.md) | クッションなど柔らかい足場の扱い (実現性の確認と学習での使い方) |
| [06-camera.md](06-camera.md) | 前面カメラの画像を方策の入力に使う (実機のカメラ仕様、シミュレータの設定、負荷) |

## 現在の状態 (2026-12-30 時点)

- 環境構築: 完了。4096〜8192 並列で学習が回る。
- モデル: Lite2 実機の関節リミット・回転方向・総質量 (600 g)・基本立位を反映済み。
- 学習: 3000 iteration で転倒しない方策までは得られたが、動画では**横歩きで回っている**だけで、
  速度コマンドへの追従は不十分。JAX 版では膝歩きで追従できていたので、報酬や設定を調整する余地がある。
- 未着手: アクチュエータの実機同定、ドメインランダマイズ、実機へのデプロイ。
