> **旧版 (JAX / Brax / MuJoCo Playground) の記録。** 現行の環境は mjlab + MuJoCo Warp で、[mjlab/README.md](mjlab/README.md) を参照。
> 旧版のコード (`rl/`) と conda 環境 `my_quadruped` は、そのまま残してある。

# 強化学習環境構築メモ (xgo_lite2 / MuJoCo Playground)

xgo_lite2 を MuJoCo Playground (JAX/Brax 版) で強化学習するための環境構築手順と、
ハマりどころをまとめる。使用コードは [mjlab](../xgo_lite/robot.py) ではなく、
自前実装 ([rl/xgo_lite2_env.py](../rl/xgo_lite2_env.py)) を使用している。

## 対象環境

- conda 環境: `my_quadruped`
- GPU: RTX 4060 Ti (CUDA:0) + RTX 3060 (CUDA:1) の2枚構成
- Python 3.12

## インストール手順

```bash
conda activate my_quadruped

# JAX は 0.8 未満に固定する (理由は後述)
pip install "jax[cuda12]<0.8" "jaxlib<0.8"

# Brax / 補助ライブラリ
pip install brax ml_collections

# flax は jax<0.8 と互換性のある版にする
pip install "flax<0.12"

# MuJoCo Playground は PyPI の `mujoco_playground` ではなく GitHub から、
# かつ v0.2.0 タグを指定する (理由は後述)
pip install "git+https://github.com/google-deepmind/mujoco_playground.git@v0.2.0"
```

インストール後は `pip check` で依存関係の矛盾がないことを確認する。

```bash
pip check   # "No broken requirements found." になればOK
```

## ハマりどころ

### 1. PyPI の `playground` は別物

```bash
pip install playground   # これは NG
```

PyPI 上の `playground` パッケージは DeepMind の MuJoCo Playground ではなく、
全く別の API 構成 (`reaf-sim` ベース、PyTorch 前提) を持つ別プロジェクトである。
`from mujoco_playground._src import mjx_env` が `ImportError` になる場合はこれが原因。
必ず GitHub から `git+https://github.com/google-deepmind/mujoco_playground.git` で入れる。

### 2. GitHub `main` (= v1.0.1 系) は JAX/Brax 版ではない

GitHub の `main` ブランチも v1.0.0 以降は全面刷新されており、学習フレームワークが
JAX/Brax から **PyTorch + `rsl_rl` + `reaf-sim`** に置き換わっている。
`mjx_env.MjxEnv` のような旧 API はもう存在せず、同梱の四足歩行 env (go1 等) も無い。

JAX/Brax ベースで、Go1 等の `joystick.py` を参考にしたい場合は、タグ `v0.2.0` を指定する。

```bash
pip install "git+https://github.com/google-deepmind/mujoco_playground.git@v0.2.0"
```

### 3. 複数GPU構成での `pmap` エラー

```
INVALID_ARGUMENT: executable is built for device CUDA:0 ... cannot run it on device CUDA:1
```

異種GPUが複数ある環境では、Brax PPO の `pmap` が複数デバイスを使おうとして
コンパイル済み実行ファイルの不整合を起こす。学習に使う GPU を1枚に固定する。

```bash
CUDA_VISIBLE_DEVICES=0 python train.py ...
```

### 4. `jax.device_put_replicated` の `AttributeError`

```
AttributeError: jax.device_put_replicated is deprecated; use jax.device_put instead.
```

最新の JAX (0.12.x) では `jax.device_put_replicated` が削除されており、
brax 0.14.2 の PPO 実装 (`pmap` 前提) と非互換になる。
`jax[cuda12]<0.8` まで下げることで解消する。

### 5. jax を下げると flax と衝突する

jax を 0.7.2 まで下げると、新しい `flax` (0.12.x, `jax>=0.11.1` を要求) と衝突する。
`flax<0.12` (0.11.2 で動作確認済み) を入れ直す。

## 動作確認コマンド

```bash
cd rl
conda run -n my_quadruped python -c "
import jax
from xgo_lite2_env import XgoLite2Joystick
e = XgoLite2Joystick()
s = jax.jit(e.reset)(jax.random.PRNGKey(0))
print(s.obs['state'].shape, s.data.qpos[:3])
"
```

`(40,) [0. 0. 0.0934]` のように observation の shape と初期姿勢が出れば環境構築は成功。

## 確定した依存バージョン一覧

| パッケージ | バージョン |
|---|---|
| jax / jaxlib | <0.8 (動作確認: 0.7.2) |
| jax-cuda12-plugin / jax-cuda12-pjrt | 0.7.2 |
| flax | <0.12 (動作確認: 0.11.2) |
| brax | 0.14.2 |
| mujoco_playground | v0.2.0 (GitHubタグ) |
| mujoco / mujoco-mjx | 4.0.1 |
