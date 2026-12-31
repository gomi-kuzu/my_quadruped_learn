# 01. 環境構築

## 構成

| 項目 | 値 |
|---|---|
| conda 環境名 | `my_quadruped_warp` (Python 3.12) |
| 学習フレームワーク | mjlab 1.6.0 (GitHub main の commit `ee7df03` 固定) |
| 物理エンジン | MuJoCo 4.2.0 / mujoco-warp 4.2.0 / warp-lang 1.20.1 |
| 学習 | PyTorch 2.16 (CUDA 13), rsl-rl-lib 5.5.2 |
| PC | RTX 4060 Ti (8 GB, cuda:0) + RTX 3060 (12 GB, cuda:1)、ドライバ 580 |

旧環境 `my_quadruped` (JAX 0.7 / Brax / playground 0.2.0) は、旧 `rl/` を動かす用にそのまま残してある。
依存が混ざると壊れやすいので、新旧は別の環境に分けている。

## 手順

```bash
conda create -n my_quadruped_warp python=3.12
conda activate my_quadruped_warp
cd <リポジトリのルート>
pip install -r requirements.txt     # mjlab 本体と依存 (commit 固定)
pip install -e . --no-deps          # xgo_lite パッケージ (タスクの登録に必要)
```

- [requirements.txt](../../requirements.txt): 直接入れるもの (mjlab の commit 固定と CUDA 用の index)。
- [requirements-lock.txt](../../requirements-lock.txt): 動作確認した全パッケージのバージョン一覧 (`pip freeze`)。
  再現できないときの照合用で、通常は使わない。
- `nvcc` (CUDA Toolkit) は不要。torch と warp は pip で入る CUDA ランタイムで動く。

### 動作確認

```bash
python -c "import mujoco, warp, torch; print(mujoco.__version__, warp.__version__, torch.cuda.is_available())"
python -m mjlab.scripts.list_envs      # Xgo-Lite-Velocity-Flat が出れば登録されている
```

## なぜ mjlab を GitHub main から入れるのか

PyPI の最新版 mjlab 1.6.2 は `mujoco~=3.11` に固定されていて、MuJoCo 4.x を使えない。
GitHub の main は `mujoco-warp~=4.2` / `torch>=2.14` を要求するので、こちらを使う。
main は更新で挙動が変わることがあるため、**commit を固定**している。更新するときは次の順で行う。

1. `requirements.txt` の commit を新しいものに変える。
2. 新しい環境で入れ直し、`Xgo-Lite-Velocity-Flat` の短い学習 (数十 iteration) が回ることを確認する。
3. 問題なければ `requirements-lock.txt` も作り直す。

## タスクの登録方法

[pyproject.toml](../../pyproject.toml) の entry point (`mjlab.tasks`) に `xgo_lite.tasks` を登録してある。
mjlab は起動時に entry point を読み込むので、`python -m mjlab.scripts.train Xgo-Lite-Velocity-Flat` のように
mjlab 標準のスクリプトからそのまま呼べる。`pip install -e .` を忘れるとタスクが見つからない。

## GPU の使い方

- 種類の違う GPU を同時に使うとトラブルになりやすいので、`CUDA_VISIBLE_DEVICES` で **1 枚に固定**する。
- 並列数と速度 (4060 Ti、1 iteration = 24 ステップ × 並列数):

| 並列数 | 1 iteration [s] | 処理量 [サンプル/秒] |
|---|---|---|
| 4096 | 0.51 | 約 19 万 |
| 8192 | 0.86 | 約 23 万 |
| 16384 | 1.60 | 約 25 万 |
| 32768 | 3.10 | 約 25 万 |

- 4096 並列の VRAM は約 0.6 GB (起動前の使用分を除く)。VRAM は足りているが、処理量は 8192 でほぼ頭打ちになる。
  そのため普段は **8192 並列**を使う。3000 iteration で約 40 分。
- 4060 Ti (0.51 s) のほうが 3060 (0.67 s、4096 並列) より速い。

## ハマりどころ

| 症状 | 原因と対処 |
|---|---|
| `XmlPositionActuatorCfg` が import できない | この版の mjlab では削除済み。`BuiltinPositionActuatorCfg` で kp/kv/トルク上限を指定し、MJCF 側のアクチュエータは `spec_fn` で消す ([02-model.md](02-model.md)) |
| `python -I` で自作パッケージが import できない | `-I` はカレントディレクトリを検索パスに入れない。`pip install -e .` 済みなら `-I` なしで通常どおり動く |
| `conda run` で標準入力 (heredoc) が渡らず出力が空になる | スクリプトをファイルに書いて実行し、出力はファイルにリダイレクトして読む |
| 学習ログに `linesearch iterations limit reached` / `solver iterations limit reached` が大量に出る | 序盤で方策が不安定なときの警告。学習が進めば減る。学習自体には影響しない |
| `Entity 'robot' has non-default <option> fields (integrator)` | MJCF の `integrator=RK4` は mjlab に引き継がれず、mjlab 側の設定が使われる。無視してよい |
| `play --video True` が動画を書き出したあともプロセスが終わらない | ディスプレイが無い環境では、動画の録画のあとに viser (Web) ビューアが起動し続けるため。動画 (指定した長さ) は書き出されているので、プロセスを手動で止めてよい |
| ssh でビューアが開けない | [04-headless-tools.md](04-headless-tools.md) の方法で画像・動画にして確認する |
| 長い学習を `nohup ... &` で起動すると、起動用のシェルの終了通知が「学習完了」に見える | 学習そのもののプロセス ID を待つか、ログの `Learning iteration N/M` で進捗を見る |
| 評価や描画を走らせたまま作業セッションが終わると、プロセスもログも失われた (ログが 0 バイトのまま) | `setsid nohup ... > log 2>&1 < /dev/null &` で切り離して起動する。出力が遅れて見えるときは `python -u` を付ける |
| リモートデスクトップを切断したら作業が止まるか | 試した範囲では、切断しても Claude Code のセッションは生きていた (1 回だけの確認) |
| 柔軟体 (flex) を入れると CUDA エラーや発散が出る | [07-flex-and-blanket.md](07-flex-and-blanket.md) の制約を参照 (Euler・刻み 0.001 s、`foot_height_scan` を外す、など) |
