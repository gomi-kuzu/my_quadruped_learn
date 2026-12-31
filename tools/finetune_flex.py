"""箱のクッションで学習した checkpoint から、柔軟体 (flex) のクッションで追加学習する。

    CUDA_VISIBLE_DEVICES=1 MUJOCO_GL=egl python -u tools/finetune_flex.py Xgo-Lite-Velocity-Cushion-Camera-V2-Flex \\
        --checkpoint <箱で学習した model.pt> --num-envs 1024 --iterations 300

元の checkpoint の iteration の続きから数えて保存する (800 から 300 回なら model_1100.pt まで)。
"""
import argparse
from datetime import datetime
from pathlib import Path

import xgo_lite.tasks  # noqa: F401
from mjlab.scripts.train import TrainConfig, run_train


def main() -> None:
  ap = argparse.ArgumentParser()
  ap.add_argument("task")
  ap.add_argument("--checkpoint", required=True)
  ap.add_argument("--num-envs", type=int, default=1024)
  ap.add_argument("--iterations", type=int, default=300)
  args = ap.parse_args()
  cfg = TrainConfig.from_task(args.task)
  cfg.env.scene.num_envs = args.num_envs
  cfg.agent.max_iterations = args.iterations
  cfg.agent.logger = "tensorboard"
  ckpt = Path(args.checkpoint).resolve(strict=True)
  log_dir = (Path(cfg.log_root) / cfg.agent.experiment_name / datetime.now().strftime("%Y-%m-%d_%H-%M-%S")).resolve()
  run_train(args.task, cfg, log_dir, ckpt)


if __name__ == "__main__":
  main()
