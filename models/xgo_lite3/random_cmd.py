"""適当な指令を入力して挙動を確認するビューア.

使い方:
    python models/xgo_lite3/random_cmd.py [sine|random|zero]
"""
import sys
import time
from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np

XML = Path(__file__).resolve().parent / "xmls" / "scene_xgo_lite3.xml"


def main() -> None:
    mode = sys.argv[1] if len(sys.argv) > 1 else "sine"
    model = mujoco.MjModel.from_xml_path(str(XML))
    data = mujoco.MjData(model)
    rng = np.random.default_rng(0)

    lo, hi = model.actuator_ctrlrange[:, 0], model.actuator_ctrlrange[:, 1]
    # 関節可動域内に収める
    jid = model.actuator_trnid[:, 0]
    jlo, jhi = model.jnt_range[jid, 0], model.jnt_range[jid, 1]
    lo, hi = np.maximum(lo, jlo), np.minimum(hi, jhi)
    mid, amp = (lo + hi) / 2, (hi - lo) / 2

    phase = rng.uniform(0, 2 * np.pi, model.nu)
    freq = rng.uniform(0.5, 2.0, model.nu)  # Hz
    target = mid.copy()
    next_resample = 0.0

    names = [model.actuator(i).name for i in range(model.nu)]
    print("actuators:", names)

    with mujoco.viewer.launch_passive(model, data) as v:
        while v.is_running():
            t0 = time.time()
            if mode == "sine":
                data.ctrl[:] = mid + 0.4 * amp * np.sin(2 * np.pi * freq * data.time + phase)
            elif mode == "random":
                if data.time >= next_resample:
                    target = rng.uniform(lo, hi) * 0.5 + mid * 0.5
                    next_resample = data.time + 1.0
                data.ctrl[:] = target
            else:
                data.ctrl[:] = mid
            mujoco.mj_step(model, data)
            v.sync()
            dt = model.opt.timestep - (time.time() - t0)
            if dt > 0:
                time.sleep(dt)


if __name__ == "__main__":
    main()
