"""LIBERO 공식 시작 상태 50개에서 '물체 위치'만 뽑아 우리 UR7e 씬에서 쓸 수 있게 저장한다."""
import argparse
import os

import numpy as np
import torch
from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv

# 우리 씬에도 똑같은 이름으로 있는 물체 관절들
OBJECT_JOINTS = [
    "akita_black_bowl_1_joint0", "cream_cheese_1_joint0", "wine_bottle_1_joint0", "plate_1_joint0",
    "wooden_cabinet_1_top_level", "wooden_cabinet_1_middle_level", "wooden_cabinet_1_bottom_level",
    "flat_stove_1_button",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", default="put the bowl on the plate")
    args = ap.parse_args()

    suite = benchmark.get_benchmark_dict()["libero_goal"]()
    task_id = next(i for i in range(suite.n_tasks) if suite.get_task(i).language == args.task)
    task = suite.get_task(task_id)
    bddl = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
    init_path = os.path.join(get_libero_path("init_states"), task.problem_folder, task.init_states_file)
    try:
        states = torch.load(init_path, weights_only=False)
    except TypeError:
        states = torch.load(init_path)

    env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=64, camera_widths=64)
    env.seed(0)
    env.reset()
    sim = env.env.sim

    rows = []
    for i, s in enumerate(states):
        env.set_init_state(s)
        for _ in range(10):                      # LIBERO 평가 때처럼 몇 스텝 돌려 물체를 자리 잡게
            env.step([0.0] * 6 + [-1.0])
        row = []
        for name in OBJECT_JOINTS:
            adr = sim.model.get_joint_qpos_addr(name)
            row.extend(np.atleast_1d(sim.data.qpos[adr[0]:adr[1]] if isinstance(adr, tuple)
                                     else sim.data.qpos[adr]).tolist())
        rows.append(row)
    env.close()

    out = f"init_states_{args.task.replace(' ', '_')}.npz"
    np.savez(out, joint_names=np.array(OBJECT_JOINTS), qpos=np.array(rows), task=args.task)
    print(f"저장: {out}  (시작 상태 {len(rows)}개, 각 {len(rows[0])}개 값)")


if __name__ == "__main__":
    main()
