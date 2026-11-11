"""collect.py로 모은 npz 시연들을 LeRobot 데이터셋(v3) 형식으로 변환한다.

실행 (lerobot 환경):
    python convert_to_lerobot.py --repo-id 내허깅페이스아이디/ur7e_libero_bowl_on_plate
업로드까지:
    python convert_to_lerobot.py --repo-id 내허깅페이스아이디/ur7e_libero_bowl_on_plate --push
"""
import argparse
import glob
import os
import shutil

import numpy as np
from lerobot.datasets.lerobot_dataset import LeRobotDataset

FPS = 10
JOINT_NAMES = ["shoulder_pan", "shoulder_lift", "elbow", "wrist_1", "wrist_2", "wrist_3", "gripper"]


def resample(ts, n_src, fps):
    """시각(ts)이 조금씩 들쭉날쭉한 프레임들에서, 정확히 1/fps초 간격이 되도록
    각 목표 시각에 가장 가까운 프레임 번호를 고른다."""
    targets = np.arange(0.0, ts[-1] + 1e-6, 1.0 / fps)
    idx = np.searchsorted(ts, targets)
    idx = np.clip(idx, 1, n_src - 1)
    left_closer = (targets - ts[idx - 1]) < (ts[idx] - targets)
    return np.where(left_closer, idx - 1, idx)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default=os.path.expanduser("~/work/datasets/bowl_on_plate_raw"))
    ap.add_argument("--repo-id", required=True, help="허깅페이스아이디/데이터셋이름")
    ap.add_argument("--root", default=None, help="저장 위치 (기본: ~/work/datasets/lerobot/데이터셋이름)")
    ap.add_argument("--push", action="store_true", help="변환 후 Hugging Face에 공개로 업로드")
    args = ap.parse_args()

    root = args.root or os.path.expanduser(f"~/work/datasets/lerobot/{args.repo_id.split('/')[-1]}")
    if os.path.exists(root):
        shutil.rmtree(root)            # 다시 변환할 때 예전 결과를 지우고 새로 만든다

    files = sorted(glob.glob(os.path.join(args.raw, "episode_*.npz")))
    first = np.load(files[0])
    h, w = first["agentview"].shape[1:3]

    # 데이터셋에 어떤 칸들이 있는지(features) 정의
    features = {
        "observation.images.agentview": {"dtype": "video", "shape": (h, w, 3),
                                         "names": ["height", "width", "channels"]},
        "observation.images.wrist": {"dtype": "video", "shape": (h, w, 3),
                                     "names": ["height", "width", "channels"]},
        "observation.state": {"dtype": "float32", "shape": (7,), "names": JOINT_NAMES},
        "action": {"dtype": "float32", "shape": (7,), "names": JOINT_NAMES},
    }
    ds = LeRobotDataset.create(repo_id=args.repo_id, fps=FPS, features=features, root=root,
                               robot_type="ur7e_robotiq_2f85", use_videos=True)

    total = 0
    for f in files:
        d = np.load(f)
        n = len(d["state"])
        if n < 2:
            print(f"건너뜀 (빈 파일): {f}")
            continue
        task = str(d["task"])
        pick = resample(d["timestamp"].astype(np.float64), n, FPS)
        # npz는 꺼낼 때마다 배열 전체를 압축 해제하므로, 시연마다 한 번만 꺼내 둔다
        agent, wrist = d["agentview"], d["wrist"]
        state, action = d["state"].astype(np.float32), d["action"].astype(np.float32)
        for i in pick:
            ds.add_frame({
                "observation.images.agentview": agent[i],
                "observation.images.wrist": wrist[i],
                "observation.state": state[i],
                "action": action[i],
                "task": task,
            })
        ds.save_episode()
        total += len(pick)
        print(f"{os.path.basename(f)}: {n}프레임 -> {len(pick)}프레임 ({FPS}fps로 맞춤)")
    ds.finalize()
    print(f"\n완료: 시연 {ds.num_episodes}개, 프레임 {total}개 -> {root}")

    if args.push:
        ds.push_to_hub(private=False)
        print(f"업로드 완료: https://huggingface.co/datasets/{args.repo_id}")


if __name__ == "__main__":
    main()
