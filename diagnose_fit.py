"""학습이 제대로 됐는지 '시뮬 없이' 확인하는 진단 스크립트.

학습 데이터의 장면을 그대로 모델에 보여주고, 모델이 예측한 행동 묶음이
실제 시연(GELLO로 한 행동)과 얼마나 비슷한지 잰다.
  - 모델 오차  : 모델이 예측한 앞으로 2초 행동  vs  실제 시연 행동
  - 가만히 오차: '지금 자세에서 안 움직인다'고 쳤을 때  vs  실제 시연 행동
모델 오차가 가만히 오차보다 확실히 작아야 모델이 뭔가를 배운 것이다.

실행 (lerobot 환경):
    python diagnose_fit.py --policy ~/work/models/smolvla_bowl
"""
import argparse

import numpy as np
import torch
from lerobot.configs.policies import PreTrainedConfig
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.factory import get_policy_class, make_pre_post_processors

JOINTS = ["pan", "lift", "elbow", "w1", "w2", "w3"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", required=True)
    ap.add_argument("--dataset", default="yoonseo618/ur7e_libero_bowl_on_plate")
    ap.add_argument("--root", default=None)
    ap.add_argument("--episodes", type=int, nargs="*", default=[0, 1])
    ap.add_argument("--horizon", type=int, default=20, help="예측 묶음 중 앞에서 몇 스텝을 비교할지 (20 = 2초)")
    args = ap.parse_args()
    torch.manual_seed(0)
    H = args.horizon

    cfg = PreTrainedConfig.from_pretrained(args.policy)
    cfg.device = "cpu"
    policy = get_policy_class(cfg.type).from_pretrained(args.policy, config=cfg).eval()
    pre, post = make_pre_post_processors(policy.config, pretrained_path=args.policy,
                                         preprocessor_overrides={"device_processor": {"device": "cpu"}})
    print(f"모델 종류: {cfg.type}")

    ds = LeRobotDataset(args.dataset, root=args.root)
    hf = ds.hf_dataset
    ep_idx = np.array(hf["episode_index"])
    actions = np.stack([np.asarray(a, dtype=np.float32) for a in hf["action"]])
    states = np.stack([np.asarray(s, dtype=np.float32) for s in hf["observation.state"]])

    m_all, z_all = [], []
    for ep in args.episodes:
        idxs = np.where(ep_idx == ep)[0]
        start, end = int(idxs[0]), int(idxs[-1])
        for t in range(start, end - H, max(1, (end - start) // 6)):    # 시연 하나에서 6곳 정도
            item = ds[t]                                                  # 그 장면의 카메라 사진들
            obs = {k: v for k, v in item.items() if k.startswith("observation.")}
            obs["task"] = item["task"]
            policy.reset()
            with torch.inference_mode():
                chunk = post(policy.predict_action_chunk(pre(obs)))
            chunk = chunk.reshape(-1, chunk.shape[-1])[:H].float().cpu().numpy()   # (H, 7)
            truth = actions[t:t + H]                                              # (H, 7)
            hold = np.repeat(states[t][None], H, axis=0)
            m_err, z_err = np.abs(chunk - truth).mean(0), np.abs(hold - truth).mean(0)
            m_all.append(m_err)
            z_all.append(z_err)
            print(f"시연 {ep} {t - start:4d}번째 장면 | 관절 오차: 모델 {np.degrees(m_err[:6].mean()):5.1f}도, "
                  f"가만히 {np.degrees(z_err[:6].mean()):5.1f}도 | 그리퍼 오차: 모델 {m_err[6]:.2f}, 가만히 {z_err[6]:.2f}")

    m, z = np.mean(m_all, 0), np.mean(z_all, 0)
    print("\n관절별 평균 오차 (도)  " + "  ".join(f"{j:>5s}" for j in JOINTS))
    print("  모델                 " + "  ".join(f"{np.degrees(x):5.1f}" for x in m[:6]))
    print("  가만히               " + "  ".join(f"{np.degrees(x):5.1f}" for x in z[:6]))
    print(f"그리퍼 (0~1)           모델 {m[6]:.2f} / 가만히 {z[6]:.2f}")
    print(f"\n모델 오차 / 가만히 오차 = {m[:6].mean() / max(z[:6].mean(), 1e-9):.2f}   (1보다 많이 작을수록 잘 배운 것)")


if __name__ == "__main__":
    main()
