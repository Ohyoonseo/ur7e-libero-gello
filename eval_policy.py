"""학습된 정책(ACT 또는 SmolVLA)이 시뮬 속 UR7e를 조종하게 해서 성공률을 재는 스크립트.
eval_act.py 에서 바뀐 점:
  - 모델 종류를 config.json 에서 읽어서 ACT / SmolVLA 둘 다 불러옴
  - --task 로 명령 문장을 바꿀 수 있음 (프롬프트 실험용, ACT 는 무시함)
  - --out 으로 결과를 csv 파일에 한 줄씩 남김
  - --seed 로 모델 안의 무작위성을 고정 (SmolVLA 는 행동을 만들 때 무작위 노이즈를 씀)

실행 (lerobot 환경, libero_scripts 폴더에서):
    python eval_policy.py --policy ~/work/models/smolvla_bowl --no-viewer --out results.csv --name smolvla_base
"""
import argparse
import csv
import os
import time

import mujoco
import mujoco.viewer
import numpy as np
import torch
from lerobot.configs.policies import PreTrainedConfig
from lerobot.policies.factory import get_policy_class, make_pre_post_processors

TASK = "put the bowl on the plate"
FPS = 10
IMG = 256
CAMERAS = {"observation.images.agentview": "agentview",
           "observation.images.wrist": "ur7e/robotiq_2f85/wrist_cam"}
PREFIX = "ur7e/"
ARM_JOINTS = ["shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint",
              "wrist_1_joint", "wrist_2_joint", "wrist_3_joint"]
ARM_ACTS = ["shoulder_pan", "shoulder_lift", "elbow", "wrist_1", "wrist_2", "wrist_3"]
GRIP_ACT = PREFIX + "robotiq_2f85/fingers_actuator"
GRIP_JOINT = PREFIX + "robotiq_2f85/right_driver_joint"
BOWL, PLATE = "akita_black_bowl_1_main", "plate_1_main"
START_POSE_DEG = [-180, -90, 90, -90, -90, 0]


def is_success(model, data, bowl_id, plate_id):
    bowl, plate = data.xpos[bowl_id], data.xpos[plate_id]
    if bowl[2] < plate[2] or np.linalg.norm(bowl[:2] - plate[:2]) >= 0.03:
        return False
    for c in data.contact[:data.ncon]:
        roots = {model.body_rootid[model.geom_bodyid[c.geom1]], model.body_rootid[model.geom_bodyid[c.geom2]]}
        if roots == {bowl_id, plate_id}:
            return True
    return False

SIDE_OFFSET = (0.0, 0.6, 0.35)      # rerender_side.py 와 똑같은 옆 카메라 위치 (접시 기준)


def build_with_side_cam(scene, init):
    """rerender_side.py 와 똑같은 방법으로 옆 카메라(side_cam)를 붙인 모델을 만든다."""
    m0 = mujoco.MjModel.from_xml_path(scene)
    d0 = mujoco.MjData(m0)
    mujoco.mj_resetDataKeyframe(m0, d0, m0.key("home").id)
    k = 0
    for n in init["joint_names"]:
        j = m0.joint(n).id
        size = 7 if m0.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE else 1
        adr = m0.joint(n).qposadr[0]
        d0.qpos[adr:adr + size] = init["qpos"][0][k:k + size]
        k += size
    mujoco.mj_forward(m0, d0)
    plate = d0.xpos[m0.body(PLATE).id]
    spec = mujoco.MjSpec.from_file(scene)
    spec.worldbody.add_camera(name="side_cam",
                              pos=[plate[0] + SIDE_OFFSET[0], plate[1] + SIDE_OFFSET[1], plate[2] + SIDE_OFFSET[2]],
                              mode=mujoco.mjtCamLight.mjCAMLIGHT_TARGETBODY, targetbody=PLATE)
    return spec.compile()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", required=True, help="pretrained_model 폴더")
    ap.add_argument("--scene", default="libero_goal_ur7e/scene.xml")
    ap.add_argument("--init-states", default="init_states_put_the_bowl_on_the_plate.npz")
    ap.add_argument("--episodes", type=int, nargs="*", default=None)
    ap.add_argument("--max-seconds", type=float, default=60.0)
    ap.add_argument("--task", default=TASK, help="모델에게 줄 명령 문장")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--side-cam", action="store_true", help="옆 카메라를 추가해서 3대로 평가 (실험 A 모델용)")
    ap.add_argument("--n-action-steps", type=int, default=None,
                    help="예측한 행동 묶음 중 몇 스텝만 실행하고 다시 예측할지 (작을수록 자주 다시 봄)")
    ap.add_argument("--no-viewer", action="store_true")
    ap.add_argument("--out", default=None, help="결과를 덧붙일 csv 파일")
    ap.add_argument("--name", default="", help="csv 에 남길 실험 이름")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    torch.manual_seed(args.seed)

    # ---------------------------------------------------------------- 모델 불러오기 (종류 자동 판별)
    cfg = PreTrainedConfig.from_pretrained(args.policy)
    cfg.device = args.device
    policy = get_policy_class(cfg.type).from_pretrained(args.policy, config=cfg)
    policy.to(args.device).eval()
    if args.n_action_steps:
        policy.config.n_action_steps = args.n_action_steps
    preprocess, postprocess = make_pre_post_processors(
        policy.config, pretrained_path=args.policy,
        preprocessor_overrides={"device_processor": {"device": args.device}})
    print(f"모델 종류: {cfg.type} / 장치: {args.device} / 명령: '{args.task}' / "
          f"묶음 실행 스텝: {policy.config.n_action_steps}")

    # ---------------------------------------------------------------- 씬 준비
    if args.side_cam:
        model = build_with_side_cam(args.scene, np.load(args.init_states))
        CAMERAS["observation.images.side"] = "side_cam"
    else:
        model = mujoco.MjModel.from_xml_path(args.scene)
    data = mujoco.MjData(model)
    home_key = model.key("home").id
    qadr = [model.joint(PREFIX + j).qposadr[0] for j in ARM_JOINTS]
    acts = [model.actuator(PREFIX + a).id for a in ARM_ACTS]
    grip_act = model.actuator(GRIP_ACT).id
    grip_qadr = model.joint(GRIP_JOINT).qposadr[0]
    bowl_id, plate_id = model.body(BOWL).id, model.body(PLATE).id
    renderer = mujoco.Renderer(model, IMG, IMG)
    start = np.radians(START_POSE_DEG)

    init = np.load(args.init_states)
    obj = [(model.joint(n).qposadr[0],
            7 if model.jnt_type[model.joint(n).id] == mujoco.mjtJoint.mjJNT_FREE else 1)
           for n in init["joint_names"]]
    episodes = args.episodes if args.episodes is not None else list(range(len(init["qpos"])))

    viewer = None
    if not args.no_viewer:
        viewer = mujoco.viewer.launch_passive(model, data)
        viewer.cam.lookat[:] = [-0.35, 0.0, 1.0]
        viewer.cam.distance = 1.6
        viewer.cam.azimuth = 0.0
        viewer.cam.elevation = -25.0

    substeps = int(round(1.0 / FPS / model.opt.timestep))
    results = []
    for ep in episodes:
        mujoco.mj_resetDataKeyframe(model, data, home_key)
        k = 0
        for adr, n in obj:
            data.qpos[adr:adr + n] = init["qpos"][ep][k:k + n]
            k += n
        data.qpos[qadr] = start
        data.ctrl[acts] = start
        data.ctrl[grip_act] = 0.0
        data.qvel[:] = 0
        mujoco.mj_forward(model, data)
        for _ in range(100):
            mujoco.mj_step(model, data)
        policy.reset()

        ok, t0 = False, time.time()
        for step in range(int(args.max_seconds * FPS)):
            obs = {"task": args.task}
            for key, cam in CAMERAS.items():
                renderer.update_scene(data, camera=cam)
                img = renderer.render()
                obs[key] = torch.from_numpy(img.copy()).permute(2, 0, 1).float() / 255.0
            state = np.append(data.qpos[qadr], data.qpos[grip_qadr] / 0.8)
            obs["observation.state"] = torch.from_numpy(state).float()

            with torch.inference_mode():
                action = postprocess(policy.select_action(preprocess(obs)))
            action = action.squeeze(0).float().cpu().numpy()

            data.ctrl[acts] = action[:6]
            data.ctrl[grip_act] = float(np.clip(action[6], 0.0, 1.0)) * 255.0
            for _ in range(substeps):
                mujoco.mj_step(model, data)
            if viewer is not None:
                if not viewer.is_running():
                    return
                viewer.sync()
                wait = (step + 1) / FPS - (time.time() - t0)
                if wait > 0:
                    time.sleep(wait)

            if is_success(model, data, bowl_id, plate_id):
                ok = True
                break
        results.append(ok)
        print(f"시작 상태 {ep:2d}: {'성공 ✅' if ok else '실패 ❌'}  (시뮬 {(step + 1) / FPS:.1f}초, "
              f"실제 {time.time() - t0:.0f}초) | 지금까지 {sum(results)}/{len(results)}")

        if args.out:
            new = not os.path.exists(args.out)
            with open(args.out, "a", newline="") as f:
                w = csv.writer(f)
                if new:
                    w.writerow(["name", "init_states", "task", "episode", "success", "sim_seconds"])
                w.writerow([args.name, os.path.basename(args.init_states), args.task, ep, int(ok),
                            round((step + 1) / FPS, 1)])

    rate = 100.0 * sum(results) / len(results)
    print(f"\n성공률: {sum(results)}/{len(results)} = {rate:.0f}%")
    if viewer is not None:
        viewer.close()


if __name__ == "__main__":
    main()
