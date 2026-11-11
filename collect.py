"""GELLO로 시연을 하면서 데이터를 저장하는 스크립트.

흐름 (시연 1번):
  1) 공식 시작 상태 i 번으로 물체 배치, 로봇은 지금 GELLO 자세로
  2) 터미널에서 Enter -> 녹화 시작
  3) GELLO로 그릇을 접시 위에 올리기 (성공하면 터미널에 '성공!' 표시)
  4) s + Enter -> 저장하고 다음 시작 상태로 / d + Enter -> 버리고 같은 시작 상태로 다시
"""
import argparse
import glob
import os
import sys
import threading
import time

import mujoco
import mujoco.viewer
import numpy as np

import gello_teleop as gt   # 같은 폴더의 gello_teleop.py (보정값, GELLO 읽기, 변환식)

TASK = "put the bowl on the plate"
FPS = 10                     # 1초에 몇 장 저장할지
IMG = 256                    # 저장할 이미지 크기 (가로=세로)
CAMERAS = {"agentview": "agentview", "wrist": "ur7e/robotiq_2f85/wrist_cam"}
GRIP_JOINT = "ur7e/robotiq_2f85/right_driver_joint"   # 그리퍼 열림 정도를 재는 관절 (0 열림 ~ 0.8 닫힘)
BOWL, PLATE = "akita_black_bowl_1_main", "plate_1_main"

HELP = """
[명령] 터미널을 클릭한 뒤 치고 Enter
  (그냥 Enter) 녹화 시작
  s   녹화 멈추고 저장 -> 다음 시작 상태
  d   녹화 버리기     -> 같은 시작 상태로 다시
  n   이 시작 상태 건너뛰기
  q   끝내기
"""


def is_success(model, data, bowl_id, plate_id):
    """LIBERO의 On(bowl, plate)과 같은 기준:
    그릇이 접시보다 위 + 둘이 닿아 있음 + 수평 거리 3cm 이내."""
    bowl, plate = data.xpos[bowl_id], data.xpos[plate_id]
    if bowl[2] < plate[2]:
        return False
    if np.linalg.norm(bowl[:2] - plate[:2]) >= 0.03:
        return False
    for c in data.contact[:data.ncon]:
        roots = {model.body_rootid[model.geom_bodyid[c.geom1]], model.body_rootid[model.geom_bodyid[c.geom2]]}
        if roots == {bowl_id, plate_id}:
            return True
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", default="libero_goal_ur7e/scene.xml")
    ap.add_argument("--init-states", default="init_states_put_the_bowl_on_the_plate.npz")
    ap.add_argument("--out", default=os.path.expanduser("~/work/datasets/bowl_on_plate_raw"))
    ap.add_argument("--fake", action="store_true", help="GELLO 없이 시험")
    ap.add_argument("--no-viewer", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    # ---------------------------------------------------------------- 씬, 시작 상태 준비
    model = mujoco.MjModel.from_xml_path(args.scene)
    data = mujoco.MjData(model)
    home_key = model.key("home").id
    mujoco.mj_resetDataKeyframe(model, data, home_key)
    qadr = [model.joint(gt.PREFIX + j).qposadr[0] for j in gt.ARM_JOINTS]
    acts = [model.actuator(gt.PREFIX + a).id for a in gt.ARM_ACTS]
    grip_act = model.actuator(gt.GRIP_ACT).id
    grip_qadr = model.joint(GRIP_JOINT).qposadr[0]
    home = data.qpos[qadr].copy()
    bowl_id, plate_id = model.body(BOWL).id, model.body(PLATE).id

    init = np.load(args.init_states)
    obj_adr = [model.joint(n).qposadr[0] for n in init["joint_names"]]
    obj_len = [7 if model.jnt_type[model.joint(n).id] == mujoco.mjtJoint.mjJNT_FREE else 1
               for n in init["joint_names"]]
    n_init = len(init["qpos"])

    # 이미 저장된 시연은 건너뛰기 (중간에 껐다 켜도 이어서 할 수 있게)
    done = set()
    for f in glob.glob(os.path.join(args.out, "episode_*.npz")):
        done.add(int(np.load(f)["init_index"]))
    ep_count = len(glob.glob(os.path.join(args.out, "episode_*.npz")))

    renderer = mujoco.Renderer(model, IMG, IMG)
    gello = None
    q = home.copy()

    def read_gello(ref):
        raw = None
        while raw is None:
            raw = gello.read_rad()
        return gt.to_robot(raw, ref, args.grip_open, args.grip_close)

    args.grip_open, args.grip_close = 209.5, 148.5
    gello = gt.FakeGello(home) if args.fake else gt.Gello(gt.PORT)

    def reset(i):
        """시작 상태 i 번으로 물체 배치 + 로봇은 지금 GELLO 자세로."""
        nonlocal q
        mujoco.mj_resetDataKeyframe(model, data, home_key)
        vals = init["qpos"][i]
        k = 0
        for adr, n in zip(obj_adr, obj_len):
            data.qpos[adr:adr + n] = vals[k:k + n]
            k += n
        q, g, _ = read_gello(home)
        data.qpos[qadr] = q
        data.ctrl[acts] = q
        data.ctrl[grip_act] = g
        data.qvel[:] = 0
        mujoco.mj_forward(model, data)
        for _ in range(100):                      # 0.2초 동안 물체가 자리 잡게
            mujoco.mj_step(model, data)

    # ---------------------------------------------------------------- 터미널 명령 받기
    cmds = []

    def read_commands():
        for line in sys.stdin:
            cmds.append(line.strip().lower())
    threading.Thread(target=read_commands, daemon=True).start()

    def next_index(start):
        for j in range(n_init):
            i = (start + j) % n_init
            if i not in done:
                return i
        return None

    idx = next_index(0)
    if idx is None:
        print("시작 상태 50개를 전부 저장했어!")
        return
    reset(idx)
    print(HELP)
    print(f"[준비] 시작 상태 {idx}번 | 저장된 시연 {ep_count}개 | Enter로 녹화 시작")

    viewer = None if args.no_viewer else mujoco.viewer.launch_passive(model, data)
    if viewer is not None:
        viewer.cam.lookat[:] = [-0.35, 0.0, 1.0]
        viewer.cam.distance = 1.6
        viewer.cam.azimuth = 0.0
        viewer.cam.elevation = -25.0

    recording, buf = False, None
    was_success = False
    t_wall0, t_sim0 = time.time(), data.time
    next_frame = 0.0
    try:
        while viewer is None or viewer.is_running():
            # ---- 명령 처리
            while cmds:
                c = cmds.pop(0)
                if c == "" and not recording:
                    recording, was_success = True, False
                    buf = {"agentview": [], "wrist": [], "state": [], "action": [], "timestamp": [], "success": []}
                    next_frame = data.time
                    t_rec0 = data.time
                    print(f"[녹화 중] 시작 상태 {idx}번 ...  (s 저장 / d 버리기)")
                elif c == "s" and recording:
                    recording = False
                    path = os.path.join(args.out, f"episode_{idx:03d}.npz")
                    np.savez_compressed(
                        path,
                        agentview=np.array(buf["agentview"], dtype=np.uint8),
                        wrist=np.array(buf["wrist"], dtype=np.uint8),
                        state=np.array(buf["state"], dtype=np.float32),
                        action=np.array(buf["action"], dtype=np.float32),
                        timestamp=np.array(buf["timestamp"], dtype=np.float32),
                        success=np.array(buf["success"], dtype=bool),
                        init_index=idx, task=TASK, fps=FPS)
                    ok = any(buf["success"])
                    dur = buf["timestamp"][-1] if buf["timestamp"] else 0.0
                    real_fps = (len(buf["timestamp"]) - 1) / dur if dur > 0 else 0.0
                    print(f"[저장] {path}  ({len(buf['state'])}프레임, {dur:.1f}초, 실제 {real_fps:.0f}fps, 성공={ok})")
                    if real_fps < FPS * 0.8:
                        print(f"  ⚠ 저장 속도가 목표({FPS}fps)보다 느려. 컴퓨터가 화면 그리기를 못 따라가는 중이야.")
                    if not ok:
                        print("  ⚠ 이 시연은 성공 판정이 한 번도 안 나왔어. 필요 없으면 파일을 지워줘.")
                    done.add(idx)
                    ep_count += 1
                    idx = next_index(idx + 1)
                    if idx is None:
                        print("시작 상태 50개를 전부 저장했어!")
                        return
                    reset(idx)
                    t_wall0, t_sim0 = time.time(), data.time
                    print(f"[준비] 시작 상태 {idx}번 | 저장된 시연 {ep_count}개 | Enter로 녹화 시작")
                elif c == "d":
                    recording = False
                    reset(idx)
                    t_wall0, t_sim0 = time.time(), data.time
                    print(f"[버림] 시작 상태 {idx}번 다시 | Enter로 녹화 시작")
                elif c == "n" and not recording:
                    done_skip = idx
                    idx = next_index(idx + 1)
                    if idx is None or idx == done_skip:
                        idx = done_skip
                    reset(idx)
                    t_wall0, t_sim0 = time.time(), data.time
                    print(f"[건너뜀] 시작 상태 {idx}번 | Enter로 녹화 시작")
                elif c == "q":
                    return
                elif c:
                    print(HELP)

            # ---- GELLO 읽고 로봇 명령
            raw = gello.read_rad()
            if raw is not None:
                q, g, _ = gt.to_robot(raw, q, args.grip_open, args.grip_close)
                data.ctrl[acts] = q
                data.ctrl[grip_act] = g

            # ---- 실제 시간에 맞춰 물리 진행
            while data.time - t_sim0 < time.time() - t_wall0:
                mujoco.mj_step(model, data)

            # ---- 녹화 (30Hz)
            if recording and data.time >= next_frame:
                next_frame = max(next_frame + 1.0 / FPS, data.time)
                for key, cam in CAMERAS.items():
                    renderer.update_scene(data, camera=cam)
                    buf[key].append(renderer.render().copy())
                grip_state = data.qpos[grip_qadr] / 0.8                      # 0 열림 ~ 1 닫힘
                buf["state"].append(np.append(data.qpos[qadr], grip_state))  # 실제 관절 6개 + 그리퍼
                buf["action"].append(np.append(data.ctrl[acts], data.ctrl[grip_act] / 255.0))  # 명령
                buf["timestamp"].append(data.time - t_rec0)
                ok = is_success(model, data, bowl_id, plate_id)
                buf["success"].append(ok)
                if ok and not was_success:
                    print("  ✅ 성공! 그리퍼를 놓고 팔을 살짝 뺀 다음 s + Enter")
                was_success = ok

            if viewer is not None:
                viewer.sync()
            time.sleep(0.001)
    finally:
        gello.close()
        if viewer is not None:
            viewer.close()


if __name__ == "__main__":
    main()
