"""LIBERO-Goal 씬에서 Panda를 빼고 UR7e + Robotiq 2F-85로 바꾸는 스크립트."""
import argparse
import os
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
import torch
from dm_control import mjcf
from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv

TASK_LANGUAGE = "put the cream cheese in the bowl"  # 씬은 10개 task가 같아서 어떤 걸 써도 씬은 같음
INIT_INDEX = 0                                # 공식 시작 상태 50개 중 몇 번
TABLE_TOP_Z = 0.90                            # 테이블 윗면 높이 (중심 0.875 + 두께 절반 0.025)
ROBOT_BASE_POS = [-0.66, 0.0, TABLE_TOP_Z]    # Panda가 있던 자리, 테이블 높이
# 멘토 레포 configs/carrot_in_pot_sim.yaml 의 home_joints
HOME_JOINTS = [-3.302, -1.563, 1.607, -1.523, -1.615, -3.118]
UR_JOINTS = ["shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint",
             "wrist_1_joint", "wrist_2_joint", "wrist_3_joint"]
UR_ACTUATORS = ["shoulder_pan", "shoulder_lift", "elbow", "wrist_1", "wrist_2", "wrist_3"]
PANDA_PREFIXES = ("robot0_", "gripper0_", "mount0_")


def load_init_states(path):
    """LIBERO 시작 상태 파일 읽기 (torch 1.11 / 최신 torch 둘 다 되게)."""
    try:
        return torch.load(path, weights_only=False)
    except TypeError:
        return torch.load(path)


def export_libero_scene():
    """① LIBERO로 씬을 조립해서 XML 글자로 받기 (Panda 포함)."""
    suite = benchmark.get_benchmark_dict()["libero_goal"]()
    task_id = next(i for i in range(suite.n_tasks) if suite.get_task(i).language == TASK_LANGUAGE)
    task = suite.get_task(task_id)
    bddl = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
    env = OffScreenRenderEnv(bddl_file_name=bddl, camera_heights=128, camera_widths=128)
    env.seed(0)
    env.reset()
    init_path = os.path.join(get_libero_path("init_states"), task.problem_folder, task.init_states_file)
    env.set_init_state(load_init_states(init_path)[INIT_INDEX])
    for _ in range(10):
        env.step([0.0] * 6 + [-1.0])
    sim = env.env.sim
    m, d = sim.model._model, sim.data._data
    xml = sim.model.get_xml()
    # get_xml()은 물체를 "처음 정의된 위치"로 저장해서, 지금 놓인 위치·자세를 따로 기억
    poses = {}
    for j in range(m.njnt):
        if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE:
            b = m.jnt_bodyid[j]
            poses[mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b)] = (d.xpos[b].copy(), d.xquat[b].copy())
    env.close()
    return xml, poses


def strip_panda(xml, poses):
    """② XML에서 Panda 관련 부분 지우기 + 물체 위치 고정."""
    root = ET.fromstring(xml)
    wb = root.find("worldbody")
    for body in list(wb.findall("body")):
        name = body.get("name", "")
        if name.startswith(PANDA_PREFIXES):          # 팔 + 그리퍼 + 받침대 (+ 그 안 카메라)
            wb.remove(body)
        elif name in poses:
            pos, quat = poses[name]
            body.set("pos", " ".join(f"{v:.6f}" for v in pos))
            body.set("quat", " ".join(f"{v:.6f}" for v in quat))
    for section in ("actuator", "sensor", "asset"):   # Panda 모터, 힘센서, 3D 모양·재질
        sec = root.find(section)
        if sec is None:
            continue
        for el in list(sec):
            if el.get("name", "").startswith(PANDA_PREFIXES):
                sec.remove(el)
        if section != "asset" and len(sec) == 0:
            root.remove(sec)
    opt = root.find("option")                         # 멘토 레포와 같은 물리 설정
    opt.set("timestep", "0.002")
    opt.set("integrator", "implicitfast")
    opt.set("impratio", "10")                         # 2F-85 모델 값에 맞춤 (LIBERO 기본은 20)
    root.find("compiler").attrib.pop("meshdir", None) # 파일 경로가 이미 절대경로라 필요 없음
    root.set("model", "libero_goal_ur7e")
    return ET.tostring(root, encoding="unicode")


def build_robot(gello):
    """③ UR7e에 2F-85 붙이기 (멘토 scene.py의 attach_hand_to_arm과 같은 방식)."""
    arm = mjcf.from_path(os.path.join(gello, "sim_collect/assets/robots/ur7e/ur7e.xml"))
    hand = mjcf.from_path(os.path.join(gello, "third_party/mujoco_menagerie/robotiq_2f85/2f85.xml"))
    for key in arm.keyframe.all_children():    # 키프레임은 씬이 다 완성된 뒤 새로 만듦
        key.remove()
    arm.find("site", "attachment_site").attach(hand)
    # 손목 카메라: 그리퍼 옆에서 손가락 끝 쪽을 바라봄 (위치는 나중에 실제 장비에 맞춰 조정)
    hand.find("body", "base_mount").add("camera", name="wrist_cam", pos=[0, -0.09, 0],
                                        quat=[0, 1, 0, 0], fovy=58)
    # 팔 링크만 중력 보상 (멘토 레포 설정과 같음)
    for bn in ("shoulder_link", "upper_arm_link", "forearm_link",
               "wrist_1_link", "wrist_2_link", "wrist_3_link"):
        arm.find("body", bn).gravcomp = 1.0
    return arm


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gello", default=os.path.expanduser("~/work/gello_software"))
    args = ap.parse_args()

    xml, poses = export_libero_scene()
    scene = mjcf.from_xml_string(strip_panda(xml, poses))

    # ④ 받침대 + 로봇 붙이기
    scene.worldbody.add("geom", name="ur7e_pedestal", type="box",
                        pos=[ROBOT_BASE_POS[0], 0, TABLE_TOP_Z / 2],
                        size=[0.12, 0.12, TABLE_TOP_Z / 2], rgba=[0.25, 0.25, 0.25, 1])
    frame = scene.attach(build_robot(args.gello))
    frame.pos = ROBOT_BASE_POS

    # ⑤ 시작 자세(home) 키프레임: 팔 = 멘토 home_joints, 그리퍼 = 열림, 물체 = 지금 위치
    physics = mjcf.Physics.from_mjcf_model(scene)
    qpos = physics.data.qpos.copy()
    ctrl = np.zeros(physics.model.nu)
    for jn, an, q in zip(UR_JOINTS, UR_ACTUATORS, HOME_JOINTS):
        qpos[physics.model.jnt_qposadr[physics.model.name2id("ur7e/" + jn, "joint")]] = q
        ctrl[physics.model.name2id("ur7e/" + an, "actuator")] = q
    scene.keyframe.add("key", name="home", qpos=qpos, ctrl=ctrl)

    # 씬 XML + 쓰는 3D 파일만 한 폴더로 내보내기
    out_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "libero_goal_ur7e")
    mjcf.export_with_assets(scene, out_dir, out_file_name="scene.xml")
    model = mujoco.MjModel.from_xml_path(os.path.join(out_dir, "scene.xml"))
    print("저장:", os.path.join(out_dir, "scene.xml"), f"(파일 {len(os.listdir(out_dir))}개)")
    print(f"nq={model.nq}, nu={model.nu}, body={model.nbody}")


if __name__ == "__main__":
    main()
