"""GELLO로 LIBERO-Goal 씬의 UR7e를 조종하는 스크립트 (관절 그대로 따라가기 모드).

GELLO 모터에는 아무것도 쓰지 않고 각도만 읽는다 (토크는 계속 꺼진 상태).

실행:
    python gello_teleop.py --scene libero_goal_ur7e/scene.xml
GELLO 없이 시험:
    python gello_teleop.py --scene libero_goal_ur7e/scene.xml --fake
"""
import argparse
import math
import time

import mujoco
import mujoco.viewer
import numpy as np

PORT = "/dev/serial/by-id/usb-FTDI_USB__-__Serial_Converter_FTBEO6QM-if00-port0"
ARM_IDS = [1, 2, 3, 4, 5, 6]
GRIP_ID = 7
OFFSETS = [3.142, 1.571, 4.712, 4.712, 4.712, 3.142]  # --calib 로 확정
SIGNS = [1, 1, -1, 1, 1, 1]  # --calib 로 확정 (멘토 GELLO와 같음)
# 시뮬 UR7e 받침대가 180도 돌아가 있어서, GELLO 정면 = 로봇이 테이블을 보는 방향이 되도록 J1에 pi를 더함
BASE_YAW_SHIFT = math.pi

ARM_JOINTS = ["shoulder_pan_joint", "shoulder_lift_joint", "elbow_joint",
              "wrist_1_joint", "wrist_2_joint", "wrist_3_joint"]
ARM_ACTS = ["shoulder_pan", "shoulder_lift", "elbow", "wrist_1", "wrist_2", "wrist_3"]
PREFIX = "ur7e/"
GRIP_ACT = PREFIX + "robotiq_2f85/fingers_actuator"

ADDR_PRESENT_POSITION = 132
TICKS_PER_REV = 4096


class Gello:
    """Dynamixel 7개의 현재 각도를 한 번에 읽는다 (읽기 전용)."""

    def __init__(self, port_name, baud=57600):
        from dynamixel_sdk import GroupSyncRead, PacketHandler, PortHandler
        self.port = PortHandler(port_name)
        self.packet = PacketHandler(2.0)
        if not (self.port.openPort() and self.port.setBaudRate(baud)):
            raise SystemExit(f"포트를 못 열었어: {port_name}")
        self.ids = ARM_IDS + [GRIP_ID]
        self.reader = GroupSyncRead(self.port, self.packet, ADDR_PRESENT_POSITION, 4)
        for i in self.ids:
            self.reader.addParam(i)

    def read_rad(self):
        """모터 7개 각도(라디안). 실패하면 None."""
        if self.reader.txRxPacket() != 0:
            return None
        out = []
        for i in self.ids:
            if not self.reader.isAvailable(i, ADDR_PRESENT_POSITION, 4):
                return None
            t = self.reader.getData(i, ADDR_PRESENT_POSITION, 4)
            if t & (1 << 31):            # 음수 처리 (4바이트 부호 있는 정수)
                t -= 1 << 32
            out.append(t * 2 * math.pi / TICKS_PER_REV)
        return np.array(out)

    def close(self):
        self.port.closePort()


class FakeGello:
    """GELLO 없이 시험용: home 자세 근처에서 어깨만 천천히 흔든다."""

    def __init__(self, home):
        self.home, self.t0 = np.array(home), time.time()

    def read_rad(self):
        q = self.home.copy()
        q[1] += 0.3 * math.sin(time.time() - self.t0)
        arm = [q[k] * SIGNS[k] + OFFSETS[k] for k in range(6)]   # 아래 변환식의 역변환
        arm[0] = (q[0] - BASE_YAW_SHIFT) * SIGNS[0] + OFFSETS[0]
        grip = math.radians(209.3 - 20 * (1 + math.sin(time.time() - self.t0)))
        return np.array(arm + [grip])

    def close(self):
        pass


def to_robot(raw, home, grip_open, grip_close):
    """GELLO 모터 각도 -> 로봇 관절 각도(6개) + 그리퍼 명령(0 열림 ~ 255 닫힘)."""
    q = np.array([SIGNS[k] * (raw[k] - OFFSETS[k]) for k in range(6)])   # 보정식
    q[0] += BASE_YAW_SHIFT
    q = home + (q - home + math.pi) % (2 * math.pi) - math.pi              # home에서 가장 가까운 바퀴로
    g_deg = math.degrees(raw[6]) % 360
    closed = (grip_open - g_deg) / (grip_open - grip_close)                # 0(열림)~1(닫힘)
    return q, 255.0 * min(max(closed, 0.0), 1.0), g_deg


CALIB_HELP = """
[보정 모드] 터미널에 명령을 치고 Enter:
  3o  -> J3 보정값을 +90도 돌리기 (화면 속 관절 '위치'가 GELLO와 다를 때)
  3s  -> J3 회전 방향 뒤집기     (GELLO를 움직였을 때 화면 속 관절이 '반대로' 돌 때)
  p   -> 지금 관절 각도와 SIGNS/OFFSETS 출력
  (숫자 1~6 = J1~J6)
"""


def print_calib():
    print("SIGNS  :", " ".join(str(v) for v in SIGNS))
    print("OFFSETS:", " ".join(f"{v:.3f}" for v in OFFSETS))
    print("다음 실행 때:  --signs", " ".join(str(v) for v in SIGNS),
          "--offsets", " ".join(f"{v:.3f}" for v in OFFSETS))


def calib_command_loop(state):
    """터미널 입력을 받아 SIGNS/OFFSETS를 바꾼다 (화면은 계속 GELLO를 따라감)."""
    import sys
    for line in sys.stdin:
        cmd = line.strip().lower()
        if cmd == "p":
            print("관절(도):", np.round(np.degrees(state["q"]), 0))
            print_calib()
        elif len(cmd) == 2 and cmd[0] in "123456" and cmd[1] in "os":
            k = int(cmd[0]) - 1
            if cmd[1] == "o":
                OFFSETS[k] = round((OFFSETS[k] + math.pi / 2) % (2 * math.pi), 3)
            else:
                SIGNS[k] = -SIGNS[k]
                # 방향을 뒤집으면 지금 자세가 그대로 유지되도록 보정값도 같이 옮김 (90도 단위로 맞춤)
                raw = state["raw"][k]
                q_now = state["q_raw"][k]
                off = raw - SIGNS[k] * q_now
                OFFSETS[k] = round((round(off / (math.pi / 2)) * (math.pi / 2)) % (2 * math.pi), 3)
            print(f"J{k + 1}: sign={SIGNS[k]}, offset={OFFSETS[k]:.3f}")
            print_calib()
        elif cmd:
            print(CALIB_HELP)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scene", default="libero_goal_ur7e/scene.xml")
    ap.add_argument("--port", default=PORT)
    ap.add_argument("--grip-open", type=float, default=209.5, help="트리거를 놓았을 때 id7 각도(도)")
    ap.add_argument("--grip-close", type=float, default=148.5, help="트리거를 끝까지 당겼을 때 id7 각도(도)")
    ap.add_argument("--signs", type=int, nargs=6, default=None, help="회전 방향 6개 (예: 1 1 -1 1 1 1)")
    ap.add_argument("--offsets", type=float, nargs=6, default=None, help="보정값 6개")
    ap.add_argument("--calib", action="store_true",
                    help="보정 모드: 물리 없이 로봇이 GELLO 자세를 그대로 보여주고, 터미널 명령으로 SIGNS/OFFSETS 조정")
    ap.add_argument("--fake", action="store_true", help="GELLO 없이 가짜 입력으로 시험")
    ap.add_argument("--no-viewer", action="store_true", help="창 없이 (시험용)")
    ap.add_argument("--seconds", type=float, default=0, help="이 시간 뒤 종료 (0 = 계속)")
    args = ap.parse_args()
    if args.signs:
        SIGNS[:] = args.signs
    if args.offsets:
        OFFSETS[:] = args.offsets
    print("SIGNS  :", SIGNS)
    print("OFFSETS:", OFFSETS)

    model = mujoco.MjModel.from_xml_path(args.scene)
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
    qadr = [model.joint(PREFIX + j).qposadr[0] for j in ARM_JOINTS]
    acts = [model.actuator(PREFIX + a).id for a in ARM_ACTS]
    grip = model.actuator(GRIP_ACT).id
    home = data.qpos[qadr].copy()

    gello = FakeGello(home) if args.fake else Gello(args.port)
    raw = None
    while raw is None:
        raw = gello.read_rad()
    q, g, g_deg = to_robot(raw, home, args.grip_open, args.grip_close)
    state = {"q": q, "raw": raw, "q_raw": q}
    if args.calib:
        import threading
        print(CALIB_HELP)
        print_calib()
        threading.Thread(target=calib_command_loop, args=(state,), daemon=True).start()

    gap = np.abs(q - home)
    print("GELLO 관절(도):", np.round(np.degrees(q), 1))
    print("home 과의 차이(도):", np.round(np.degrees(gap), 1))
    # 시작할 때 로봇을 GELLO 자세로 바로 옮김 (멘토 레포의 init_from_leader 와 같은 동작)
    data.qpos[qadr] = q
    data.ctrl[acts] = q
    data.ctrl[grip] = g
    mujoco.mj_forward(model, data)

    viewer = None if args.no_viewer else mujoco.viewer.launch_passive(model, data)
    if viewer is not None:
        # 시점: 로봇 뒤쪽(-x)에서 테이블(+x) 쪽을 봄 = GELLO 뒤에 선 사람과 같은 방향 (거울 효과 방지)
        viewer.cam.lookat[:] = [-0.35, 0.0, 1.0]
        viewer.cam.distance = 1.6
        viewer.cam.azimuth = 0.0
        viewer.cam.elevation = -25.0
    t_start = last_print = time.time()
    sim_time0 = data.time
    try:
        while viewer is None or viewer.is_running():
            raw_new = gello.read_rad()
            if raw_new is not None:
                q, g, g_deg = to_robot(raw_new, q, args.grip_open, args.grip_close)
                state["raw"] = raw_new
                state["q"] = q
                # 방향 뒤집을 때 쓰는 값: BASE_YAW_SHIFT 빼기 전의 관절각
                q_raw = q.copy()
                q_raw[0] -= BASE_YAW_SHIFT
                state["q_raw"] = q_raw
                data.ctrl[acts] = q
                data.ctrl[grip] = g
            if args.calib:
                # 보정 모드: 물리 계산 없이 로봇 관절을 GELLO 값으로 바로 맞춤 (부딪힘·흔들림 없이 모양만 비교)
                data.qpos[qadr] = q
                mujoco.mj_forward(model, data)
            else:
                # 실제 시간에 맞춰 물리 계산 진행
                while data.time - sim_time0 < time.time() - t_start:
                    mujoco.mj_step(model, data)
            if viewer is not None:
                viewer.sync()
            if not args.calib and time.time() - last_print > 0.5:
                last_print = time.time()
                print("관절(도):", np.round(np.degrees(q), 0), f"| 트리거 id7 {g_deg:6.1f}도 -> 그리퍼 {g:5.1f}")
            if args.seconds and time.time() - t_start > args.seconds:
                break
            time.sleep(0.002)
    finally:
        gello.close()
        if viewer is not None:
            viewer.close()


if __name__ == "__main__":
    main()
