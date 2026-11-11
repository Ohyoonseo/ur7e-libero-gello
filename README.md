# UR7e + GELLO teleoperation data collection in LIBERO-Goal (MuJoCo)

GELLO로 시뮬레이션 속 UR7e + Robotiq 2F-85를 조종해서 LIBERO-Goal 씬에서 시연 데이터를 모으고,
LeRobot(v3) 형식으로 변환해 Hugging Face에 올리는 코드.

- Task: `put the bowl on the plate` (그릇을 접시 위에 올리기)
- Dataset: https://huggingface.co/datasets/yoonseo618/ur7e_libero_bowl_on_plate
  (50 episodes, 10 fps, cameras: agentview + wrist 256x256)

## Pipeline

| 순서 | 파일 | 하는 일 | 환경 |
|---|---|---|---|
| 1 | `run_goal_scene.py` | LIBERO-Goal 씬 띄워보기 (Panda) | libero |
| 2 | `build_ur7e_scene.py` | Panda를 빼고 UR7e + 2F-85로 교체 → `libero_goal_ur7e/scene.xml` | libero |
| 3 | `view_scene.py` | 만든 씬을 home 자세로 열어보기 | libero |
| 4 | `gello_teleop.py` | GELLO로 시뮬 UR7e 조종 (`--calib`: 보정 모드) | libero |
| 5 | `export_init_states.py` | LIBERO 공식 시작 상태 50개에서 물체 위치만 추출 | libero |
| 6 | `collect.py` | GELLO로 시연 녹화 → npz 저장 | libero |
| 7 | `convert_to_lerobot.py` | npz → LeRobot v3 데이터셋 (+ `--push`로 업로드) | lerobot |

## Data format

- `observation.state` (7): UR7e 관절 6개 [rad] + 그리퍼 (0 열림 ~ 1 닫힘)
- `action` (7): GELLO가 명령한 관절 6개 [rad] + 그리퍼 명령 (0 ~ 1)
- 성공 판정: LIBERO `On(bowl, plate)`와 같은 기준 (닿아 있음 + 수평 거리 3cm 이내 + 그릇이 위)

## Setup

- Robot model: [Bigenlight/gello_software](https://github.com/Bigenlight/gello_software) `research/sim-collect` 브랜치의 UR7e + mujoco_menagerie Robotiq 2F-85
- Scene: [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) LIBERO-Goal
- `libero` env: python 3.8, LIBERO, robosuite 1.4, mujoco 3.2.3, dm_control 1.0.23, dynamixel-sdk
- `lerobot` env: python 3.12, lerobot 0.7.0

## GELLO calibration (device FTBEO6QM)

`gello_teleop.py`의 `SIGNS = [1, 1, -1, 1, 1, 1]`, `OFFSETS = [3.142, 1.571, 4.712, 4.712, 4.712, 3.142]`
(J1에 `BASE_YAW_SHIFT = pi`를 더하는 기준). 트리거: 열림 209.5°, 닫힘 148.5°.
