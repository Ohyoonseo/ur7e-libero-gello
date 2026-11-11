"""LIBERO-Goal 씬 하나를 띄워서 카메라 이미지를 저장하고 씬 XML을 뽑는 스크립트."""
import os

import imageio
import torch
from libero.libero import benchmark, get_libero_path
from libero.libero.envs import OffScreenRenderEnv

# 1) LIBERO-Goal 시험지 묶음 불러오기
suite = benchmark.get_benchmark_dict()["libero_goal"]()
print("task 개수:", suite.n_tasks)
for i in range(suite.n_tasks):
    print(i, suite.get_task(i).language)

# 2) task 하나 고르기 (번호 순서가 파일 이름 순서와 달라서 문장으로 찾음)
task_id = next(i for i in range(suite.n_tasks)
               if suite.get_task(i).language == "put the bowl on the plate")
task = suite.get_task(task_id)
bddl_file = os.path.join(get_libero_path("bddl_files"), task.problem_folder, task.bddl_file)
print("\n고른 task:", task.language)
print("bddl 파일:", bddl_file)

# 3) 씬 조립 (bddl 읽기 -> assets에서 3D 모델 찾기 -> 배치)
env = OffScreenRenderEnv(bddl_file_name=bddl_file, camera_heights=512, camera_widths=512)
env.seed(0)
env.reset()

# 4) 공식 시작 상태 중 0번으로 맞추기
init_path = os.path.join(get_libero_path("init_states"), task.problem_folder, task.init_states_file)
init_states = torch.load(init_path)
obs = env.set_init_state(init_states[0])

# 5) 로봇을 가만히 두고 몇 스텝 돌려서 물체가 자리 잡게 하기
for _ in range(10):
    obs, reward, done, info = env.step([0.0] * 6 + [-1.0])

# 6) 카메라 이미지 저장 (LIBERO 이미지는 위아래가 뒤집혀 있어서 [::-1])
out = os.path.dirname(os.path.abspath(__file__))
imageio.imwrite(os.path.join(out, "agentview.png"), obs["agentview_image"][::-1])
imageio.imwrite(os.path.join(out, "wrist.png"), obs["robot0_eye_in_hand_image"][::-1])

# 7) 조립된 씬 전체를 MuJoCo XML로 저장
xml = env.env.sim.model.get_xml()
with open(os.path.join(out, "libero_goal_scene.xml"), "w") as f:
    f.write(xml)
print("성공 판정:", env.env._check_success())
print("저장 완료:", out)
env.close()
