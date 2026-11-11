import sys
import mujoco
import mujoco.viewer

model = mujoco.MjModel.from_xml_path(sys.argv[1])
data = mujoco.MjData(model)
mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)   # 팔·그리퍼·물체를 home 상태로
mujoco.viewer.launch(model, data)
