"""產生 web/upload/pose_w16.onnx：
  1. pip install ultralytics onnx onnxslim
  2. python -c "from ultralytics import YOLO; YOLO('yolo11m-pose.pt').export(format='onnx', imgsz=[544, 960], opset=17, simplify=True)"
  3. python to_fp16w.py   （讀 yolo11m-pose.onnx，寫出 pose_w16.onnx，再放到 web/upload/）
把大的權重存成 float16（檔案小一半），模型裡加 Cast 轉回 float32 計算，所以 WebGPU 和 WASM 都能跑、結果和原本幾乎一樣。"""
import onnx, numpy as np
from onnx import numpy_helper, helper, TensorProto
m = onnx.load("yolo11m-pose.onnx"); g = m.graph; new_init, casts = [], []
for t in g.initializer:
    a = numpy_helper.to_array(t)
    if a.dtype == np.float32 and a.size >= 256:
        h = numpy_helper.from_array(a.astype(np.float16), t.name + "__h"); new_init.append(h)
        casts.append(helper.make_node("Cast", [t.name + "__h"], [t.name], to=TensorProto.FLOAT, name=t.name + "__cast"))
    else: new_init.append(t)
del g.initializer[:]; g.initializer.extend(new_init)
nodes = casts + list(g.node); del g.node[:]; g.node.extend(nodes)
onnx.checker.check_model(m); onnx.save(m, "pose_w16.onnx"); print(len(casts), "casts")
