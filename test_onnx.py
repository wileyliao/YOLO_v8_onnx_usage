import onnxruntime as ort
import numpy as np

# 1. 載入模型
session = ort.InferenceSession("best.onnx")

# 2. 查詢 input 資訊
inputs = session.get_inputs()
for i, input in enumerate(inputs):
    print(f"Input {i}: name={input.name}, shape={input.shape}, type={input.type}")

# 3. 準備假資料（dummy input），shape 要跟上面查到的一樣
# 假設 input shape 是 [1, 3, 640, 640]
dummy_input = np.random.randn(1, 3, 640, 640).astype(np.float32)

# 4. 建立輸入 dict
feeds = {inputs[0].name: dummy_input}

# 5. 推論
outputs = session.run(None, feeds)
print(f"Number of outputs: {len(outputs)}")
for idx, out in enumerate(outputs):
    print(f"Output {idx}: shape={out.shape}, dtype={out.dtype}")

print("ONNX 測試成功！")
