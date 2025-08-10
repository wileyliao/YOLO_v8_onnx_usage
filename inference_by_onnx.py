import onnxruntime as ort
import numpy as np
import cv2

# 設定路徑
onnx_path = "best.onnx"
img_path = "test.jpg"

# 1. 載入影像並前處理
img = cv2.imread(img_path)
img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
img_size = 640  # 根據你的模型設定

# resize & normalize
img_resized = cv2.resize(img, (img_size, img_size))
img_norm = img_resized.astype(np.float32) / 255.0
img_trans = np.transpose(img_norm, (2, 0, 1))  # HWC -> CHW
input_tensor = np.expand_dims(img_trans, axis=0).astype(np.float32)  # [1, 3, 640, 640]

# 2. 載入 ONNX
session = ort.InferenceSession(onnx_path)
input_name = session.get_inputs()[0].name

# 3. 推論
output = session.run(None, {input_name: input_tensor})[0]  # [1, 5, 8400]
print("shape before batch remove:", output.shape)  # (1, 5, 8400)
output = output[0]  # [5, 8400]
print("shape after batch remove:", output.shape)   # (5, 8400)
print(output[:, :5])  # 印前5組 [x, y, w, h, conf]

# 後處理照你前面的 code 繼續
preds = output.T  # [8400, 5]
boxes = []
conf_threshold = 0.7
for pred in preds:
    x, y, w, h, conf = pred[:5]
    if conf > conf_threshold:
        # xywh to xyxy
        x1 = (x - w/2) * img.shape[1] / img_size
        y1 = (y - h/2) * img.shape[0] / img_size
        x2 = (x + w/2) * img.shape[1] / img_size
        y2 = (y + h/2) * img.shape[0] / img_size
        boxes.append([x1, y1, x2, y2, conf])
print(f"檢測到 {len(boxes)} 個物件")
# for b in boxes:
#     print(f"bbox: {b}")

# (可選) 畫在原圖上
for b in boxes:
    x1, y1, x2, y2, conf = map(int, b)
    cv2.rectangle(img, (x1, y1), (x2, y2), (0,255,0), 2)
cv2.imwrite("result.jpg", cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
print("已輸出 result.jpg")
