### Extract pt_model to onnx_model command:
```powershell
yolo export model=best.pt format=onnx imgsz=640 dynamic=True
```

### Usage
- Load ONNX Model: ( import onnxruntime-web and ONNX Runtime's WASM backend initialization).
  - Use onnxruntime-web in the browser to load the ONNX model from URL
    - You can upload onnx model to a GITHUB repo, using row file as:
    https://raw.githubusercontent.com/user_name/repo_name/main/best.onnx
- The ONNX model output shape is [1, 5, 8400] (not including class probabilities). 
- The 5 channels correspond to [x, y, w, h, confidence].

### Install
- pip install torch==2.1.1 torchvision==0.16.1 torchaudio==2.1.1 --index-url https://download.pytorch.org/whl/cu118
- pip install -r requirements.txt