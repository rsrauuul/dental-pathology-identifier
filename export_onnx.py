from train_cbam import CBAM   # CBAM model load karne ke liye zaroori
from ultralytics import YOLO
import glob, os, shutil

os.makedirs("docs/models", exist_ok=True)
for name in ["baseline", "cbam"]:
    w = sorted(glob.glob(f"runs/**/{name}/weights/best.pt", recursive=True), key=os.path.getmtime)[-1]
    p = YOLO(w).export(format="onnx", imgsz=640, opset=12)
    shutil.copy(p, f"docs/models/{name}.onnx")
    print("done", name)