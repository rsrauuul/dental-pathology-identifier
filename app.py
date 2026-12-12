import csv, glob, io, os, time
import torch, torch.nn as nn
from fastapi import FastAPI, File, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image
from ultralytics import YOLO
import ultralytics.nn.tasks as tasks
import uvicorn

class CBAM(nn.Module):
    def __init__(self, c1, kernel_size=7):
        super().__init__()
        self.avg = nn.AdaptiveAvgPool2d(1)
        self.max = nn.AdaptiveMaxPool2d(1)
        self.mlp = nn.Sequential(
            nn.Conv2d(c1, max(c1 // 16, 1), 1, bias=False), nn.ReLU(),
            nn.Conv2d(max(c1 // 16, 1), c1, 1, bias=False))
        self.spatial = nn.Conv2d(2, 1, kernel_size, padding=kernel_size // 2, bias=False)

    def forward(self, x):
        x = x * torch.sigmoid(self.mlp(self.avg(x)) + self.mlp(self.max(x)))
        s = torch.cat([x.mean(1, keepdim=True), x.amax(1, keepdim=True)], 1)
        return x * torch.sigmoid(self.spatial(s))


tasks.CBAM = CBAM


def find_weights(name):
    hits = glob.glob(f"runs/**/{name}/weights/best.pt", recursive=True)
    hits.sort(key=os.path.getmtime, reverse=True)
    return hits[0] if hits else None


def read_metrics(weights):
    p = os.path.join(os.path.dirname(os.path.dirname(weights)), "results.csv")
    if not os.path.exists(p):
        return None
    best = None
    with open(p, newline="") as f:
        for row in csv.DictReader(f):
            row = {k.strip(): (v or "").strip() for k, v in row.items() if k}
            try:
                v = [float(row["metrics/precision(B)"]), float(row["metrics/recall(B)"]),
                     float(row["metrics/mAP50(B)"]), float(row["metrics/mAP50-95(B)"])]
            except Exception:
                continue
            fit = 0.1 * v[2] + 0.9 * v[3]
            if best is None or fit > best[0]:
                best = (fit, v)
    return [round(x, 3) for x in best[1]] if best else None


MODELS = {}
for key, label in [("baseline", "Baseline (YOLOv8n)"), ("cbam", "Proposed (YOLOv8n + CBAM)")]:
    w = find_weights(key)
    if w:
        MODELS[key] = {"label": label, "model": YOLO(w), "metrics": read_metrics(w)}
        print("Loaded:", key, "->", w)
    else:
        print("Not found:", key)

os.makedirs("samples", exist_ok=True)
app = FastAPI()


@app.get("/")
def home():
    return FileResponse("static/index.html")


@app.get("/api/info")
def info():
    return {"models": [{"key": k, "label": v["label"], "metrics": v["metrics"]}
                       for k, v in MODELS.items()]}


@app.get("/api/samples")
def samples():
    ok = (".png", ".jpg", ".jpeg")
    return sorted(f for f in os.listdir("samples") if f.lower().endswith(ok))[:12]


@app.post("/api/detect")
async def detect(file: UploadFile = File(...)):
    img = Image.open(io.BytesIO(await file.read())).convert("RGB")
    out = {}
    for key, m in MODELS.items():
        t = time.time()
        r = m["model"].predict(img, conf=0.05, verbose=False)[0]
        dets = []
        for b, c, k in zip(r.boxes.xyxyn.tolist(), r.boxes.conf.tolist(), r.boxes.cls.tolist()):
            dets.append({"box": [round(x, 4) for x in b], "conf": round(c, 3),
                         "cls": int(k), "name": m["model"].names[int(k)]})
        out[key] = {"detections": dets, "ms": round((time.time() - t) * 1000)}
    return {"width": img.size[0], "height": img.size[1], "results": out}


app.mount("/samples", StaticFiles(directory="samples"), name="samples")

if __name__ == "__main__":
    print("App chalu: http://127.0.0.1:8000")
    uvicorn.run(app, host="127.0.0.1", port=8000)