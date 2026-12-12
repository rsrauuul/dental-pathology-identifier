from ultralytics import YOLO

if __name__ == "__main__":
    model = YOLO("yolov8n.pt")
    model.train(
        data="dentex.yaml",
        epochs=50,
        imgsz=640,
        batch=16,
        seed=42,
        workers=2,
        device=0,
        project="runs",
        name="baseline",
        plots=True,
    )