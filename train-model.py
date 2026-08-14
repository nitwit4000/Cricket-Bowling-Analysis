from ultralytics import YOLO

model = YOLO("yolov8m.pt")

model.train(
    data="dataset/data.yaml",
    epochs=10,
    imgsz=1024,
    batch=8
)