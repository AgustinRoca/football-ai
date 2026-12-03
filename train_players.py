from ultralytics import YOLO

model = YOLO("yolo11n", task="detect") 

# Train the model
model.train(
    data="datasets/players/data.yaml",
    epochs=100,
    imgsz=1280,
    batch=16,
    device=0,
    name="players",  # weights end up in runs/<task>/players/weights/best.pt
    exist_ok=True,
)
