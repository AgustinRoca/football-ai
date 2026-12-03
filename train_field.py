from ultralytics import YOLO

model = YOLO("yolo11x-pose", task="pose") 

# Train the model
model.train(
    data="datasets/field/data.yaml",
    epochs=100,
    imgsz=640,
    batch=16,
    mosaic=0.0,
    device=0,
    name="field",  # weights end up in runs/<task>/field/weights/best.pt
    exist_ok=True,
)
