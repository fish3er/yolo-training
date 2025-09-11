from ultralytics import YOLO

# wczytaj model startowy (np. YOLOv8s – small)
model = YOLO('C:/Users/Fisher/PycharmProjects/yolo-training/runs/detect/train28/weights/best.pt')

# trenuj
model.train(
    data="C:/Users/Fisher/PycharmProjects/yolo-training/datasets/my_dataset.yaml",
    epochs=100,
    imgsz=640,
    batch=16
)
