from ultralytics import YOLO

# 加载预训练的 YOLOv8 分割模型 n s m l x
# model = YOLO("yolov8s-seg.pt")
# model = YOLO("yolov8m-seg.pt")
# model = YOLO("./models/yolov8l-seg.pt")
# model = YOLO("/home/huanghanyang/Project/ultralytics/runs/segment/train_tomatoes_v3/weights/tomatoes_yolov8l_640_640_1104_v3.pt")  # v3
model = YOLO("/home/huanghanyang/Project/ultralytics/runs/segment/train_tomatoes_v3_2/weights/tomatoes_yolov8l_640_640_1119_v3_2.pt")  # v3_2
# model = YOLO("yolo11x-seg.pt")
# model = YOLO("yolov8x-seg.pt")

# 训练模型
results = model.train(data="./config/tomatoes_v4_1.yaml",
                      epochs=500, imgsz=640, agnostic_nms=True, device=0)  # 640
