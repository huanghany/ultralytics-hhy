from ultralytics import YOLO

# 加载预训练的 YOLOv8 分割模型  n s m l x
# model = YOLO("yolov8n-seg.pt")
# model = YOLO("yolov8s-seg.pt")  # train_strawberry_7cls_v1_s
# model = YOLO("yolov8m-seg.pt")
# model = YOLO("./models/yolov8l-seg.pt")  # train_strawberry_7cls_v1 v3imgsz改为416
# model = YOLO("yolov8x-seg.pt")
model = YOLO("/home/huanghanyang/Project/ultralytics/runs/segment/train_yolov8l_strawberry_7cls_v1/weights/strawberry_seg_7cls_yolov8l_640_640.pt")  # v2
# model = YOLO("/home/huanghanyang/Project/ultralytics/runs/segment/train_yolov8l_strawberry_7cls_v2/weights/strawberry_seg_7cls_yolov8l_640_640_v2_0925.pt")  # v3

# 训练模型

results = model.train(data="/home/huanghanyang/Project/ultralytics/config/strawberry_1023_v3_1.yaml",
                      epochs=1000,
                      imgsz=640,  # 640 v3imgsz改为416
                      agnostic_nms=True,
                      )
