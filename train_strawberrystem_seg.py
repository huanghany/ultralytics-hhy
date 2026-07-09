from ultralytics import YOLO
import torch

# 自动检测可用 GPU
# if torch.cuda.is_available():
#     num_gpus = torch.cuda.device_count()
#     print(f"Detected {num_gpus} GPUs: {[torch.cuda.get_device_name(i) for i in range(num_gpus)]}")
#
#     # 优先用物理 GPU1（第二张卡）
#     if num_gpus >= 2:
#         gpu_index = 1
#         print(f"Using physical GPU{gpu_index}: {torch.cuda.get_device_name(gpu_index)}")
#     else:
#         gpu_index = 0
#         print(f"Only one GPU detected, using GPU{gpu_index}: {torch.cuda.get_device_name(gpu_index)}")
# else:
#     gpu_index = 'cpu'
#     print("No CUDA devices found! Using CPU.")

# 加载预训练的 YOLOv8 分割模型  n s m l x
# model = YOLO("yolov8n-seg.pt")
# model = YOLO("yolov8s-seg.pt")  # train_strawberrystem_6cls_v1
# model = YOLO("yolov8m-seg.pt")  # train_strawberrystem_6cls_v
# model = YOLO("yolov8l-seg.pt")  # train_strawberrystem_6cls_v2
# model = YOLO("./models/yolov8x-seg.pt").to("cuda:1")  # 更大模型
# model = YOLO("/home/huanghanyang/Project/ultralytics/runs/segment/train_yolov8l_strawberrystem_6cls_v2/weights/strawberry_stem_yolov8l_640_v2.pt")  # 用v2作为pretrain
# model = YOLO("/home/huanghanyang/Project/ultralytics/runs/segment/train_strawberrystem_yolov8l_v4_0/weights/strawberry_stem_yolov8l_640_640_0106_v4.pt")  # 用v4作为pretrain
# model = YOLO("/home/huanghanyang/Project/ultralytics/runs/segment/train_strawberrystem_yolov8l_v4_0/weights/strawberry_stem_yolov8l_640_640_0106_v4.pt")  # 用v5作为pretrain
model = YOLO("/home/huanghanyang/Project/ultralytics/runs/segment/v7_0/weights/best.pt")  # 用v7_0作为pretrain
# model = YOLO("./models/yolov8l-seg.pt")  # 原始

# 训练模型
results = model.train(
                      # data="/home/huanghanyang/Project/ultralytics/config/strawberrystem_20260106_v4_0.yaml",
                      # data="/home/huanghanyang/Project/ultralytics/config/strawberrystem_20260121_v5_1.yaml",
                      # data="/home/huanghanyang/Project/ultralytics/config/strawberrystem_20260122_v6_0.yaml",
                      # data="/home/huanghanyang/Project/ultralytics/config/strawberrystem_20260213_v7_0.yaml",
                      # data="/home/huanghanyang/Project/ultralytics/config/strawberrystem_20260227_v7_1.yaml",
                      # data="/home/huanghanyang/Project/ultralytics/config/strawberrystem_20260227_v7_2.yaml",
                      data="/home/huanghanyang/Project/ultralytics/config/strawberrystem_20260409_v8_0.yaml",
                      # batch=16,  # 16
                      epochs=500,   # 1000  -----> 100
                      patience=20,   # 100  -----> 10
                      imgsz=640,        # 640  -----> 960
                      agnostic_nms=True,
                      visualize=True,

                      # 训练参数
                      # mask_ratio=2,  # 下采样比例

                      # 数据增强控制
                      mosaic=0,        # 马赛克增强
                      # mosaic=1,        # 马赛克增强 v6_0   0->1
                      # mixup=0.0,
                      degrees=10,      # 旋转
                      translate=0,     # 平移
                      scale=0.5,         # 缩放

                      save=True,
                      # device=str(gpu_index),
                      # workers=1,
                      # pin_memory=False
                      )
