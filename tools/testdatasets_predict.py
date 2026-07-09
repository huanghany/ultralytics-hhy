from ultralytics import YOLO
import cv2
import os
import numpy as np
import random

# 生成固定的实例颜色映射
def random_colors(num_colors=50, seed=42):
    random.seed(seed)
    return [(random.randint(0,255), random.randint(0,255), random.randint(0,255)) for _ in range(num_colors)]

# 模型路径
# model = YOLO('/home/huanghanyang/Project/ultralytics/runs/segment/train_yolov8l_strawberry_7cls_v3/weights/strawberry_seg_7cls_yolov8l_416_416_v3.pt', task='segment')
# model = YOLO('/home/huanghanyang/Project/ultralytics/runs/segment/train_tomatoes_v3/weights/tomatoes_yolov8l_640_640_1104_v3.pt', task='segment')
# model = YOLO('/home/huanghanyang/Project/ultralytics/runs/segment/train_yolov8l_strawberry_7cls_v3_1/weights/strawberry_seg_7cls_yolov8l_640_640_v3_1.pt', task='segment')
model = YOLO('/home/huanghanyang/Project/ultralytics/runs/segment/train_yolov8l_strawberry_7cls_v3_1/weights/strawberry_seg_7cls_yolov8l_640_640_v3_1.pt', task='segment')
# 测试集路径
images_dir = '/home/huanghanyang/Datasets/stawberry/strawberry_7cls_datasets_v3_1/test/images'
labels_dir = '/home/huanghanyang/Datasets/stawberry/strawberry_7cls_datasets_v3_1/test/labels'
# 输出文件夹
# save_dir = '../runs/test_result/strawberry_v3'
save_dir = '../runs/test_result/strawberry_aigeneral'
os.makedirs(save_dir, exist_ok=True)

# 推理尺寸
imgsz = 640
thinckness = 2

class_names = model.names
colors = random_colors(200)

# 遍历测试集
for img_name in os.listdir(images_dir):
    img_path = os.path.join(images_dir, img_name)
    label_path = os.path.join(labels_dir, img_name.rsplit('.', 1)[0] + '.txt')

    # 原图
    img_origin = cv2.imread(img_path)
    if img_origin is None:
        continue
    h0, w0 = img_origin.shape[:2]

    # resize 到推理尺寸
    img = cv2.resize(img_origin, (imgsz, imgsz))
    h, w = imgsz, imgsz  # 新尺寸

    # ============ 画 GT ============
    gt_img = img.copy()
    if os.path.exists(label_path):
        with open(label_path, 'r') as f:
            for idx, line in enumerate(f):
                parts = line.strip().split()
                cls_id = int(parts[0])
                # YOLO Seg 标签格式: cls x y w h x1 y1 x2 y2 ...
                poly = np.array(parts[1:], dtype=float).reshape(-1, 2)
                # 先按原图像素算，再等比例映射到新尺寸
                poly[:, 0] *= w0
                poly[:, 1] *= h0
                poly[:, 0] = poly[:, 0] * w / w0
                poly[:, 1] = poly[:, 1] * h / h0
                poly = poly.astype(int)

                color = colors[idx % len(colors)]
                cv2.polylines(gt_img, [poly], True, color, thinckness)  # 2
                cv2.putText(gt_img, f"{class_names[cls_id]}",
                            tuple(poly[0]), cv2.FONT_HERSHEY_SIMPLEX, 0.3, color, thinckness)  #

    # ============ 画 Pred ============
    pred_img = img.copy()

    results = model(img, conf=0.1, iou=0.4, verbose=False, imgsz=imgsz, agnostic_nms=True, device=0)[0]  # 推理参数设置
    if results.masks is not None:
        for idx, (mask_xy, cls_id, conf) in enumerate(zip(results.masks.xy,
                                                         results.boxes.cls,
                                                         results.boxes.conf)):
            poly = np.array(mask_xy, dtype=np.int32)
            color = colors[idx % len(colors)]
            cv2.polylines(pred_img, [poly], True, color, thinckness)
            cv2.putText(pred_img, f"{class_names[int(cls_id)]} {conf:.2f}",
                        tuple(poly[0]), cv2.FONT_HERSHEY_SIMPLEX, 0.3, color, thinckness)

    # ============ 拼接图像 ============
    combined = cv2.hconcat([gt_img, pred_img])

    # ============ 保存 ============
    save_path = os.path.join(save_dir, img_name)
    cv2.imwrite(save_path, combined)

print(f"✅ 对比图已保存到: {save_dir}")