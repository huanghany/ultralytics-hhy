from ultralytics import YOLO
import cv2
import os
import numpy as np
import random

# 生成固定颜色映射
def random_colors(num_colors=50, seed=42):
    random.seed(seed)
    return [(random.randint(0,255), random.randint(0,255), random.randint(0,255)) for _ in range(num_colors)]

# 模型路径
# model1 = YOLO('/home/huanghanyang/Project/ultralytics/runs/segment/train_strawberrystem_6cls_v2/weights/best.pt')  # v1l
# model2 = YOLO('/home/huanghanyang/Project/ultralytics/models/yolov8x_bestmodel_1class_ripe_stem_seg_416_416.pt')  # old
# model1 = YOLO('/home/huanghanyang/Project/ultralytics/runs/segment/train_stem_yolov8x_datasets2_2/weights/stem_yolov8x_datasets2_2_640_640.pt')  #
# model2 = YOLO('/home/huanghanyang/Project/ultralytics/runs/segment/train_yolov8l_strawberrystem_6cls_v2/weights/best.pt')  # v2l
model1 = YOLO('/home/huanghanyang/Project/ultralytics/runs/segment/train_strawberrystem_yolov8l_v3/weights/strawberry_stem_yolov8l_640_640_0926_v3.pt')  #
model2 = YOLO('/home/huanghanyang/Project/DinoV3-YOLO-Segment/runs/segment/strawberry_v1_yolov12l-seg-dino3-pop3_vitl16_distilled/weights/yolov12l_dinop0p3_v1.pt')  # v2l
# 数据集路径
images_dir = '/home/huanghanyang/Datasets/stawberry/strawberry_stem_6cls_datasets_v2_1/test/images'
labels_dir = '/home/huanghanyang/Datasets/stawberry/strawberry_stem_6cls_datasets_v2_1/test/labels'

# 输出路径
# save_dir = '../runs/stem_v2_model_compare_val'
save_dir = '../runs/test_result/stem_v3_dino_compare'
os.makedirs(save_dir, exist_ok=True)

# 推理图片尺寸
imgsz = 640
imgsz1 = 640
imgsz2 = 640

# 类别名（假设两个模型类别名一致）
class_names = model1.names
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
    h, w = imgsz, imgsz

    # ========= 画 Ground Truth =========
    gt_img = img.copy()
    if os.path.exists(label_path):
        with open(label_path, 'r') as f:
            for idx, line in enumerate(f):
                parts = line.strip().split()
                cls_id = int(parts[0])
                # YOLO Seg 格式：cls x y w h x1 y1 ...
                poly = np.array(parts[1:], dtype=float).reshape(-1, 2)
                poly[:, 0] *= w0
                poly[:, 1] *= h0
                poly[:, 0] = poly[:, 0] * w / w0
                poly[:, 1] = poly[:, 1] * h / h0
                poly = poly.astype(int)

                color = colors[idx % len(colors)]
                cv2.polylines(gt_img, [poly], True, color, 2)
                cv2.putText(gt_img, f"{class_names[cls_id]}",
                            tuple(poly[0]), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    # ========= 模型 1 推理 =========
    pred_img1 = img.copy()
    results1 = model1(img, conf=0.1, iou=0.4,
                      verbose=False, imgsz=imgsz1, agnostic_nms=True, device=1)[0]
    if results1.masks is not None:
        for idx, (mask_xy, cls_id, conf) in enumerate(zip(results1.masks.xy,
                                                          results1.boxes.cls,
                                                          results1.boxes.conf)):
            poly = np.array(mask_xy, dtype=np.int32)
            color = colors[idx % len(colors)]
            cv2.polylines(pred_img1, [poly], True, color, 2)
            cv2.putText(pred_img1, f"{class_names[int(cls_id)]} {conf:.2f}",
                        tuple(poly[0]), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    # ========= 模型 2 推理 =========
    pred_img2 = img.copy()
    results2 = model2(img, conf=0.1, iou=0.4,
                      # verbose=False, imgsz=imgsz, agnostic_nms=True, device=1)[0]
                      verbose=False, imgsz=imgsz2, agnostic_nms=True, device=1)[0]
    if results2.masks is not None:
        for idx, (mask_xy, cls_id, conf) in enumerate(zip(results2.masks.xy,
                                                          results2.boxes.cls,
                                                          results2.boxes.conf)):
            poly = np.array(mask_xy, dtype=np.int32)
            color = colors[idx % len(colors)]
            cv2.polylines(pred_img2, [poly], True, color, 2)
            cv2.putText(pred_img2, f"{class_names[int(cls_id)]} {conf:.2f}",
                        tuple(poly[0]), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    # ========= 拼接并保存 =========
    combined = cv2.hconcat([gt_img, pred_img1, pred_img2])
    save_path = os.path.join(save_dir, img_name)
    cv2.imwrite(save_path, combined)

print(f"✅ 模型对比图已保存到: {save_dir}")