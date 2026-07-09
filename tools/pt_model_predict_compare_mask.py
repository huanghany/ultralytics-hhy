from ultralytics import YOLO
import cv2
import os
import numpy as np
import random

# ======== 可选参数 ========
save_original_size = False  # True：保存原图尺寸，False：保持推理尺寸

# ======== 工具函数 ========
def random_colors(num_colors=50, seed=42):
    """生成可重复使用的固定颜色列表"""
    random.seed(seed)
    return [(random.randint(0,255), random.randint(0,255), random.randint(0,255)) for _ in range(num_colors)]

def draw_mask_with_contours(image, mask, color, alpha=0.4):
    """绘制半透明彩色掩码 + 边缘轮廓"""
    overlay = image.copy()
    # overlay[mask > 0] = color
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(image, contours, -1, color, 2)
    return image, contours

def letterbox(img, new_shape=(640,640), color=(114,114,114)):
    """YOLO风格保持比例padding到指定尺寸"""
    shape = img.shape[:2]  # (h,w)
    r = min(new_shape[0]/shape[0], new_shape[1]/shape[1])
    new_unpad = (int(round(shape[1]*r)), int(round(shape[0]*r)))
    dw = new_shape[1] - new_unpad[0]
    dh = new_shape[0] - new_unpad[1]
    dw /= 2
    dh /= 2
    img = cv2.resize(img, new_unpad, interpolation=cv2.INTER_LINEAR)
    top, bottom = int(round(dh-0.1)), int(round(dh+0.1))
    left, right = int(round(dw-0.1)), int(round(dw+0.1))
    img = cv2.copyMakeBorder(img, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)
    return img, r, (left, top)

# ======== 模型加载 ========


# model1_path = '/home/huanghanyang/Project/ultralytics/runs/segment/train_strawberrystem_yolov8l_v4_0/weights/strawberry_stem_yolov8l_640_640_0106_v4.pt'
# model1_path = '/home/huanghanyang/Project/ultralytics/runs/segment/train_strawberrystem_yolov8l_v4_0_default/weights/strawberry_stem_yolov8l_640_640_0106_v4_0_1.pt'
# model1_path = '/home/huanghanyang/Project/ultralytics/runs/segment/v6_0/weights/best.pt'
model1_path = '/home/huanghanyang/Project/ultralytics/runs/segment/v8_0/weights/best.pt'

# model2_path = '/home/huanghanyang/Project/ultralytics/runs/segment/v5_0/weights/best.pt'
# model2_path = '/home/huanghanyang/Project/ultralytics/runs/segment/v7_0_1/weights/best.pt'
model2_path = '/home/huanghanyang/Project/ultralytics/runs/segment/v8_1/weights/best.pt'

model1 = YOLO(model1_path)
has_model2 = os.path.exists(model2_path)
if has_model2:
    # from inference_ours import YOLOSegmentationInference
    # model2 = YOLOSegmentationInference(
    #     weights=model2_path,
    #     conf=0.1,
    #     iou=0.4,
    #     imgsz=640,
    #     device=1,
    #     verbose=False,
    # )
    model2 = YOLO(model2_path)
else:
    print(f"⚠️ 未找到模型2路径: {model2_path}，将只进行模型1对比")

# 数据路径
images_dir = '/home/huanghanyang/Datasets/strawberry/strawberry_stem_datasets_v8_0_cls6/test/images'
labels_dir = '/home/huanghanyang/Datasets/strawberry/strawberry_stem_datasets_v8_0_cls6/test/labels'

# images_dir = '/home/huanghanyang/Project/pick_point_evalution/data/project-105/images'
# labels_dir = '/home/huanghanyang/Project/pick_point_evalution/data/project-105/labels'

title_text = f"label -- v8_0 -- v8_1" if has_model2 else f"label -- "
# save_dir = '../runs/test_result/stem-v4_1'
save_dir = '../runs/test_result/compare_v8_0-v8_1'
os.makedirs(save_dir, exist_ok=True)

# 推理尺寸
imgsz = 640
class_names = model1.names
colors = random_colors(200)

# ======== 遍历测试集 ========
for img_name in os.listdir(images_dir):
    img_path = os.path.join(images_dir, img_name)
    label_path = os.path.join(labels_dir, img_name.rsplit('.', 1)[0] + '.txt')

    img_origin = cv2.imread(img_path)
    if img_origin is None:
        continue

    orig_shape = img_origin.shape[:2]  # 原图尺寸 (h,w)
    img_in, r, pad = letterbox(img_origin, new_shape=(imgsz, imgsz))

    # ========= 绘制 GT（用padding后的坐标） =========
    gt_img = img_in.copy()
    if os.path.exists(label_path):
        with open(label_path, 'r') as f:
            for idx, line in enumerate(f):
                parts = line.strip().split()
                cls_id = int(parts[0])
                poly = np.array(parts[1:], dtype=float).reshape(-1, 2)  # 归一化坐标
                # 转换到原图像素坐标
                poly[:, 0] *= orig_shape[1]
                poly[:, 1] *= orig_shape[0]
                # 应用缩放+padding
                poly[:, 0] = poly[:, 0] * r + pad[0]
                poly[:, 1] = poly[:, 1] * r + pad[1]
                poly = poly.astype(np.int32)
                mask_tmp = np.zeros((imgsz, imgsz), dtype=np.uint8)
                cv2.fillPoly(mask_tmp, [poly], 1)
                color = colors[idx % len(colors)]
                gt_img, _ = draw_mask_with_contours(gt_img, mask_tmp, color)

    # ========= 模型 1 推理 =========
    pred_img1 = img_in.copy()
    results1 = model1(img_in, conf=0.1, iou=0.4, verbose=False, imgsz=imgsz, agnostic_nms=True, device=1)[0]
    if results1.masks is not None:
        masks1 = results1.masks.data.cpu().numpy()
        for idx, (mask, cls_id, conf) in enumerate(zip(masks1, results1.boxes.cls, results1.boxes.conf)):
            color = colors[idx % len(colors)]
            pred_img1, contours = draw_mask_with_contours(pred_img1, mask > 0.5, color)
            if contours:
                x_min, y_min = np.min(contours[0][:,0,0]), np.min(contours[0][:,0,1])
                cv2.putText(pred_img1, f"{class_names[int(cls_id)]} {conf:.2f}",
                            (x_min, y_min-5), cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)

    # ========= 模型 2 推理（如果存在） =========
    if has_model2:
        pred_img2 = img_in.copy()
        # results2 = model2.predict_single(source=img_in, save=False)[0]  # dino
        results2 = model2(img_in, conf=0.1, iou=0.4, verbose=False, imgsz=imgsz, agnostic_nms=True, device=1)[0]
        if results2.masks is not None:
            masks2 = results2.masks.data.cpu().numpy()
            for idx, (mask, cls_id, conf) in enumerate(zip(masks2, results2.boxes.cls, results2.boxes.conf)):
                color = colors[idx % len(colors)]
                pred_img2, contours = draw_mask_with_contours(pred_img2, mask > 0.5, color)
                if contours:
                    x_min, y_min = np.min(contours[0][:,0,0]), np.min(contours[0][:,0,1])
                    cv2.putText(pred_img2, f"{class_names[int(cls_id)]} {conf:.2f}",
                                (x_min, y_min-5), cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)

    # ========= 拼接 =========
    if has_model2:
        combined = cv2.hconcat([gt_img, pred_img1, pred_img2])
    else:
        combined = cv2.hconcat([gt_img, pred_img1])

    # ======= 在顶部添加标题 =======
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 1.0
    thickness = 2
    title_color = (255, 255, 255)

    # 计算文字大小，用于居中
    (text_w, text_h), _ = cv2.getTextSize(title_text, font, font_scale, thickness)

    title_height = text_h + 20  # 顶部留白
    # 创建顶部标题区域（黑色背景条）
    title_bar = np.zeros((title_height, combined.shape[1], 3), dtype=np.uint8)

    # 将标题放在居中位置
    text_x = (combined.shape[1] - text_w) // 2
    text_y = title_height - 10
    cv2.putText(title_bar, title_text, (text_x, text_y),
                font, font_scale, title_color, thickness, cv2.LINE_AA)

    # 拼接标题与图像
    combined = cv2.vconcat([title_bar, combined])

    # 如果需要原图大小输出
    if save_original_size:
        combined = cv2.resize(combined, (orig_shape[1] * combined.shape[1] // imgsz, orig_shape[0]))

    save_path = os.path.join(save_dir, img_name)
    cv2.imwrite(save_path, combined)

print(f"✅ 模型对比图已保存到: {save_dir}")