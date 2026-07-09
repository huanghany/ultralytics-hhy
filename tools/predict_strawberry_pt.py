import argparse
import os
import cv2
import numpy as np
from ultralytics import YOLO
import random

# ========== 工具函数 ==========
def random_colors(num_colors=50, seed=42):
    random.seed(seed)
    return [(random.randint(0,255), random.randint(0,255), random.randint(0,255)) for _ in range(num_colors)]

def letterbox(img, new_shape=(640,640), color=(114,114,114)):
    """YOLO风格保持比例 + padding 到指定尺寸"""
    shape = img.shape[:2]  # (h,w)
    r = min(new_shape[0]/shape[0], new_shape[1]/shape[1])
    new_unpad = (int(round(shape[1]*r)), int(round(shape[0]*r)))
    dw = new_shape[1] - new_unpad[0]
    dh = new_shape[0] - new_unpad[1]
    dw /= 2
    dh /= 2

    img_resized = cv2.resize(img, new_unpad, interpolation=cv2.INTER_LINEAR)
    top, bottom = int(round(dh - 0.1)), int(round(dh + 0.1))
    left, right = int(round(dw - 0.1)), int(round(dw + 0.1))
    img_padded = cv2.copyMakeBorder(img_resized, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color)
    return img_padded, r, (left, top)

def remove_letterbox_mask(mask, orig_shape, ratio, pad):
    """反映射 mask 回原图尺寸"""
    # 去掉 padding
    left, top = pad
    h, w = mask.shape
    mask_no_pad = mask[top:h - top, left:w - left]
    # resize 回原图
    mask_orig = cv2.resize(mask_no_pad, (orig_shape[1], orig_shape[0]), interpolation=cv2.INTER_NEAREST)
    return mask_orig

def remove_letterbox_box(box, ratio, pad):
    """反映射 bbox 回原图尺寸"""
    left, top = pad
    box[0] -= left
    box[1] -= top
    box[2] -= left
    box[3] -= top
    box /= ratio
    return box

def draw_mask_with_contours(image, mask, color):
    """绘制半透明掩码和轮廓"""
    overlay = image.copy()
    # overlay[mask > 0] = color
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(overlay, contours, -1, color, 3)
    return overlay

# ========== 主推理函数 ==========
def process_image(model, image_path, save_path, imgsz=640, conf=0.3, iou=0.4):
    img_origin = cv2.imread(image_path)
    if img_origin is None:
        print(f"❌ 无法读取图片: {image_path}")
        return

    orig_shape = img_origin.shape[:2]  # (h,w)
    colors = random_colors(200)

    # letterbox 进入模型
    img_in, ratio, pad = letterbox(img_origin, new_shape=(imgsz, imgsz))
    results = model(img_in, conf=conf, iou=iou, imgsz=imgsz, verbose=False,  agnostic_nms=True)[0]

    vis_img = img_origin.copy()
    class_names = model.names

    # 绘制 segmentation mask
    if results.masks is not None:
        masks = results.masks.data.cpu().numpy()
        for idx, (mask, cls_id, conf_val) in enumerate(zip(masks, results.boxes.cls, results.boxes.conf)):
            mask_bin = (mask > 0.5).astype(np.uint8)
            # 反映射回原图
            mask_orig = remove_letterbox_mask(mask_bin, orig_shape, ratio, pad)
            color = colors[int(idx) % len(colors)]
            vis_img = draw_mask_with_contours(vis_img, mask_orig, color)
            # 绘制 bbox
            box = results.boxes.xyxy[idx].cpu().numpy()
            box = remove_letterbox_box(box.copy(), ratio, pad).astype(int)
            cv2.putText(vis_img, f"{class_names[int(cls_id)]} {conf_val:.2f}",
                        (box[0], box[1] - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

    cv2.imwrite(save_path, vis_img)
    print(f"✅ 保存推理可视化结果: {save_path}")

def main():
    parser = argparse.ArgumentParser(description="YOLO 推理可视化")
    parser.add_argument("--model", type=str, default="/home/huanghanyang/Project/ultralytics/runs/segment/v7_1/weights/best.pt", help="模型权重路径")
    parser.add_argument("--source", type=str, default="/home/huanghanyang/Datasets/strawberry/other/20260213_hhy_pic_01_resize", help="图片或文件夹路径")
    parser.add_argument("--save-dir", type=str, default="../runs/predict/shanxing_20260213_resize_v7_1", help="保存可视化结果目录")
    parser.add_argument("--imgsz", type=int, default=640, help="推理尺寸")
    parser.add_argument("--conf", type=float, default=0.1, help="置信度阈值")
    parser.add_argument("--iou", type=float, default=0.4, help="IOU 阈值")
    args = parser.parse_args()

    os.makedirs(args.save_dir, exist_ok=True)

    # 加载模型
    model = YOLO(args.model)

    # 推理数据源
    if os.path.isfile(args.source):
        save_path = os.path.join(args.save_dir, os.path.basename(args.source))
        process_image(model, args.source, save_path, imgsz=args.imgsz)
    elif os.path.isdir(args.source):
        for img_name in os.listdir(args.source):
            img_path = os.path.join(args.source, img_name)
            save_path = os.path.join(args.save_dir, img_name)
            process_image(model, img_path, save_path, imgsz=args.imgsz)
    else:
        print(f"❌ 输入路径无效: {args.source}")


if __name__ == "__main__":
    main()