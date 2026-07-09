# -*- coding: utf-8 -*-
# @Author      : huanghany
# @File        : predict_smooth.py
# @Create      : 2025/12/31-09:56
# @Contact     : huanghanyang345@163.com
# @Copyright   : Copyright (c) 2025, Huayi Robot Inc. All Rights Reserved.
# @Description : 将推理后掩码添加平滑处理（test）
import os
import cv2
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt

from ultralytics import YOLO


def smooth_polygon(points, smooth_window=0, approx_eps_ratio=0.01):
    """
    points: list[[x, y], ...]  图像坐标系下的多边形点
    smooth_window: 滑动平均窗口大小，0 表示不用滑动平均，只用 approxPolyDP
    approx_eps_ratio: 多边形近似 epsilon/周长 比例，越大越平滑，但形状损失越大
    """
    if len(points) < 3:
        return points

    cnt = np.array(points, dtype=np.float32).reshape(-1, 1, 2)

    # 1) 可选：对坐标做滑动平均平滑（环状）
    if smooth_window and smooth_window > 1 and len(points) > smooth_window:
        k = smooth_window
        pts = cnt[:, 0, :]  # (N, 2)
        extended = np.concatenate([pts[-k//2:], pts, pts[:k//2]], axis=0)
        kernel = np.ones(k, dtype=np.float32) / k
        xs = np.convolve(extended[:, 0], kernel, mode='valid')
        ys = np.convolve(extended[:, 1], kernel, mode='valid')
        smoothed = np.stack([xs, ys], axis=-1)
        smoothed = smoothed[k//2:-k//2]
        cnt = smoothed.reshape(-1, 1, 2)

    # 2) 用 approxPolyDP 做多边形近似，让边缘更规整
    peri = cv2.arcLength(cnt, True)
    eps = approx_eps_ratio * peri
    approx = cv2.approxPolyDP(cnt, eps, True)

    approx = approx.reshape(-1, 2).tolist()
    return approx


def draw_polygons_on_image(image_bgr, polygons, color=(0, 255, 0), thickness=2):
    """
    在 BGR 图像上画多边形
    polygons: list of list[[x, y], ...]
    """
    img = image_bgr.copy()
    for poly in polygons:
        if len(poly) < 2:
            continue
        pts = np.array(poly, dtype=np.int32).reshape(-1, 1, 2)
        cv2.polylines(img, [pts], isClosed=True, color=color, thickness=thickness)
    return img

def smooth_polygon_soft(points, smooth_window=5, approx_eps_px=2.0):
    """
    温和版平滑：
      1) 环状滑动平均去锯齿
      2) 用固定像素级 epsilon 做一次轻量 approxPolyDP

    points: list[[x, y], ...]
    smooth_window: 滑动平均窗口，奇数，5/7 较常用
    approx_eps_px: approxPolyDP 的 epsilon（像素），1~3 一般比较安全
    """
    if len(points) < 3:
        return points

    pts = np.array(points, dtype=np.float32)  # (N, 2)
    N = len(pts)
    if N < smooth_window or smooth_window < 2:
        # 点太少或窗口太小，直接做一次很小 eps 的 approx 即可
        cnt = pts.reshape(-1, 1, 2)
        eps = max(0.5, approx_eps_px)
        approx = cv2.approxPolyDP(cnt, eps, True)
        return approx.reshape(-1, 2).tolist()

    # 1) 环状扩展 + 滑动平均
    k = smooth_window
    half = k // 2
    extended = np.concatenate([pts[-half:], pts, pts[:half]], axis=0)  # (N + k-1, 2)
    kernel = np.ones(k, dtype=np.float32) / k

    xs = np.convolve(extended[:, 0], kernel, mode='valid')
    ys = np.convolve(extended[:, 1], kernel, mode='valid')
    smoothed = np.stack([xs, ys], axis=-1)  # (N, 2)

    # 2) 轻量 approxPolyDP（固定像素级 eps）
    cnt = smoothed.reshape(-1, 1, 2)
    eps = max(0.5, approx_eps_px)
    approx = cv2.approxPolyDP(cnt, eps, True)
    approx = approx.reshape(-1, 2).tolist()
    return approx

def main():
    # ===== 1. 配置 =====
    model_path = "/runs/segment/train_strawberrystem_yolov8m_v3/weights/strawberry_stem_yolov8m_384_384_0926_v3.pt"
    image_path = "/home/huanghanyang/Datasets/strawberry/20251208-144827.png"  # TODO: 换成你的测试图片
    device = 0   # GPU:0，如果没有 GPU 就改成 "cpu"
    conf_thres = 0.3
    iou_thres = 0.5
    imgsz = 640

    # 平滑参数（你重点要调的）
    SMOOTH_WINDOW = 3          # 0/3/5 等
    APPROX_EPS_RATIO = 0.008    # 0.005 ~ 0.02 之间调

    # ===== 2. 加载模型 & 图像 =====
    model = YOLO(model_path)
    image_bgr = cv2.imread(image_path)
    if image_bgr is None:
        raise FileNotFoundError(f"Image not found: {image_path}")
    h, w = image_bgr.shape[:2]

    # ===== 3. 推理 =====
    results = model.predict(
        source=image_bgr,
        conf=conf_thres,
        iou=iou_thres,
        imgsz=imgsz,
        device=device,
        verbose=False
    )

    result = results[0]  # 一张图
    print(result)
    print("masks:", result.masks)
    print("boxes:", result.boxes)

    all_raw_polys = []      # 原始多边形
    all_smooth_polys = []   # 平滑后的多边形

    if result.masks is None:
        print("No masks detected.")
    else:
        for i, box in enumerate(result.boxes):
            cls_id = int(box.cls.item())
            conf = float(box.conf.item())
            print(f"Instance {i}: cls={cls_id}, conf={conf:.3f}")

            # 注意：result.masks.xy 是一个 list，每个元素是 (N_i, 2) 的 numpy 数组
            xy = result.masks.xy[i].tolist()  # [[x1,y1], [x2,y2], ...]

            # 原始 polygon
            all_raw_polys.append(xy)

            # 平滑 polygon
            # xy_smooth = smooth_polygon(
            #     xy,
            #     smooth_window=SMOOTH_WINDOW,
            #     approx_eps_ratio=APPROX_EPS_RATIO
            # )
            # 改成：
            xy_smooth = smooth_polygon_soft(
                xy,
                smooth_window=5,  # 先用 5，后续你可以改 3/7 看效果
                approx_eps_px=1.0  # 1.0~2.0 之间调
            )
            all_smooth_polys.append(xy_smooth)


    # ===== 4. 可视化：原始 vs 平滑 =====
    img_raw = draw_polygons_on_image(image_bgr, all_raw_polys, color=(0, 0, 255), thickness=2)      # 红色原始
    img_smooth = draw_polygons_on_image(image_bgr, all_smooth_polys, color=(0, 255, 0), thickness=2)  # 绿色平滑

    # 组合显示
    img_raw_rgb = cv2.cvtColor(img_raw, cv2.COLOR_BGR2RGB)
    img_smooth_rgb = cv2.cvtColor(img_smooth, cv2.COLOR_BGR2RGB)

    plt.figure(figsize=(12, 6))
    plt.subplot(1, 2, 1)
    plt.title("Original polygons (red)")
    plt.imshow(img_raw_rgb)
    plt.axis("off")

    plt.subplot(1, 2, 2)
    plt.title(f"Smoothed polygons (green)\nwindow={SMOOTH_WINDOW}, eps_ratio={APPROX_EPS_RATIO}")
    plt.imshow(img_smooth_rgb)
    plt.axis("off")

    plt.tight_layout()
    plt.show()

    # ===== 5. 可选：保存到文件方便对比 =====
    # out_dir = "./yolo_seg_smooth_vis"
    # os.makedirs(out_dir, exist_ok=True)
    # cv2.imwrite(os.path.join(out_dir, "original_polygons.jpg"), img_raw)
    # cv2.imwrite(os.path.join(out_dir, "smoothed_polygons.jpg"), img_smooth)
    # print(f"Saved visualization to {out_dir}")


if __name__ == "__main__":
    main()