# -*- coding: utf-8 -*-
# @Author      : huanghany
# @File        : predict_mask_smooth.py
# @Create      : 2026/1/4-15:25
# @Contact     : huanghanyang345@163.com
# @Copyright   : Copyright (c) 2025, Huayi Robot Inc. All Rights Reserved.
# @Description : 推理后掩码添加平滑处理（test） 对mask处理

import cv2
import numpy as np

from tools.generate_label.predict_smooth import draw_polygons_on_image


def mask_to_clean_polygon(mask_torch, min_area_ratio=0.001, morph_kernel=3,
                          approx_eps_ratio=0.01):
    """
    从 YOLO 的 result.masks.data[i]（torch.Tensor）中：
      1) 二值化
      2) 形态学去噪
      3) 小连通域移除
      4) 提取最大轮廓并 approxPolyDP

    参数：
      mask_torch: torch.Tensor, shape (Hm, Wm)，值在 [0,1]
      min_area_ratio: 相对整个 mask 图的最小面积，太小的连通域会被删除
      morph_kernel: 形态学核大小，3/5 比较常用；0 表示跳过形态学
      approx_eps_ratio: 相对周长的 eps，用于多边形近似

    返回：
      polygon: list[[x, y], ...]，在 mask 坐标系下的点（像素坐标）
               如果没有有效轮廓，返回 []。
    """
    m = mask_torch.detach().cpu().numpy()  # (Hm, Wm)
    Hm, Wm = m.shape

    # 1) 二值化
    m_bin = (m > 0.5).astype(np.uint8) * 255

    # 2) 形态学开运算，去小噪点
    if morph_kernel and morph_kernel > 1:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                           (morph_kernel, morph_kernel))
        m_bin = cv2.morphologyEx(m_bin, cv2.MORPH_OPEN, kernel)

    # 3) 小连通域移除
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(m_bin, connectivity=8)
    # stats: [label, x, y, w, h, area]
    if num_labels <= 1:
        return []

    areas = stats[1:, cv2.CC_STAT_AREA]  # 排除背景
    max_area = areas.max() if len(areas) > 0 else 0
    min_area = max_area * min_area_ratio

    # 构建新的 mask，只保留面积 >= min_area 的区域
    m_clean = np.zeros_like(m_bin)
    for label in range(1, num_labels):
        area = stats[label, cv2.CC_STAT_AREA]
        if area >= min_area:
            m_clean[labels == label] = 255

    # 4) 提取轮廓（只取最大的一个轮廓）
    contours, _ = cv2.findContours(m_clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return []

    # 找最大轮廓
    max_cnt = max(contours, key=cv2.contourArea)
    if len(max_cnt) < 3:
        return []

    # 5) 多边形近似
    peri = cv2.arcLength(max_cnt, True)
    eps = approx_eps_ratio * peri
    approx = cv2.approxPolyDP(max_cnt, eps, True)
    poly = approx.reshape(-1, 2).tolist()   # [[x,y],...]

    return poly

from ultralytics import YOLO
import torch

def mask_to_clean_polygon_from_data(mask_torch, orig_h, orig_w,
                                   min_area_ratio=0.001,
                                   morph_kernel=3,
                                   approx_eps_ratio=0.01):
    """
    从 YOLO 的 result.masks.data[i]（torch.Tensor, Hm x Wm）出发：
      1) resize 到原图大小 (orig_h, orig_w)
      2) 二值化
      3) 形态学去噪
      4) 小连通域移除
      5) 提取最大轮廓并 approxPolyDP

    返回：
      polygon: list[[x, y], ...]，在【原图像素坐标系】下的点
    """
    # 1) resize 到原图大小
    m = mask_torch.detach().cpu().numpy()  # (Hm, Wm)
    m_resized = cv2.resize(m, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)

    # 2) 二值化
    m_bin = (m_resized > 0.5).astype(np.uint8) * 255

    # 3) 形态学开运算，去小噪点
    if morph_kernel and morph_kernel > 1:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                           (morph_kernel, morph_kernel))
        m_bin = cv2.morphologyEx(m_bin, cv2.MORPH_OPEN, kernel)

    # 4) 小连通域移除（在原图尺度上）
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(m_bin, connectivity=8)
    if num_labels <= 1:
        return []

    areas = stats[1:, cv2.CC_STAT_AREA]  # 排除背景
    max_area = areas.max() if len(areas) > 0 else 0
    min_area = max_area * min_area_ratio

    m_clean = np.zeros_like(m_bin)
    for label in range(1, num_labels):
        area = stats[label, cv2.CC_STAT_AREA]
        if area >= min_area:
            m_clean[labels == label] = 255

    # 5) 提取轮廓（只取最大的一个轮廓）
    contours, _ = cv2.findContours(m_clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return []

    max_cnt = max(contours, key=cv2.contourArea)
    if len(max_cnt) < 3:
        return []

    # 6) 多边形近似（直接在原图坐标系下）
    peri = cv2.arcLength(max_cnt, True)
    eps = approx_eps_ratio * peri
    approx = cv2.approxPolyDP(max_cnt, eps, True)
    poly = approx.reshape(-1, 2).tolist()  # [[x,y],...]

    return poly

def get_letterbox_params(orig_w, orig_h, net_w, net_h):
    """
    模拟 YOLO 的 letterbox，返回:
        r: 缩放比例
        new_w, new_h: 缩放后的尺寸
        left, top: padding 左、上 (右和下通常与其相等或相差1像素)
    """
    r = min(net_w / orig_w, net_h / orig_h)
    new_w, new_h = int(round(orig_w * r)), int(round(orig_h * r))

    # padding 宽高
    pad_w = net_w - new_w
    pad_h = net_h - new_h

    left = pad_w // 2
    top  = pad_h // 2
    # right = pad_w - left
    # bottom = pad_h - top

    return r, new_w, new_h, left, top

def mask_to_clean_polygon_from_data_letterbox(
    mask_torch,
    orig_h, orig_w,
    net_h, net_w,
    min_area_ratio=0.001,
    morph_kernel=3,
    approx_eps_ratio=0.01,
):
    """
    从 YOLO 的 result.masks.data[i]（torch.Tensor, Hm x Wm）出发：
      - 假设它是在 letterbox 后的网络输入尺度 (net_h, net_w) 上。
      - 不对其整体 resize 到原图，而是：
        1) 在 (net_h, net_w) 上做二值化 + 形态学 + 连通域清理
        2) 在 (net_h, net_w) 上提轮廓并 approxPolyDP
        3) 再按 letterbox 参数去 padding & 反缩放到原图坐标系

    返回：
      polygon: list[[x, y], ...]，在【原图像素坐标系】下的点
    """
    import cv2
    import numpy as np

    # 1) 先把 mask_torch 调整/确认成 (net_h, net_w)
    m = mask_torch.detach().cpu().numpy()  # (Hm, Wm)
    Hm, Wm = m.shape

    if (Hm, Wm) != (net_h, net_w):
        # 只在必要时做一次 resize 到网络输入大小
        m = cv2.resize(m, (net_w, net_h), interpolation=cv2.INTER_LINEAR)

    # 2) 二值化
    m_bin = (m > 0.5).astype(np.uint8) * 255

    # 3) 形态学开运算，去小噪点（在 letterbox 尺度）
    if morph_kernel and morph_kernel > 1:
        kernel = cv2.getStructuringElement(
            cv2.MORPH_ELLIPSE, (morph_kernel, morph_kernel)
        )
        m_bin = cv2.morphologyEx(m_bin, cv2.MORPH_OPEN, kernel)

    # 4) 小连通域移除（在 letterbox 尺度上）
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(
        m_bin, connectivity=8
    )
    if num_labels <= 1:
        return []

    areas = stats[1:, cv2.CC_STAT_AREA]  # 排除背景
    max_area = areas.max() if len(areas) > 0 else 0
    min_area = max_area * min_area_ratio

    m_clean = np.zeros_like(m_bin)
    for label in range(1, num_labels):
        area = stats[label, cv2.CC_STAT_AREA]
        if area >= min_area:
            m_clean[labels == label] = 255

    # 5) 在 letterbox 尺度上提轮廓
    contours, _ = cv2.findContours(
        m_clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    if not contours:
        return []

    max_cnt = max(contours, key=cv2.contourArea)
    if len(max_cnt) < 3:
        return []

    # 6) 多边形近似（仍在 letterbox 坐标）
    peri = cv2.arcLength(max_cnt, True)
    eps = approx_eps_ratio * peri
    approx = cv2.approxPolyDP(max_cnt, eps, True)  # (N,1,2)
    pts_lb = approx.reshape(-1, 2).astype(np.float32)  # [[x_lb, y_lb], ...]

    # 7) 反 letterbox：去 padding + 反缩放
    r, new_w, new_h, left, top = get_letterbox_params(orig_w, orig_h, net_w, net_h)

    # 去掉 padding，再除缩放
    pts_orig = []
    for x_lb, y_lb in pts_lb:
        x0 = (x_lb - left) / r
        y0 = (y_lb - top) / r
        # 限制在原图边界内
        x0 = max(0, min(orig_w - 1, x0))
        y0 = max(0, min(orig_h - 1, y0))
        pts_orig.append([float(x0), float(y0)])

    return pts_orig

def main():
    model_path = "/home/huanghanyang/Project/ultralytics/runs/segment/train_strawberrystem_yolov8m_v3/weights/strawberry_stem_yolov8m_384_384_0926_v3.pt"
    image_path = "/home/huanghanyang/Datasets/strawberry/20251208-144827.png"
    device = 0
    conf_thres = 0.3
    iou_thres = 0.5
    imgsz = 640

    model = YOLO(model_path)
    image_bgr = cv2.imread(image_path)
    h, w = image_bgr.shape[:2]

    results = model.predict(
        source=image_bgr,
        conf=conf_thres,
        iou=iou_thres,
        imgsz=imgsz,
        device=device,
        agnostic_nms=True,
        verbose=False
    )
    result = results[0]

    all_raw_xy_polys = []      # 原始 result.masks.xy[i]
    all_clean_data_polys = []  # 用 result.masks.data 去噪后的轮廓

    if result.masks is None:
        print("No masks detected.")
    else:
        masks_data = result.masks.data  # (N, Hm, Wm)
        Hm, Wm = masks_data.shape[-2:]
        orig_h, orig_w = result.masks.orig_shape  # 通常与 image_bgr 一致

        for i, box in enumerate(result.boxes):
            cls_id = int(box.cls.item())
            conf = float(box.conf.item())
            print(f"Instance {i}: cls={cls_id}, conf={conf:.3f}")

            # 1) 原始 polygon（YOLO 自带）
            raw_xy = result.masks.xy[i].tolist()
            all_raw_xy_polys.append(raw_xy)

            # 2) 用 data 去噪 + 重新提轮廓（注意这里改用新的函数）
            mask_i = masks_data[i]  # (Hm, Wm), torch.Tensor

            poly_orig = mask_to_clean_polygon_from_data(
                mask_i,
                orig_h=orig_h,
                orig_w=orig_w,
                min_area_ratio=0.01,  # 只保留最大连通域的 >=1% 面积，可以按需要调
                morph_kernel=1,  # 1 相当于不做形态学；想增强去噪可改 3/5
                approx_eps_ratio=0.005
            )

            if len(poly_orig) == 0:
                continue
            print("image_bgr.shape:", image_bgr.shape[:2])
            print("result.masks.orig_shape:", result.masks.orig_shape)
            all_clean_data_polys.append(poly_orig)

    # ===== 可视化原始 vs mask.data 去噪后的多边形 =====
    img_raw = draw_polygons_on_image(image_bgr, all_raw_xy_polys, color=(0, 0, 255), thickness=2)
    img_clean = draw_polygons_on_image(image_bgr, all_clean_data_polys, color=(0, 255, 0), thickness=2)

    img_raw_rgb = cv2.cvtColor(img_raw, cv2.COLOR_BGR2RGB)
    img_clean_rgb = cv2.cvtColor(img_clean, cv2.COLOR_BGR2RGB)

    import matplotlib.pyplot as plt
    plt.figure(figsize=(12, 6))
    plt.subplot(1, 2, 1)
    plt.title("Original xy polygons (red)")
    plt.imshow(img_raw_rgb)
    plt.axis("off")

    plt.subplot(1, 2, 2)
    plt.title("Polygons from masks.data (green, denoised)")
    plt.imshow(img_clean_rgb)
    plt.axis("off")
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    main()
