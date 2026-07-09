# -*- coding: utf-8 -*-
# @Author      : huanghany
# @File        : predict_video.py
# @Create      : 2025/12/30-15:18
# @Contact     : huanghanyang345@163.com
# @Copyright   : Copyright (c) 2025, Huayi Robot Inc. All Rights Reserved.
# @Description : 推理视频 逐帧保存结果

import cv2
import os
import random
import numpy as np
import torch
import torch.nn.functional as F
from ultralytics import YOLO

video_path = "/home/huanghanyang/Datasets/strawberry/other/ai_general/ai_video_2.mp4"
save_dir   = "/home/huanghanyang/Project/ultralytics/runs/predict/frame_2"
os.makedirs(save_dir, exist_ok=True)

model_path = "/home/huanghanyang/Project/ultralytics/runs/segment/train_strawberrystem_yolov8l_v3/weights/strawberry_stem_yolov8l_640_640_0926_v3.pt"
model = YOLO(model_path)

cap = cv2.VideoCapture(video_path)
frame_id = 0

while True:
    ret, frame = cap.read()
    if not ret:
        break
    frame_id += 1

    h, w = frame.shape[:2]

    # YOLO 推理（单帧）
    results = model.predict(source=frame, verbose=False,
                            conf=0.25, iou=0.3, agnostic_nms=True,)
    r = results[0]

    overlay = frame.copy()

    if r.masks is not None:
        # r.masks.data: [N, Hm, Wm] (tensor)
        masks_tensor = r.masks.data  # torch.Size([N, Hm, Wm])
        num_inst = masks_tensor.shape[0]

        # --- 1) 插值到原图大小 ---
        # 先加一个通道维度: [N, 1, Hm, Wm]
        masks_tensor = masks_tensor.unsqueeze(1)

        # 用最近邻插值放大/缩小到原图尺寸 [N, 1, H, W]
        masks_resized = F.interpolate(
            masks_tensor,
            size=(h, w),
            mode='nearest'
        )

        # 去掉通道维度 -> [N, H, W]
        masks_resized = masks_resized.squeeze(1).cpu().numpy()

        for i in range(num_inst):
            mask = masks_resized[i]  # [H, W]

            # mask 可能是 0/1，也可能是浮点数，按 >0.5 取前景
            m = mask > 0.5
            if not m.any():
                continue  # 该实例没有有效区域就跳过

            # 为第 i 个实例生成随机颜色 (BGR)
            color = np.array([
                random.randint(0, 255),
                random.randint(0, 255),
                random.randint(0, 255)
            ], dtype=np.uint8)

            # --- 2) 在 overlay 上用布尔掩码上色 ---
            overlay[m] = color

        # --- 3) 半透明融合 ---
        alpha = 0.8
        vis = cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0)
    else:
        vis = frame

    save_path = os.path.join(save_dir, f"frame_{frame_id:06d}.jpg")
    cv2.imwrite(save_path, vis)

cap.release()
print("done")