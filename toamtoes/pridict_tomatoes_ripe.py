# -*- coding: utf-8 -*-
# @Author      : huanghany
# @File        : predict_and_classify_video_cn.py
# @Create      : 2025/6/26
# @Contact     : huanghanyang345@163.com
# @Copyright   : Copyright (c) 2025, Huayi Robot Inc. All Rights Reserved.
# @Description : 本脚本使用YOLOv8对视频进行分割，并对每一个检测到的番茄，
#                在HSV色彩空间中分析其分割掩码，以分类其成熟度。
#                最终结果通过在每个番茄上叠加不同颜色的半透明掩码，
#                并将量化的“红色占比”作为标签，实时显示在输出视频上。

import argparse
import os

import cv2
import numpy as np
from tqdm import tqdm
from ultralytics import YOLO


def classify_ripeness(hist_h, mean_s, mean_v):
    """根据番茄的HSV特征对其成熟度进行分类，并返回红色占比。

    Args:
        hist_h (np.ndarray): H通道的直方图，大小为 [180, 1]。
        mean_s (float): 掩码区域内S (饱和度) 通道的平均值。
        mean_v (float): 掩码区域内V (明度) 通道的平均值。

    Returns:
        tuple[str, float]: 一个包含两个元素的元组。
            - str: 成熟度分类标签 ("未成熟", "转色中", "成熟", "过熟/坏果", "未知")。
            - float: 红色像素在相关颜色中的占比 (0.0 到 1.0)。如果无法计算，则为-1.0。
    """
    # 计算红色范围内的像素总数 (H通道在0-15和165-179)
    red_pixels = (np.sum(hist_h[0:16]) +
                  np.sum(hist_h[165:180]))

    # 计算黄绿色范围内的像素总数 (H通道在25-80)
    green_yellow_pixels = np.sum(hist_h[25:81])

    total_relevant_pixels = red_pixels + green_yellow_pixels
    if total_relevant_pixels == 0:
        return "未知", -1.0  # 如果没有足够的颜色信息

    red_ratio = red_pixels / total_relevant_pixels

    # 过熟或坏果通常饱和度(S)和明度(V)较低
    if mean_s < 80 and mean_v < 100:
        return "过熟/坏果", red_ratio

    # 根据红色像素占比进行分类
    if red_ratio > 0.60:
        return "成熟", red_ratio
    if red_ratio < 0.10:
        return "未成熟", red_ratio

    return "转色中", red_ratio


def analyze_video_with_ripeness(model_path, video_path, output_dir,
                                conf_thresh, iou_thresh):
    """处理视频流，进行检测、分割、成熟度分析，并保存结果。

    该函数加载YOLOv8分割模型，逐帧读取输入视频。对于每一帧，它会检测
    并分割出番茄。然后，对每个番茄的掩码区域进行HSV色彩分析，以判断其
    成熟度。最后，将带有半透明彩色掩码、边界框和红色占比标签的可视化结果
    写入新的视频文件，并可选择实时显示处理过程。

    Args:
        model_path (str): YOLOv8分割模型的路径 (.pt 文件)。
        video_path (str): 输入视频文件的路径。
        output_dir (str): 保存处理后视频的目录。
        conf_thresh (float): 对象检测的置信度阈值。
        iou_thresh (float): 用于非极大值抑制(NMS)的IOU阈值。
    """
    # 1. 加载YOLO模型
    print(f"正在从 '{model_path}' 加载模型...")
    try:
        model = YOLO(model_path)
    except Exception as e:
        print(f"加载YOLO模型时出错: {e}")
        return

    # 2. 设置视频输入与输出
    if not os.path.exists(video_path):
        print(f"错误：找不到视频文件 '{video_path}'")
        return

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print("错误：无法打开视频流。")
        return

    # 获取视频属性
    frame_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    frame_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = int(cap.get(cv2.CAP_PROP_FPS))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    # 定义输出视频的路径和写入器
    os.makedirs(output_dir, exist_ok=True)
    video_name, _ = os.path.splitext(os.path.basename(video_path))
    output_filename = f"{video_name}_ripeness_analyzed.mp4"
    output_video_path = os.path.join(output_dir, output_filename)
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    out = cv2.VideoWriter(
        output_video_path, fourcc, fps, (frame_width, frame_height)
    )

    print(f"正在处理视频: {video_path}")
    print(f"分析结果将保存至: {output_video_path}")
    cv2.namedWindow("成熟度分析", cv2.WINDOW_AUTOSIZE)
    # 定义常量
    COLOR_MAP = {
        "未成熟": (0, 255, 0), "转色中": (0, 255, 255),
        "过熟/坏果": (255, 0, 0), "成熟": (0, 0, 255),
        "未知": (255, 255, 255)
    }
    DEFAULT_COLOR = (200, 200, 200)
    MASK_ALPHA = 0.4

    # 3. 以流式模式运行YOLO预测
    results_generator = model.predict(
        source=video_path, stream=True, conf=conf_thresh,
        iou=iou_thresh, agnostic_nms=True, imgsz=640
    )

    # 4. 逐帧处理视频
    progress_bar = tqdm(results_generator, total=total_frames, desc="逐帧分析中")
    for results in progress_bar:
        frame = results.orig_img
        hsv_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

        if results.masks is not None:
            for i in range(len(results.masks)):
                # --- A. 获取掩码并进行HSV分析 ---
                mask_tensor = results.masks.data[i]
                mask_resized = cv2.resize(
                    mask_tensor.cpu().numpy(), (frame_width, frame_height),
                    interpolation=cv2.INTER_NEAREST
                ).astype('uint8')

                hsv_pixels_in_roi = hsv_frame[mask_resized == 1]
                if hsv_pixels_in_roi.size == 0:
                    continue

                hist_h = cv2.calcHist([hsv_frame], [0], mask_resized*255, [180], [0, 180])
                _, mean_s, mean_v = np.mean(hsv_pixels_in_roi, axis=0)

                # --- B. 分类成熟度并获取红色占比 ---
                # 【改动点 1】: 同时接收分类标签和红色占比
                ripeness_label, red_ratio = classify_ripeness(hist_h, mean_s, mean_v)

                # --- C. 在帧上绘制结果 ---
                box_color = COLOR_MAP.get(ripeness_label, DEFAULT_COLOR)
                conf = results.boxes.conf[i].cpu().numpy()

                bool_mask = mask_resized.astype(bool)
                # frame[bool_mask] = cv2.addWeighted(
                #     frame[bool_mask], 1 - MASK_ALPHA,
                #     np.full_like(frame[bool_mask], box_color), MASK_ALPHA, 0
                # )

                x1, y1, x2, y2 = results.boxes.xyxy[i].cpu().numpy().astype(int)
                cv2.rectangle(frame, (x1, y1), (x2, y2), box_color, 2)

                # 【改动点 2】: 构建新的标签文本，显示红色占比
                if red_ratio >= 0:
                    # 使用 f-string 的格式化功能将小数转为百分比
                    label_text = f"Red: {red_ratio:.0%} Conf:{conf:.2}"
                else:
                    label_text = "N/A" # 如果无法计算，显示 N/A

                (w, h), _ = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
                cv2.rectangle(frame, (x1, y1 - h - 10), (x1 + w, y1), box_color, -1)
                cv2.putText(frame, label_text, (x1, y1 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                            (255, 255, 255), 2, cv2.LINE_AA)

        # 5. 将处理后的帧写入输出视频并实时显示
        out.write(frame)
        # cv2.imshow("成熟度分析", frame)
        # if cv2.waitKey(1) & 0xFF == ord('q'):
        #     break

    # 6. 清理和收尾
    cap.release()
    out.release()
    cv2.destroyAllWindows()
    print("\n视频处理完成！")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description=(
            "使用YOLOv8分割模型对视频进行番茄成熟度分类，"
            "并通过彩色掩码和红色占比标签可视化结果。"
        ),
        formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument(
        '-m', '--model', type=str, default="/home/huayi/hhy/ultralytics/runs/segment/train7/weights/best.pt",
        help="YOLOv8分割模型的路径 (.pt 文件)。"
    )
    parser.add_argument(
        '-v', '--video', type=str, default="/home/huayi/hhy/Datasets/regular-origin/20250723/20250723-155451/20250723-160536_rack-19_right_layer-2_RGB/20250723-160536_rack-19_right_layer-2_RGB.mp4",
        help="输入视频文件的路径。"
    )
    parser.add_argument(
        '-o', '--output-dir', type=str, default="/home/huayi/hhy/Datasets/regular-monitoring-result/20250723/20250723-155451",
        help="保存处理后视频的目录 (默认为: video_result)。"
    )
    parser.add_argument(
        '--conf', type=float, default=0.4,
        help="检测的置信度阈值 (默认为: 0.3)。"
    )
    parser.add_argument(
        '--iou', type=float, default=0.1,
        help="非极大值抑制(NMS)的IOU阈值 (默认为: 0.1)。"
    )

    args = parser.parse_args()

    analyze_video_with_ripeness(
        model_path=args.model,
        video_path=args.video,
        output_dir=args.output_dir,
        conf_thresh=args.conf,
        iou_thresh=args.iou
    )
