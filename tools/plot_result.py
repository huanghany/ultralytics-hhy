# -*- coding: utf-8 -*-
# @Author      : huanghany
# @File        : plot_result.py
# @Create      : 2026/1/26-16:59
# @Contact     : huanghanyang345@163.com
# @Copyright   : Copyright (c) 2025, Huayi Robot Inc. All Rights Reserved.
# @Description : 将result.csv对比可视化出来

import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

def plot_yolo_results_separate(csv_paths, save_dir=None, metrics=None, smooth=0):
    """
    将多个 results.csv 的指标曲线分别绘制成单独的图
    :param csv_paths: list[str]  包含 results.csv 的目录列表
    :param save_dir: str | None  保存图片目录，若 None 则直接显示
    :param metrics: list[str] | None  要绘制的指标名列表，None 时绘制所有
    :param smooth: int  滑动平均平滑步数(>1表示平滑)，0表示不平滑
    """
    sns.set(style="whitegrid", font_scale=1.1)

    # 收集所有数据
    all_data = {}
    for csv_dir in csv_paths:
        csv_file = Path(csv_dir) / "results.csv"
        if not csv_file.exists():
            print(f"[跳过] 未找到 {csv_file}")
            continue

        df = pd.read_csv(csv_file)
        label_name = Path(csv_dir).parent.name + "/" + Path(csv_dir).name
        all_data[label_name] = df

    if not all_data:
        print("❌ 没有可用的数据。")
        return

    # 如果 metrics 未指定，则自动取第一个文件的全部列（去掉 epoch 等非指标列）
    if metrics is None:
        sample_df = next(iter(all_data.values()))
        metrics = [col for col in sample_df.columns if col != 'epoch']

    # 逐个指标画图
    for metric in metrics:
        plt.figure(figsize=(8, 6))
        for label_name, df in all_data.items():
            if metric not in df.columns:
                continue
            data_y = df[metric]
            if smooth > 1:
                data_y = data_y.rolling(window=smooth, min_periods=1).mean()

            plt.plot(df.index, data_y, label=label_name)

        plt.xlabel("Epoch")
        plt.ylabel(metric)
        plt.title(f"YOLOv8 Training Metric: {metric}")
        plt.legend()
        plt.tight_layout()

        if save_dir:
            Path(save_dir).mkdir(parents=True, exist_ok=True)
            save_path = Path(save_dir) / f"{metric.replace('/', '_')}.png"
            plt.savefig(save_path, dpi=300)
            plt.close()
        else:
            plt.show()

    # 如果要把全部图合并为 PDF
    if save_dir:
        from matplotlib.backends.backend_pdf import PdfPages
        pdf_path = Path(save_dir) / "all_metrics.pdf"
        with PdfPages(pdf_path) as pdf:
            for metric in metrics:
                plt.figure(figsize=(8, 6))
                for label_name, df in all_data.items():
                    if metric not in df.columns:
                        continue
                    data_y = df[metric]
                    if smooth > 1:
                        data_y = data_y.rolling(window=smooth, min_periods=1).mean()
                    plt.plot(df.index, data_y, label=label_name)

                plt.xlabel("Epoch")
                plt.ylabel(metric)
                plt.title(f"YOLOv8 Training Metric: {metric}")
                plt.legend()
                plt.tight_layout()
                pdf.savefig()
                plt.close()
        print(f"✅ 全部指标已合为 PDF: {pdf_path}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="可视化多个 YOLOv8 results.csv 的训练曲线")
    parser.add_argument(
        "-d", "--dirs",
        nargs="+",
        default=["/home/huanghanyang/Project/ultralytics/runs/segment/v6_1", "/home/huanghanyang/Project/ultralytics/runs/segment/v6_3"],
        help="包含 results.csv 的训练结果目录路径列表"
    )
    parser.add_argument(
        "-o", "--output",
        default="./compare_results",
        help="保存图像的路径，例如 ./compare_results.png (默认不保存仅显示)"
    )
    parser.add_argument(
        "-m", "--metrics",
        nargs="+",
        default=None,
        help="选择要绘制的 metrics 名称，例如 train/box_loss val/seg_loss metrics/mAP50"
    )

    parser.add_argument(
        "-s", "--smooth",
        type=int,
        default=0,
        help="滑动平均平滑窗口大小，0表示不平滑"
    )

    args = parser.parse_args()

    plot_yolo_results_separate(
        csv_paths=args.dirs,
        save_dir=args.output,
        metrics=args.metrics,
        smooth=args.smooth
    )