# -*- coding: utf-8 -*-
# @Author      : huanghany
# @File        : robot2videos.py
# @Create      : 2025/8/4-11:06
# @Contact     : huanghanyang345@163.com
# @Copyright   : Copyright (c) 2025, Huayi Robot Inc. All Rights Reserved.
# @Description :
import zipfile
import os
import argparse
from pathlib import Path
import shutil
from tqdm import tqdm

# 定义常见的视频文件扩展名 (可以根据需要添加或删除)
# 使用集合(set)可以提高查找效率
VIDEO_EXTENSIONS = {'.mp4', '.avi', '.mov', '.mkv', '.wmv', '.flv', '.webm'}


def extract_videos_from_rgb_folders(zip_path: str, output_dir: str):
    """
    从ZIP压缩文件中查找所有以“RGB”结尾的文件夹，并提取其中的视频文件。

    Args:
        zip_path (str): 输入的ZIP文件路径。
        output_dir (str): 保存提取出的视频文件的目标文件夹路径。
    """
    # 1. 验证输入文件是否存在
    if not os.path.exists(zip_path):
        print(f"错误：ZIP文件不存在 -> {zip_path}")
        return

    # 2. 创建输出目录（如果不存在）
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    print(f"视频文件将被保存到 -> {output_dir}")

    files_to_extract = []

    try:
        # 使用 'with' 语句确保文件被正确关闭
        with zipfile.ZipFile(zip_path, 'r') as zf:
            all_files_info = zf.infolist()

            print("第一步：正在扫描ZIP文件以查找符合条件的视频...")
            # 3. 扫描并筛选需要提取的文件
            for member in tqdm(all_files_info, desc="扫描中"):
                # 跳过文件夹本身
                if member.is_dir():
                    continue

                # 使用 pathlib 处理路径，更现代化且跨平台
                path_in_zip = Path(member.filename)

                # 条件1: 文件的父文件夹名必须以 'RGB' 结尾
                # str(path_in_zip.parent) 会得到类似 'path/to/folder_RGB' 的路径
                # .name 会得到 'folder_RGB'
                parent_folder_name = path_in_zip.parent.name
                if not parent_folder_name.endswith('RGB'):
                    continue

                # 条件2: 文件必须是视频文件 (根据扩展名判断)
                file_extension = path_in_zip.suffix.lower()  # 转为小写以匹配'.MP4'等
                if file_extension not in VIDEO_EXTENSIONS:
                    continue

                # 如果所有条件都满足，则添加到待提取列表
                files_to_extract.append(member)

            if not files_to_extract:
                print("扫描完成，未找到任何符合条件的视频文件。")
                return

            print(f"\n扫描完成！共找到 {len(files_to_extract)} 个待提取的视频文件。")
            print("第二步：开始提取文件...")

            # 4. 提取文件
            for member in tqdm(files_to_extract, desc="提取中"):
                # 获取原始文件名，例如 'video1.mp4'
                target_filename = Path(member.filename).name
                # 构建在输出目录中的完整路径
                target_path = Path(output_dir) / target_filename

                # 注意：如果存在同名文件，此操作会覆盖。
                # 如果需要处理同名文件，可以在此添加逻辑（如重命名）。

                # 从ZIP中打开文件流，并写入到目标路径
                with zf.open(member) as source, open(target_path, "wb") as target:
                    shutil.copyfileobj(source, target)

    except zipfile.BadZipFile:
        print(f"错误：文件 '{zip_path}' 不是一个有效的ZIP文件。")
    except Exception as e:
        print(f"处理过程中发生未知错误: {e}")

    print("\n提取完成！")


if __name__ == "__main__":
    # 设置命令行参数解析
    parser = argparse.ArgumentParser(
        description="从ZIP文件中提取所有以 'RGB' 结尾的文件夹下的视频文件。",
        epilog="示例: python extract_videos.py /path/to/your/archive.zip /path/to/output_folder"
    )

    parser.add_argument(
        "--zip_file",
        default="/home/huayi/hhy/Datasets/tomato/track_data_file.zip",
        help="需要处理的ZIP压缩文件路径。"
    )
    parser.add_argument(
        "--output_dir",
        default="/home/huayi/hhy/Datasets/tomato/origin_videos",
        help="用于存放提取出的视频文件的文件夹路径。"
    )

    args = parser.parse_args()

    extract_videos_from_rgb_folders(args.zip_file, args.output_dir)

