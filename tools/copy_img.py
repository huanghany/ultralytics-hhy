import os
import shutil
from pathlib import Path


def copy_matching_files(folder_a, folder_b, folder_c):
    """
    根据文件夹A中的文件名，在文件夹B中查找同名文件，并复制到文件夹C。

    Args:
        folder_a (str): 参考文件夹路径（包含图片文件，用于获取文件名列表）
        folder_b (str): 搜索文件夹路径（查找同名文件）
        folder_c (str): 目标文件夹路径（复制匹配的文件）

    Returns:
        int: 成功复制的文件数量
    """
    # 转换为Path对象，便于处理
    folder_a = Path(folder_a)
    folder_b = Path(folder_b)
    folder_c = Path(folder_c)

    # 检查文件夹A是否存在
    if not folder_a.exists():
        print(f"Error: Folder A '{folder_a}' does not exist.")
        return 0

    # 检查文件夹B是否存在
    if not folder_b.exists():
        print(f"Error: Folder B '{folder_b}' does not exist.")
        return 0

    # 创建目标文件夹C（如果不存在）
    folder_c.mkdir(parents=True, exist_ok=True)
    print(f"Target folder C created/verified: {folder_c}")

    # 获取文件夹A中所有文件的文件名（包括扩展名），存入集合以便快速查找
    filenames_from_a = set()
    for file_path in folder_a.iterdir():
        if file_path.is_file():
            filenames_from_a.add(file_path.name)  # 使用文件名（包括扩展名）

    print(f"Found {len(filenames_from_a)} files in Folder A.")

    # 遍历文件夹B中的文件
    matching_count = 0
    for file_path in folder_b.iterdir():
        if file_path.is_file() and file_path.name in filenames_from_a:
            # 复制文件到文件夹C
            dest_path = folder_c / file_path.name
            try:
                shutil.copy2(file_path, dest_path)  # copy2 保留元数据（如时间戳）
                print(f"Copied: {file_path.name} -> {dest_path}")
                matching_count += 1
            except Exception as e:
                print(f"Error copying {file_path.name}: {e}")

    print(f"\nProcessing completed. Copied {matching_count} matching files to Folder C.")
    return matching_count


# 示例用法：替换为你的实际路径
if __name__ == "__main__":
    # 指定路径（请根据实际情况修改）
    folder_a = "/home/huanghanyang/Project/ultralytics/runs/predict/predict_with_results_coco10000_20000"  # 例如：参考图片文件夹 "/home/user/images_ref"
    folder_b = "/home/huanghanyang/Datasets/COCO/10000-20000"  # 例如：搜索文件夹 "/home/user/images_search"
    folder_c = "/home/huanghanyang/Datasets/COCO/10000-20000_has_results"  # 例如：目标文件夹 "/home/user/matching_images"

    copy_matching_files(folder_a, folder_b, folder_c)