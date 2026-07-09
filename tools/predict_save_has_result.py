# coco数据集中误识别
import cv2
import time
import os
from ultralytics import YOLO
from pathlib import Path

# 1. 加载 YOLOv8-seg 模型
model = YOLO(
    "/home/huanghanyang/Project/ultralytics/runs/segment/train_yolov8l_strawberry_7cls_v2/weights/strawberry_seg_7cls_yolov8l_640_640_v2_0925.engine")

# 指定源图像目录
source_dir = "/home/huanghanyang/Datasets/COCO/10000-20000"

# 指定保存结果图像的目录（如果不存在则创建）
save_dir = Path("../runs/segment/predict_with_results_coco10000_20000")  # 可以自定义路径
save_dir.mkdir(parents=True, exist_ok=True)

# 支持的图像扩展名
image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff'}

# 获取目录中所有图像文件
image_files = [f for f in os.listdir(source_dir) if Path(f).suffix.lower() in image_extensions]

print(f"Found {len(image_files)} images to process.")

for img_file in image_files:
    img_path = os.path.join(source_dir, img_file)

    # 对单张图像进行预测
    results = model.predict(source=img_path, conf=0.05, verbose=False)  # verbose=False 减少输出

    # 检查是否有检测结果（对于seg模型，检查masks或boxes）
    if results and len(results) > 0:
        result = results[0]
        has_detections = False

        # 检查是否有边界框（boxes）
        if result.boxes is not None and len(result.boxes) > 0:
            has_detections = True
        # 检查是否有分割掩码（masks，对于seg模型）
        elif result.masks is not None and len(result.masks) > 0:
            has_detections = True

        if has_detections:
            # 绘制预测结果（包括边界框和分割掩码）
            annotated_img = result.plot()  # 这会返回带有标注的图像数组

            # 保存带有结果的图像
            save_path = save_dir / f"{Path(img_file).stem}_result{Path(img_file).suffix}"
            cv2.imwrite(str(save_path), annotated_img)

            print(f"Saved result for: {img_file} -> {save_path}")
        else:
            print(f"No detections for: {img_file} (skipped)")
    else:
        print(f"No results for: {img_file} (skipped)")

print("Processing completed. Only images with detections have been saved.")