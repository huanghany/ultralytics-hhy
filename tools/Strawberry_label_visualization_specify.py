import os
import json
import cv2
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import font_manager

# 设置路径
project_path = r"/home/huanghanyang/Datasets/stawberry/strawberry_pick_6cls_datasets_v1/test"
# 指定要可视化的图像文件名
image_file = "1f663a6f-002892_raw_left.png"
images_path = os.path.join(project_path, "images")
labels_path = os.path.join(project_path, "labels")
notes_json_path = os.path.join(project_path, "notes.json")

# 读取标签映射
with open(notes_json_path, 'r') as f:
    notes_data = json.load(f)

# 创建ID到名称的映射
id_to_name = {category["id"]: category["name"] for category in notes_data["categories"]}

# 定义颜色映射 - 使用您提供的颜色
name_to_color = {
    "Ripe": (255, 0, 0),  # #ff0000 -> (255, 0, 0)
    "Ripe7": (236, 85, 53),  # #ec5535 -> (236, 85, 53)
    "Ripe4": (255, 77, 0),  # #ff4d00 -> (255, 77, 0)
    "Ripe2": (22, 152, 43),  # #16982b -> (22, 152, 43)
    "Unripe": (0, 100, 0),  # #006400 -> (0, 100, 0)
    "Disease": (153, 153, 51),  # #999933 -> (153, 153, 51)
    "strawberry_flower": (255, 215, 0)  # #ffd700 -> (255, 215, 0)
}

# 创建ID到颜色的映射
id_to_color = {}
for category in notes_data["categories"]:
    category_name = category["name"]
    if category_name in name_to_color:
        id_to_color[category["id"]] = name_to_color[category_name]
    else:
        # 如果类别名称不在映射中，使用默认颜色
        id_to_color[category["id"]] = (200, 200, 200)  # 默认灰色

# 获取所有图片文件列表
all_image_files = [f for f in os.listdir(images_path) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
print("Available image files:")
for i, img_file in enumerate(all_image_files):
    print(f"{i + 1}. {img_file}")

# 检查文件是否存在
if image_file not in all_image_files:
    print(f"Error: File '{image_file}' does not exist in the image directory")
    exit()

# 读取指定图像
img_path = os.path.join(images_path, image_file)
img = cv2.imread(img_path)
if img is None:
    print(f"Error: Unable to read image file '{image_file}'")
    exit()

img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
img_h, img_w = img.shape[:2]

# 读取对应的标注文件
label_file = os.path.splitext(image_file)[0] + ".txt"
label_path = os.path.join(labels_path, label_file)

# 检查标注文件是否存在
if not os.path.exists(label_path):
    print(f"Warning: Annotation file '{label_file}' does not exist")
else:
    with open(label_path, 'r') as f:
        lines = f.readlines()

    # 绘制每个标注
    for line in lines:
        parts = line.strip().split()
        if len(parts) < 3:  # 至少需要类别ID和一个点
            continue

        class_id = int(parts[0])
        points = [float(x) for x in parts[1:]]

        # 获取对应的颜色
        color = id_to_color.get(class_id, (200, 200, 200))  # 默认灰色

        # 判断是矩形还是多边形
        if len(points) == 4:  # 矩形: class_id, center_x, center_y, width, height
            # 将归一化坐标转换为像素坐标
            center_x = int(points[0] * img_w)
            center_y = int(points[1] * img_h)
            width = int(points[2] * img_w)
            height = int(points[3] * img_h)

            # 计算左上角和右下角坐标
            x1 = int(center_x - width / 2)
            y1 = int(center_y - height / 2)
            x2 = int(center_x + width / 2)
            y2 = int(center_y + height / 2)

            # 绘制矩形
            cv2.rectangle(img, (x1, y1), (x2, y2), color, 2)

            # 添加标签文本
            cv2.putText(img, id_to_name[class_id],
                        (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

        else:  # 多边形: class_id, x1, y1, x2, y2, ...
            # 将归一化坐标转换为像素坐标
            pixel_points = []
            for i in range(0, len(points), 2):
                if i + 1 < len(points):
                    x = int(points[i] * img_w)
                    y = int(points[i + 1] * img_h)
                    pixel_points.append((x, y))

            # 绘制多边形
            if len(pixel_points) > 2:
                pts = np.array(pixel_points, np.int32)
                pts = pts.reshape((-1, 1, 2))
                cv2.polylines(img, [pts], True, color, 2)

                # 添加标签文本
                if pixel_points:
                    cv2.putText(img, id_to_name[class_id],
                                (pixel_points[0][0], pixel_points[0][1] - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
# 设置matplotlib使用支持中文的字体
try:
    # 尝试使用系统中支持中文的字体
    font_list = [f.name for f in font_manager.fontManager.ttflist if
                 '宋体' in f.name or 'SimHei' in f.name or 'Microsoft YaHei' in f.name]
    if font_list:
        plt.rcParams['font.sans-serif'] = [font_list[0]]
        plt.rcParams['axes.unicode_minus'] = False
except:
    pass

# 显示图像
plt.figure(figsize=(12, 8))
plt.imshow(img)
plt.title(f"Annotation Visualization: {image_file}")
plt.axis('off')
plt.tight_layout()
plt.show()

# 打印标注统计信息
if os.path.exists(label_path):
    print(f"\nAnnotation Statistics:")
    print(f"Image file: {image_file}")
    print(f"Annotation file: {label_file}")
    print(f"Number of annotations: {len(lines)}")

    # 统计各类别的标注数量
    class_counts = {}
    for line in lines:
        parts = line.strip().split()
        if parts:
            class_id = int(parts[0])
            class_name = id_to_name[class_id]
            class_counts[class_name] = class_counts.get(class_name, 0) + 1

    print("Number of annotations per class:")
    for class_name, count in class_counts.items():
        print(f"  {class_name}: {count}")
else:
    print(f"\nImage '{image_file}' has no corresponding annotation file")
