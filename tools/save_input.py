import yaml
from ultralytics.data.build import build_yolo_dataset
from ultralytics.cfg import get_cfg
import cv2
import os
import numpy as np

# =============================
# 配置
# =============================
yaml_path = "/home/huanghanyang/Project/ultralytics/config/strawberrystem_0911_v1.yaml"
save_dir = "augmented_samples"
os.makedirs(save_dir, exist_ok=True)

# =============================
# 读取 YAML 配置
# =============================
with open(yaml_path, 'r', encoding='utf-8') as f:
    data_cfg = yaml.safe_load(f)

path_root = data_cfg.get("path", "")
train_dir = os.path.join(path_root, data_cfg["train"])
class_names = list(data_cfg["names"].values())

print(f"训练集路径: {train_dir}")
print(f"类别: {class_names}")

# =============================
# YOLO 默认配置 + 数据增强参数
# =============================
cfg = get_cfg(cfg="../ultralytics/cfg/default.yaml")
cfg.data = yaml_path
cfg.imgsz = 640

# 数据增强（禁用 crop / mosaic / mixup）
cfg.mosaic = 0.0
cfg.mixup = 0.0
cfg.copy_paste = 0.0
cfg.degrees = 10.0
cfg.translate = 0.1
cfg.scale = 0.5

# =============================
# 构建 YOLO 数据集（训练集 + 增强）
# =============================
dataset = build_yolo_dataset(cfg, data=data_cfg, img_path='/home/huanghanyang/Datasets/stawberry/strawberry_pick_6cls_datasets_v1', batch=1)

# =============================
# 保存前 N 张增强样本
# =============================
num_save = 10

for i in range(num_save):
    img_tensor, label_dict, path, shape = dataset[i]
    img_np = img_tensor.permute(1, 2, 0).numpy()[:, :, ::-1]  # 转 BGR
    img_vis = (img_np * 255).astype(np.uint8)

    # 可视化 mask
    if 'masks' in label_dict and label_dict['masks'] is not None:
        masks = label_dict['masks'].numpy()  # [n, H, W]
        colored_mask = np.zeros_like(img_vis, dtype=np.uint8)
        for mi, mask in enumerate(masks):
            color = (np.random.randint(0, 255), np.random.randint(0, 255), np.random.randint(0, 255))
            colored_mask[mask > 0] = color
        img_vis = cv2.addWeighted(img_vis, 0.7, colored_mask, 0.3, 0)

    save_path = os.path.join(save_dir, f"aug_sample_{i}.jpg")
    cv2.imwrite(save_path, img_vis)
    print(f"保存增强样本: {save_path}")

print(f"增强样本已保存在: {os.path.abspath(save_dir)}")