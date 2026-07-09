import torch
from ultralytics import YOLO as NewYOLO  # 新版本 YOLO
import ultralytics as uly_new

# ⚠️ 下面这一行先换成旧版本 YOLOv8 的 import
import sys
sys.path.insert(0, "/home/huanghanyang/anaconda3/envs/label_tools/lib/python3.9/site-packages/ultralytics")  # 替换为旧版源码路径
from ultralytics import YOLO as OldYOLO

# 加载新模型（高版本）
new_model_path = "/home/huanghanyang/Project/ultralytics/runs/segment/train_yolov8l_strawberry_7cls_v1/weights/best.pt"  # 你的新版本模型路径
new_model = NewYOLO(new_model_path)
new_state = new_model.model.state_dict()

# 构建一份旧版本 YOLOv8 分割模型
old_model = OldYOLO("/home/huanghanyang/anaconda3/envs/label_tools/lib/python3.9/site-packages/ultralytics/cfg/models/v8/yolov8-seg.yaml")  # 用旧版的分割模型配置初始化
old_state = old_model.model.state_dict()

# 映射权重
migrated_state = {}
missing_keys = []
for k in old_state.keys():
    if k in new_state:
        migrated_state[k] = new_state[k]
    else:
        # 有些新版名字不同，这里做简单的兼容映射
        alt_k = k.replace("model.", "").replace("m.", "")
        found = False
        for nk in new_state.keys():
            if nk.endswith(alt_k):
                migrated_state[k] = new_state[nk]
                found = True
                break
        if not found:
            migrated_state[k] = old_state[k]  # 用旧版默认权重
            missing_keys.append(k)

# 加载迁移后的权重
old_model.model.load_state_dict(migrated_state, strict=False)

print(f"权重迁移完成，丢失 {len(missing_keys)} 个key: {missing_keys[:10]}{'...' if len(missing_keys) > 10 else ''}")

# 保存兼容版本
compat_path = "yolov8l-seg_compat.pt"
torch.save(old_model.model.state_dict(), compat_path)
print(f"已保存兼容权重到: {compat_path}")