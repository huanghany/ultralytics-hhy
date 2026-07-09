# import torch
#
# ts_model = torch.jit.load("/home/huanghanyang/Project/ultralytics/runs/segment/train_yolov8l_strawberry_7cls_v1/weights/best.torchscript")
# try:
#     names = ts_model.model.args['names']
#     print(names)
# except AttributeError:
#     print("模型没有 args 或 names 属性")


from ultralytics import YOLO
import torch
#
# model = YOLO('/home/zeno/Project/huayiairobot-regular-monitoring-perception/model/weights/yolov8l_bestmodel_dataset3131_cls7_416_416_renamecls.pt')  # 或 yolov8x-seg.pt
model = YOLO('/home/huanghanyang/Project/ultralytics/runs/segment/train_yolov8l_strawberry_7cls_v2/weights/strawberry_seg_7cls_yolov8l_640_640_v2_0925_renamecls.pt')  # 或 yolov8x-seg.pt
# model = YOLO('/home/zeno/Project/huayiairobot-regular-monitoring-perception/model/weights/strawberry_seg_7cls_yolov8l_640_640_v2_0925_renamecls.pt')  # trt
print(model.names)
model.info(verbose=True)  # 显示网络结构

# 推理一张图
# img = torch.randn(1, 3, 640, 640)  # 模拟输入
# results = model(img)
# print("Final mask shape:", results[0].masks.data.shape)

import torch

src_pt = "/home/huanghanyang/Project/ultralytics/runs/segment/train_yolov8l_strawberry_7cls_v2/weights/strawberry_seg_7cls_yolov8l_640_640_v2_0925.pt"
dst_pt = "/home/huanghanyang/Project/ultralytics/runs/segment/train_yolov8l_strawberry_7cls_v2/weights/strawberry_seg_7cls_yolov8l_640_640_v2_0925_renamecls.pt"

ckpt = torch.load(src_pt, weights_only=False)

# 获取模型对象（优先使用EMA）
# model_obj = ckpt.get('ema', ckpt.get('model'))
model_obj = ckpt.get('model')

print("模型类型:", type(model_obj))
print("原类别映射:", model_obj.names)

# 交换 names
names = model_obj.names
names[5], names[6] = names[6], names[5]
model_obj.names = names

# 获取 Segment 层
segment_layer = model_obj.model[-1]

# 1. 调整检测头权重
# for m in segment_layer.detect.m:  # detect 是一个 Detect 对象
#     w = m.weight.data
#     b = m.bias.data
#     w[[5, 6]] = w[[6, 5]]
#     b[[5, 6]] = b[[6, 5]]

# 2. 调整 mask 头类别顺序（如果 mask head 有按类别输出的权重）
if hasattr(segment_layer, 'mask'):
    mask_w = segment_layer.mask.weight.data
    mask_b = segment_layer.mask.bias.data
    mask_w[[5, 6]] = mask_w[[6, 5]]
    mask_b[[5, 6]] = mask_b[[6, 5]]

# 保存新权重
ckpt['model'] = model_obj
torch.save(ckpt, dst_pt)

print("新类别映射:", model_obj.names)
print("保存到:", dst_pt)