# ultralytics-zeno

YOLO模型的训练、推理、测试脚本记录

## 数据集制作

## 训练配置

- 训练配置文件位于`/config`目录下（包括各版本草莓、草莓果梗、蓝莓、番茄模型）

## 训练脚本

1. 草莓果实分割模型训练脚本（包含各版本训练配置参数）：`train_strawberry_seg.py`
2. 草莓果梗分割模型训练脚本（包含各版本训练配置参数）：`train_strawberrystem_seg.py`
3. 番茄串分割模型训练脚本（包含各版本训练配置参数）：`train_tomato_seg.py`
4. 蓝莓果实分割模型训练脚本（包含各版本训练配置参数）：`train_blueberry.py`

## 推理脚本

1. 多模型推理结果可视化对比脚本:`tools/pt_model_predict_compare.py`,`tools/pt_model_predict_compare_mask.py`
2. trt模型推理测试脚本：`tools/predict_strawberry_trt.py`

## 模型格式转换脚本

1. pt格式转换为torchscript格式脚本：`tools/export/export_torchscript.py`
2. pt格式转换为onnx格式脚本：`tools/export/export_strawberry_model.py`
3. pt格式转换为trt格式脚本：`tools/export/export_trt.py`

## 数据增强修改

1. `ultralytics/data/augment.py`
2. `ultralytics/data/base.py`
3. `ultralytics/data/datasets.py`