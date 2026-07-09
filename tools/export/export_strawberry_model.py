from ultralytics import YOLO

# 1. 加载训练好的模型（替换为你训练后生成的best.pt路径）
model_path = "/home/huanghanyang/Project/ultralytics/runs/segment/train8/weights/best.pt"
model = YOLO(model_path)

# 2. 导出为 ONNX
model.export(
    format="onnx",        # 导出格式
    imgsz=(224, 384),     # 高224  宽384
    opset=12,             # ONNX opset 版本
    dynamic=False         # 如果需要变长输入可以改为 True
)

print("✅ ONNX 模型已生成")
# onnx>=1.12.0', 'onnxslim>=0.1.46', 'onnxruntime' -i https://pypi.tuna.tsinghua.edu.cn/simple

# yolo export model=your.pt format=onnx imgsz=224,384


