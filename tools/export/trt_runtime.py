import time
import cv2
import numpy as np
from ultralytics import YOLO

# =====================
# 配置
# =====================
PT_MODEL_PATH = "/home/huanghanyang/Project/ultralytics/runs/segment/train_tomatoes_v3/weights/tomatoes_yolov8l_640_640_1104_v3.pt"
TRT_MODEL_PATH = "/home/huanghanyang/Project/ultralytics/runs/segment/train_tomatoes_v3/weights/tomatoes_yolov8l_640_640_1104_v3.engine"
IMG_PATH = "/home/huanghanyang/Datasets/tomato/tomatoes_datasets_v3_cls1/test/images/project-109_6114d490-20250808-182824_rack-19_right_layer-1_005580.jpg"
DEVICE = "cuda:0"
NUM_ITERS = 100
IMGSZ = 640

# =====================
# 加载模型
# =====================
print("[INFO] Loading PyTorch model...")
model_pt = YOLO(PT_MODEL_PATH)

print("[INFO] Loading TensorRT model...")
model_trt = YOLO(TRT_MODEL_PATH)

# =====================
# IoU 计算函数（自动对齐尺寸）
# =====================
def calc_mask_iou(mask1, mask2):
    if mask1.shape != mask2.shape:
        mask2 = cv2.resize(mask2.astype(np.uint8),
                           (mask1.shape[1], mask1.shape[0]),
                           interpolation=cv2.INTER_NEAREST)
    inter = np.logical_and(mask1, mask2).sum()
    union = np.logical_or(mask1, mask2).sum()
    return inter / union if union > 0 else 1.0

# =====================
# 基准测试函数
# =====================
def benchmark(model, img_path, device, imgsz, num_iters):
    # warmup
    model.predict(source=img_path, device=device, imgsz=imgsz, verbose=False)
    total_time = 0.0
    results_last = None
    for _ in range(num_iters):
        start = time.time()
        results = model.predict(source=img_path, device=device, imgsz=imgsz, verbose=False)
        end = time.time()
        total_time += (end - start)
        results_last = results
    avg_time = total_time / num_iters
    fps = 1.0 / avg_time
    return avg_time * 1000, fps, results_last

# =====================
# 运行 PyTorch
# =====================
print(f"[BENCH] PyTorch FP32 推理 {NUM_ITERS} 次...")
pt_time_ms, pt_fps, pt_results = benchmark(model_pt, IMG_PATH, DEVICE, IMGSZ, NUM_ITERS)

# =====================
# 运行 TensorRT
# =====================
print(f"[BENCH] TensorRT FP16 推理 {NUM_ITERS} 次...")
trt_time_ms, trt_fps, trt_results = benchmark(model_trt, IMG_PATH, DEVICE, IMGSZ, NUM_ITERS)

# =====================
# 精度差异计算
# =====================
masks_pt = pt_results[0].masks.data.cpu().numpy() > 0.5
masks_trt = trt_results[0].masks.data.cpu().numpy() > 0.5

ious = []
for m1, m2 in zip(masks_pt, masks_trt):
    ious.append(calc_mask_iou(m1, m2))

mean_iou = np.mean(ious) if ious else 1.0

# =====================
# 输出结果
# =====================
print("==== 对比结果 ====")
print(f"PyTorch 平均耗时: {pt_time_ms:.2f} ms, FPS: {pt_fps:.2f}")
print(f"TensorRT 平均耗时: {trt_time_ms:.2f} ms, FPS: {trt_fps:.2f}")
print(f"Mask IoU 相似度: {mean_iou:.4f}")