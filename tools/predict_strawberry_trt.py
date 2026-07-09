import cv2
import time
from ultralytics import YOLO

# 1. 加载 TensorRT 模型（已通过 YOLOv8 导出功能生成）
# 例如: yolo export model=best.pt format=engine half=True
# model = YOLO("/home/huanghanyang/Project/ultralytics/runs/segment/train/weights/yolov8s_strawberry_stem_v1.engine")
# model = YOLO("/home/huanghanyang/Project/ultralytics/runs/segment/train_yolov8s_strawberry_7cls_v1/weights/best.engine")  #
model = YOLO("/home/huanghanyang/Project/ultralytics/runs/segment/train_yolov8s_strawberry_7cls_v1/weights/best.pt")  #

# 2. 读取视频
video_path = "/home/huanghanyang/Datasets/stawberry/other/strawberry_test_1.mp4"
cap = cv2.VideoCapture(video_path)

# 获取视频信息
fps_input = int(cap.get(cv2.CAP_PROP_FPS))
width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

# 保存输出视频
fourcc = cv2.VideoWriter_fourcc(*'mp4v')
out = cv2.VideoWriter('output_trt.mp4', fourcc, fps_input, (width, height))

# 计时变量
frame_count = 0
io_time = 0
infer_time = 0
plot_time = 0

total_start = time.time()

while True:
    # ---------------- I/O 读取 ----------------
    t1 = time.time()
    ret, frame = cap.read()
    io_time += time.time() - t1
    if not ret:
        break

    # ---------------- 模型推理 (TensorRT 加速) ----------------
    t2 = time.time()
    # TensorRT 模型已经是 FP16，因此无需再 half=True
    # results = model(frame, imgsz=640, verbose=False)
    results = model(frame, imgsz=640)
    infer_time += time.time() - t2

    # ---------------- 绘制结果 ----------------
    t3 = time.time()
    annotated_frame = results[0].plot()
    plot_time += time.time() - t3

    # ---------------- 保存视频 ----------------
    out.write(annotated_frame)
    frame_count += 1

total_end = time.time()

cap.release()
out.release()

# ---------------- 输出统计 ----------------
total_time = total_end - total_start
fps_total = frame_count / total_time
fps_infer_only = frame_count / infer_time

# print(f"======== TensorRT 性能统计 ========")
print(f"======== pth 性能统计 ========")
print(f"总帧数: {frame_count}")
print(f"总用时: {total_time:.2f} 秒")
print(f"读取视频耗时: {io_time:.2f} 秒 ({io_time/total_time*100:.1f}%)")
print(f"模型推理耗时: {infer_time:.2f} 秒 ({infer_time/total_time*100:.1f}%)")
print(infer_time/frame_count)
print(f"绘制框耗时: {plot_time:.2f} 秒 ({plot_time/total_time*100:.1f}%)")
print(f"纯推理 FPS: {fps_infer_only:.2f}")
print(f"总流程 FPS: {fps_total:.2f}")

