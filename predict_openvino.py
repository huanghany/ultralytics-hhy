from ultralytics import YOLO

model = YOLO("/home/huanghanyang/Project/ultralytics/runs/segment/train2/weights/strawberry_stem_yolov8m_384_384_0926_v3_openvino_model")
results = model.predict(source="/home/huanghanyang/Datasets/stawberry/strawberry_stem_6cls_datasets_v3/test/images/0f02b3d6-20250925_103520_1_0__picked_state__1758767720.5718002_1758767720.59096_3520.jpg", imgsz=384, device="cpu")  # 用CPU，OpenVINO不走CUDA
results[0].show()
