# import tensorrt as trt
# print(trt.__version__)
#
# onnx_path = "/home/huanghanyang/Models/strawberry/strawberry_seg_yolov8l_640_640_7cls_v1/strawberry_seg_yolov8l_640_640_7cls_v1.onnx"
# engine_path = "/home/huanghanyang/Models/strawberry/strawberry_seg_yolov8l_640_640_7cls_v1/strawberry_seg_yolov8l_640_640_7cls_v1.engine"  # engine
#
# logger = trt.Logger(trt.Logger.INFO)
# builder = trt.Builder(logger)
# network = builder.create_network(1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH))
# parser = trt.OnnxParser(network, logger)
#
# with open(onnx_path, 'rb') as f:
#     if not parser.parse(f.read()):
#         for i in range(parser.num_errors):
#             print(parser.get_error(i))
#         exit()
#
# config = builder.create_builder_config()
# config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1024 * (1 << 20))  # 1GB
#
# engine = builder.build_engine(network, config)
# with open(engine_path, "wb") as f:
#     f.write(engine.serialize())

from ultralytics import YOLO

# Load the YOLO11 model
model = YOLO("/home/huanghanyang/Project/ultralytics/runs/segment/train_tomatoes_v3/weights/tomatoes_yolov8l_640_640_1104_v3.pt")

# Export the model to TensorRT format
model.export(format="engine", imgsz=640, half=True)  # creates 'yolo11n.engine'

# Load the exported TensorRT model
# tensorrt_model = YOLO("/home/huanghanyang/Project/ultralytics/runs/segment/train_tomatoes_v3/weights/tomatoes_yolov8l_640_640_1104_v3.engine")
# #
# # # Run inference
# results = tensorrt_model("/home/huanghanyang/Datasets/tomato/tomatoes_datasets_v3_cls1/test/images/project-109_6114d490-20250808-182824_rack-19_right_layer-1_005580.jpg", save=True)

